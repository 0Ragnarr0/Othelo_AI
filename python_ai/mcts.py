from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import torch

from bitboard import (
    BLACK,
    EMPTY,
    WHITE,
    apply_move,
    encode_state_planes,
    legal_moves,
    opponent,
    terminal,
    winner,
)
from nn_model import autocast_context

# Sentinel move index for a forced pass (no legal move but game not over).
# Real board squares are 0..63, so 64 is safe as a pass edge.
PASS_MOVE = 64


@dataclass
class MCTSNode:
    prior: float
    to_play: int
    visits: int = 0
    value_sum: float = 0.0
    # Raw network value at this node (from this node's to_play perspective),
    # cached at expansion. Used by the Gumbel completed-Q value mixing; the PUCT
    # path does not need it.
    nn_value: float = 0.0
    children: Dict[int, "MCTSNode"] = field(default_factory=dict)

    @property
    def value(self) -> float:
        if self.visits == 0:
            return 0.0
        return self.value_sum / self.visits


@dataclass
class MCTSConfig:
    simulations: int = 200
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    # First-Play Urgency reduction: unvisited children are scored with the
    # parent's value reduced by fpu_reduction * sqrt(explored policy mass),
    # instead of an optimistic 0. Sharpens search per simulation. 0 disables it.
    fpu_reduction: float = 0.2
    # --- Gumbel AlphaZero (opt-in; needs a strength A/B before trusting) ---
    use_gumbel: bool = False
    gumbel_max_considered: int = 16
    gumbel_c_visit: float = 50.0
    gumbel_c_scale: float = 1.0


def _masked_priors(policy_logits: torch.Tensor, legal: List[int]) -> Dict[int, float]:
    priors = {m: 0.0 for m in legal}
    if not legal:
        return priors

    logits = policy_logits.detach().cpu().tolist()
    max_logit = max(logits[m] for m in legal)
    exps = {m: math.exp(logits[m] - max_logit) for m in legal}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(legal)
        return {m: uniform for m in legal}
    return {m: exps[m] / total for m in legal}


def _encode_tensor(black_bits: int, white_bits: int, to_play: int, device: torch.device) -> torch.Tensor:
    planes = encode_state_planes(black_bits, white_bits, to_play)
    x = torch.tensor(planes, dtype=torch.float32, device=device).unsqueeze(0)
    return x


def _expand_priors_and_value(
    model: torch.nn.Module,
    black_bits: int,
    white_bits: int,
    to_play: int,
    device: torch.device,
) -> Tuple[Dict[int, float], float]:
    """Return (child_priors, value) for the position at (black, white, to_play).

    - value is always from `to_play`'s perspective.
    - child_priors maps a move (or PASS_MOVE) to a prior probability.
    - Terminal positions return ({}, terminal_value) with no children.
    - Positions with no legal move (but not terminal) return ({PASS_MOVE: 1.0}, value).
    """
    if terminal(black_bits, white_bits):
        w = winner(black_bits, white_bits)
        if w == EMPTY:
            return {}, 0.0
        return {}, 1.0 if w == to_play else -1.0

    legal = legal_moves(black_bits, white_bits, to_play)

    with torch.no_grad(), autocast_context(device):
        x = _encode_tensor(black_bits, white_bits, to_play, device)
        policy_logits, value = model(x)
    leaf_value = float(value.item())

    if not legal:
        # Forced pass: single pass edge, board unchanged, opponent to move.
        return {PASS_MOVE: 1.0}, leaf_value

    return _masked_priors(policy_logits[0].float(), legal), leaf_value


def _dirichlet_noise(size: int, alpha: float) -> List[float]:
    if size <= 0:
        return []
    samples = [random.gammavariate(alpha, 1.0) for _ in range(size)]
    total = sum(samples)
    if total <= 0.0:
        return [1.0 / size for _ in range(size)]
    return [s / total for s in samples]


def _apply_edge(black_bits: int, white_bits: int, move: int, to_play: int):
    """Traverse a tree edge. PASS_MOVE flips the side to move without changing the board."""
    if move == PASS_MOVE:
        return black_bits, white_bits, opponent(to_play)
    applied = apply_move(black_bits, white_bits, move, to_play)
    if applied is None:
        return None
    nb, nw = applied
    return nb, nw, opponent(to_play)


def _select_child(node: MCTSNode, c_puct: float, fpu_reduction: float = 0.0) -> Tuple[int, MCTSNode]:
    sqrt_parent = math.sqrt(max(1, node.visits))

    # First-Play Urgency: estimate the value of a not-yet-visited child as the
    # parent's current value, reduced in proportion to how much policy mass has
    # already been explored. This replaces the old optimistic 0 default, which
    # over-encouraged trying every move once before deepening the best lines.
    fpu_value = 0.0
    if fpu_reduction > 0.0:
        explored_prior = sum(c.prior for c in node.children.values() if c.visits > 0)
        fpu_value = node.value - fpu_reduction * math.sqrt(max(0.0, explored_prior))

    best_score = -1e18
    best_move = -1
    best_child: MCTSNode | None = None
    for move, child in node.children.items():
        # child.value is from the child's (opponent's) perspective; negate it so
        # that a high score corresponds to a good move for the current player.
        # Unvisited children fall back to the FPU estimate (also parent-perspective).
        q = -child.value if child.visits > 0 else fpu_value
        u = c_puct * child.prior * sqrt_parent / (1 + child.visits)
        score = q + u
        if score > best_score:
            best_score = score
            best_move = move
            best_child = child
    assert best_child is not None
    return best_move, best_child


def run_mcts(
    model: torch.nn.Module,
    black_bits: int,
    white_bits: int,
    to_play: int,
    config: MCTSConfig,
    device: torch.device,
    add_root_noise: bool,
) -> Tuple[List[float], int]:
    if config.use_gumbel:
        return run_gumbel_mcts(model, black_bits, white_bits, to_play, config, device)

    root = MCTSNode(prior=1.0, to_play=to_play)
    priors, root_value = _expand_priors_and_value(model, black_bits, white_bits, to_play, device)
    root.nn_value = root_value
    for move, p in priors.items():
        root.children[move] = MCTSNode(prior=p, to_play=opponent(to_play))

    if add_root_noise and root.children:
        keys = list(root.children.keys())
        noise = _dirichlet_noise(len(keys), config.dirichlet_alpha)
        for idx, move in enumerate(keys):
            child = root.children[move]
            child.prior = (1.0 - config.dirichlet_epsilon) * child.prior + config.dirichlet_epsilon * noise[idx]

    for _ in range(config.simulations):
        node = root
        cur_black = black_bits
        cur_white = white_bits
        cur_to_play = to_play
        path: List[MCTSNode] = [node]

        # Descend to a leaf (a node without children).
        while node.children:
            move, child = _select_child(node, config.c_puct, config.fpu_reduction)
            stepped = _apply_edge(cur_black, cur_white, move, cur_to_play)
            if stepped is None:
                # Guard against corrupt state; should not happen for legal edges.
                break
            cur_black, cur_white, cur_to_play = stepped
            node = child
            path.append(node)

        # Expand the leaf and obtain its value (from cur_to_play's perspective).
        priors, leaf_value = _expand_priors_and_value(model, cur_black, cur_white, cur_to_play, device)
        if priors and not node.children:
            node.nn_value = leaf_value
            for move, p in priors.items():
                node.children[move] = MCTSNode(prior=p, to_play=opponent(cur_to_play))

        # Backpropagate, flipping perspective at each ply.
        value = leaf_value
        for visited in reversed(path):
            visited.visits += 1
            visited.value_sum += value
            value = -value

    policy = [0.0 for _ in range(64)]
    total_visits = sum(child.visits for child in root.children.values())
    if total_visits > 0:
        for move, child in root.children.items():
            if move < 64:
                policy[move] = child.visits / total_visits

    if not root.children:
        return policy, -1

    best_move = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
    return policy, best_move


# ---------------------------------------------------------------------------
# Gumbel AlphaZero
#
# Replaces PUCT root exploration with Sequential Halving over Gumbel-perturbed
# actions, deterministic "completed-Q" selection below the root, and a policy
# improvement target pi' = softmax(logits + sigma(completedQ)). This gives a
# guaranteed policy improvement even at very low simulation counts (Danihelka
# et al., 2022, "Policy improvement by planning with Gumbel").
#
# Kept opt-in (MCTSConfig.use_gumbel) until validated with a real strength A/B:
# a subtle error here silently corrupts the policy target rather than crashing.
# ---------------------------------------------------------------------------


def _sample_gumbel() -> float:
    u = random.random()
    while u <= 0.0:
        u = random.random()
    return -math.log(-math.log(u))


def _v_mix(node: MCTSNode) -> float:
    """KataGo/Gumbel mixed value estimate at `node` (node's own perspective).

    Blends the raw network value with the visit-weighted Q of already-explored
    children, used as the completed-Q stand-in for unvisited children.
    """
    sum_visits = sum(c.visits for c in node.children.values())
    if sum_visits == 0:
        return node.nn_value
    explored_prior = sum(c.prior for c in node.children.values() if c.visits > 0)
    if explored_prior <= 0.0:
        return node.nn_value
    # q(child) from node's perspective is -child.value.
    weighted_q = sum(c.prior * (-c.value) for c in node.children.values() if c.visits > 0)
    return (node.nn_value + (sum_visits / explored_prior) * weighted_q) / (1.0 + sum_visits)


def _completed_policy(node: MCTSNode, c_visit: float, c_scale: float) -> Dict[int, float]:
    """Improved policy pi'(a) = softmax(logit(a) + sigma(completedQ(a))).

    Logits are recovered as log(prior) (a constant shift, harmless under softmax).
    completedQ uses the child's empirical Q when visited, else the mixed value.
    """
    if not node.children:
        return {}
    max_visit = max(c.visits for c in node.children.values())
    sigma_coef = (c_visit + max_visit) * c_scale
    vmix = _v_mix(node)

    logits: Dict[int, float] = {}
    for move, child in node.children.items():
        q = (-child.value) if child.visits > 0 else vmix
        logits[move] = math.log(max(child.prior, 1e-9)) + sigma_coef * q

    max_logit = max(logits.values())
    exps = {m: math.exp(v - max_logit) for m, v in logits.items()}
    total = sum(exps.values())
    if total <= 0.0:
        uniform = 1.0 / len(logits)
        return {m: uniform for m in logits}
    return {m: e / total for m, e in exps.items()}


def _select_child_gumbel(node: MCTSNode, c_visit: float, c_scale: float) -> Tuple[int, MCTSNode]:
    """Deterministic non-root selection: argmax_a [ pi'(a) - N(a)/(1 + sum N) ]."""
    pi = _completed_policy(node, c_visit, c_scale)
    sum_visits = sum(c.visits for c in node.children.values())
    denom = 1.0 + sum_visits
    best_move = -1
    best_child: MCTSNode | None = None
    best_score = -1e18
    for move, child in node.children.items():
        score = pi[move] - child.visits / denom
        if score > best_score:
            best_score = score
            best_move = move
            best_child = child
    assert best_child is not None
    return best_move, best_child


def _simulate_root_action(
    root: MCTSNode,
    action: int,
    config: MCTSConfig,
    model: torch.nn.Module,
    black_bits: int,
    white_bits: int,
    to_play: int,
    device: torch.device,
) -> None:
    """One Gumbel simulation: force `action` at the root, then descend with the
    deterministic completed-Q rule to a leaf, expand and back up."""
    child = root.children[action]
    path: List[MCTSNode] = [root, child]
    stepped = _apply_edge(black_bits, white_bits, action, to_play)
    if stepped is None:
        return
    cur_black, cur_white, cur_to_play = stepped
    node = child

    while node.children:
        move, nxt = _select_child_gumbel(node, config.gumbel_c_visit, config.gumbel_c_scale)
        stepped = _apply_edge(cur_black, cur_white, move, cur_to_play)
        if stepped is None:
            break
        cur_black, cur_white, cur_to_play = stepped
        node = nxt
        path.append(node)

    priors, leaf_value = _expand_priors_and_value(model, cur_black, cur_white, cur_to_play, device)
    if priors and not node.children:
        node.nn_value = leaf_value
        for move, p in priors.items():
            node.children[move] = MCTSNode(prior=p, to_play=opponent(cur_to_play))

    value = leaf_value
    for visited in reversed(path):
        visited.visits += 1
        visited.value_sum += value
        value = -value


def _root_action_score(
    root: MCTSNode,
    action: int,
    gumbel: Dict[int, float],
    logits: Dict[int, float],
    c_visit: float,
    c_scale: float,
) -> float:
    child = root.children[action]
    max_visit = max((c.visits for c in root.children.values()), default=0)
    sigma_coef = (c_visit + max_visit) * c_scale
    q = (-child.value) if child.visits > 0 else _v_mix(root)
    return gumbel[action] + logits[action] + sigma_coef * q


def run_gumbel_mcts(
    model: torch.nn.Module,
    black_bits: int,
    white_bits: int,
    to_play: int,
    config: MCTSConfig,
    device: torch.device,
) -> Tuple[List[float], int]:
    root = MCTSNode(prior=1.0, to_play=to_play)
    priors, root_value = _expand_priors_and_value(model, black_bits, white_bits, to_play, device)
    root.nn_value = root_value
    for move, p in priors.items():
        root.children[move] = MCTSNode(prior=p, to_play=opponent(to_play))

    policy = [0.0 for _ in range(64)]
    if not root.children:
        return policy, -1

    moves = list(root.children.keys())
    gumbel = {m: _sample_gumbel() for m in moves}
    logits = {m: math.log(max(root.children[m].prior, 1e-9)) for m in moves}

    m_considered = min(config.gumbel_max_considered, len(moves))
    considered = sorted(moves, key=lambda a: gumbel[a] + logits[a], reverse=True)[:m_considered]

    n = config.simulations
    used = 0
    cands = list(considered)
    if len(cands) == 1:
        while used < n:
            _simulate_root_action(root, cands[0], config, model, black_bits, white_bits, to_play, device)
            used += 1
    else:
        num_phases = max(1, math.ceil(math.log2(len(cands))))
        while len(cands) > 1 and used < n:
            per = max(1, n // (num_phases * len(cands)))
            for _ in range(per):
                done = False
                for a in cands:
                    if used >= n:
                        done = True
                        break
                    _simulate_root_action(root, a, config, model, black_bits, white_bits, to_play, device)
                    used += 1
                if done:
                    break
            cands.sort(key=lambda a: _root_action_score(root, a, gumbel, logits, config.gumbel_c_visit, config.gumbel_c_scale), reverse=True)
            cands = cands[: max(1, len(cands) // 2)]
        # Spend any leftover budget on the surviving candidate(s).
        while used < n:
            for a in cands:
                if used >= n:
                    break
                _simulate_root_action(root, a, config, model, black_bits, white_bits, to_play, device)
                used += 1

    pi = _completed_policy(root, config.gumbel_c_visit, config.gumbel_c_scale)
    for move, p in pi.items():
        if move < 64:
            policy[move] = p

    best_move = max(considered, key=lambda a: _root_action_score(root, a, gumbel, logits, config.gumbel_c_visit, config.gumbel_c_scale))
    return policy, best_move
