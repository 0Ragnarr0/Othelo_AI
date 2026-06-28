"""Batched parallel self-play.

Plays many games at once and batches every neural-network evaluation across all
active games into a single forward pass. This turns the previous batch-size-1,
fully-serial self-play into something that actually saturates a GPU.

The per-game MCTS is identical in behaviour to mcts.run_mcts (same selection,
expansion, pass handling and back-propagation); the only difference is that leaf
evaluations from independent games are collected and evaluated together.
"""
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
    approximate_stable_ratio,
    corner_count,
    encode_state_planes,
    initial_position,
    legal_moves,
    opponent,
    symmetry_augment_sample,
    terminal,
    winner,
)
from mcts import (
    PASS_MOVE,
    MCTSNode,
    _apply_edge,
    _completed_policy,
    _dirichlet_noise,
    _masked_priors,
    _root_action_score,
    _sample_gumbel,
    _select_child,
    _select_child_gumbel,
)
from nn_model import autocast_context

Sample = Tuple[List[List[List[float]]], List[float], float]


@dataclass
class GameState:
    black: int
    white: int
    to_play: int
    consecutive_passes: int = 0
    ply: int = 0
    done: bool = False
    result: int = EMPTY
    root: MCTSNode | None = None
    raw_samples: List[Tuple[List[List[List[float]]], List[float], int, float]] = field(default_factory=list)
    # --- Gumbel per-move scheduling state (only used when use_gumbel=True) ---
    g_gumbel: Dict[int, float] = field(default_factory=dict)
    g_logits: Dict[int, float] = field(default_factory=dict)
    g_considered: List[int] = field(default_factory=list)
    g_cands: List[int] = field(default_factory=list)
    g_per: int = 0
    g_phase_used: int = 0
    g_total_used: int = 0
    g_rr: int = 0


def _value_target(w: int, player: int) -> float:
    if w == EMPTY:
        return 0.0
    return 1.0 if w == player else -1.0


def _sample_from_policy(policy: List[float]) -> int:
    total = sum(policy)
    if total <= 0.0:
        return int(max(range(len(policy)), key=lambda i: policy[i]))
    r = random.random() * total
    c = 0.0
    for i, p in enumerate(policy):
        c += p
        if c >= r:
            return i
    return len(policy) - 1


def batched_evaluate(
    model: torch.nn.Module,
    positions: List[Tuple[int, int, int]],
    device: torch.device,
) -> List[Tuple[Dict[int, float], float]]:
    """One forward pass for many positions.

    Returns, per position, (child_priors, value) where value is from that
    position's side-to-move perspective. Positions with no legal move (but not
    terminal) get a single {PASS_MOVE: 1.0} edge.
    """
    if not positions:
        return []

    planes = [encode_state_planes(b, w, tp) for b, w, tp in positions]
    x = torch.tensor(planes, dtype=torch.float32, device=device)
    with torch.no_grad(), autocast_context(device):
        logits, values = model(x)
    # Cast back to fp32 for the CPU-side prior/value math.
    logits = logits.float().detach().cpu()
    value_list = values.float().detach().cpu().view(-1).tolist()

    out: List[Tuple[Dict[int, float], float]] = []
    for i, (b, w, tp) in enumerate(positions):
        legal = legal_moves(b, w, tp)
        if not legal:
            out.append(({PASS_MOVE: 1.0}, value_list[i]))
        else:
            out.append((_masked_priors(logits[i], legal), value_list[i]))
    return out


def _backprop(path: List[MCTSNode], value: float) -> None:
    for node in reversed(path):
        node.visits += 1
        node.value_sum += value
        value = -value


def _prepare_roots(
    movers: List[GameState],
    model: torch.nn.Module,
    device: torch.device,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    add_root_noise: bool,
) -> None:
    """Initialise a search root for each mover, then mix in fresh root noise.

    Games whose `root` is already set (carried over by tree reuse) skip the
    network evaluation and keep their accumulated subtree statistics; only games
    starting fresh are evaluated, and they are batched into a single forward pass.
    """
    fresh = [g for g in movers if g.root is None]
    if fresh:
        results = batched_evaluate(model, [(g.black, g.white, g.to_play) for g in fresh], device)
        for g, (priors, value) in zip(fresh, results):
            root = MCTSNode(prior=1.0, to_play=g.to_play)
            root.nn_value = value
            for move, p in priors.items():
                root.children[move] = MCTSNode(prior=p, to_play=opponent(g.to_play))
            g.root = root

    if not add_root_noise:
        return
    # Fresh exploration noise every move, on fresh and reused roots alike. A
    # reused root's children carry clean network priors (noise only ever touches
    # the live root), so mixing once here is correct.
    for g in movers:
        root = g.root
        assert root is not None
        if not root.children:
            continue
        keys = list(root.children.keys())
        noise = _dirichlet_noise(len(keys), dirichlet_alpha)
        for idx, move in enumerate(keys):
            child = root.children[move]
            child.prior = (1.0 - dirichlet_epsilon) * child.prior + dirichlet_epsilon * noise[idx]


def _run_sims_batched(
    movers: List[GameState],
    simulations: int,
    c_puct: float,
    model: torch.nn.Module,
    device: torch.device,
    fpu_reduction: float,
) -> None:
    for _ in range(simulations):
        eval_positions: List[Tuple[int, int, int]] = []
        eval_targets: List[Tuple[MCTSNode, List[MCTSNode], int]] = []

        for g in movers:
            node = g.root
            assert node is not None
            cur_black, cur_white, cur_to_play = g.black, g.white, g.to_play
            path: List[MCTSNode] = [node]

            while node.children:
                move, child = _select_child(node, c_puct, fpu_reduction)
                stepped = _apply_edge(cur_black, cur_white, move, cur_to_play)
                if stepped is None:
                    break
                cur_black, cur_white, cur_to_play = stepped
                node = child
                path.append(node)

            if terminal(cur_black, cur_white):
                w = winner(cur_black, cur_white)
                val = _value_target(w, cur_to_play)
                _backprop(path, val)
            else:
                eval_positions.append((cur_black, cur_white, cur_to_play))
                eval_targets.append((node, path, cur_to_play))

        if eval_positions:
            results = batched_evaluate(model, eval_positions, device)
            for (node, path, cur_to_play), (priors, value) in zip(eval_targets, results):
                if priors and not node.children:
                    node.nn_value = value
                    for move, p in priors.items():
                        node.children[move] = MCTSNode(prior=p, to_play=opponent(cur_to_play))
                _backprop(path, value)


def _select_move(g: GameState, opening_plies: int) -> Tuple[List[float], int]:
    assert g.root is not None
    policy = [0.0 for _ in range(64)]
    total = sum(c.visits for c in g.root.children.values())
    if total > 0:
        for move, child in g.root.children.items():
            if move < 64:
                policy[move] = child.visits / total

    best_move = max(g.root.children.items(), key=lambda kv: kv[1].visits)[0]

    if g.ply < opening_plies:
        legal = legal_moves(g.black, g.white, g.to_play)
        chosen = _sample_from_policy(policy)
        if chosen not in legal:
            chosen = best_move
    else:
        chosen = best_move
    return policy, chosen


def _advance_to_movers(games: List[GameState]) -> List[GameState]:
    """Advance each live game past forced passes / terminals to its next move.

    A game that had to pass on the way has its carried search root invalidated
    (the position changed without a tree edge), so tree reuse stays correct.
    """
    movers: List[GameState] = []
    for g in games:
        if g.done:
            continue
        passed = False
        while True:
            if terminal(g.black, g.white) or g.consecutive_passes >= 2:
                g.done = True
                g.result = winner(g.black, g.white)
                break
            if legal_moves(g.black, g.white, g.to_play):
                break
            g.consecutive_passes += 1
            g.to_play = opponent(g.to_play)
            passed = True
        if not g.done:
            if passed:
                g.root = None
            movers.append(g)
    return movers


def _play_wave(
    model: torch.nn.Module,
    num_games: int,
    simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    opening_plies: int,
    device: torch.device,
    fpu_reduction: float,
    use_tree_reuse: bool,
) -> List[GameState]:
    games: List[GameState] = []
    for _ in range(num_games):
        b, w = initial_position()
        games.append(GameState(black=b, white=w, to_play=BLACK))

    while True:
        movers = _advance_to_movers(games)
        if not movers:
            break

        _prepare_roots(movers, model, device, dirichlet_alpha, dirichlet_epsilon, add_root_noise=True)
        _run_sims_batched(movers, simulations, c_puct, model, device, fpu_reduction)

        for g in movers:
            policy, chosen = _select_move(g, opening_plies)
            planes = encode_state_planes(g.black, g.white, g.to_play)
            # Root Q (average search value) from the side-to-move's perspective -
            # the same perspective as the eventual game-outcome target z. Stored so
            # the trainer can blend this low-variance search value with the noisy
            # single-game outcome (KataGo-style value targets).
            root_q = g.root.value if g.root is not None else 0.0
            g.raw_samples.append((planes, policy, g.to_play, root_q))

            # Tree reuse: keep the chosen child's already-searched subtree as the
            # next root. Decide before mutating state; only reuse a real, expanded
            # child (a pass or an unexpanded child cannot seed a valid root).
            reuse_child: MCTSNode | None = None
            if use_tree_reuse and g.root is not None and chosen != PASS_MOVE:
                child = g.root.children.get(chosen)
                if child is not None and child.children:
                    reuse_child = child

            stepped = _apply_edge(g.black, g.white, chosen, g.to_play)
            if stepped is None:
                g.done = True
                g.result = winner(g.black, g.white)
                continue
            g.black, g.white, g.to_play = stepped
            g.consecutive_passes = 0
            g.ply += 1
            g.root = reuse_child

    return games


# --- Gumbel AlphaZero self-play (opt-in) -----------------------------------


def _gumbel_setup(g: GameState, max_considered: int) -> None:
    root = g.root
    assert root is not None
    moves = list(root.children.keys())
    g.g_gumbel = {m: _sample_gumbel() for m in moves}
    g.g_logits = {m: math.log(max(root.children[m].prior, 1e-9)) for m in moves}
    m_considered = min(max_considered, len(moves))
    g.g_considered = sorted(moves, key=lambda a: g.g_gumbel[a] + g.g_logits[a], reverse=True)[:m_considered]
    g.g_cands = list(g.g_considered)
    g.g_total_used = 0
    g.g_phase_used = 0
    g.g_rr = 0


def _gumbel_next_action(g: GameState, simulations: int, c_visit: float, c_scale: float) -> int | None:
    """Return the next root action this game should simulate, advancing its
    Sequential Halving schedule (halving the candidate set at phase boundaries)."""
    if g.g_total_used >= simulations or not g.g_cands:
        return None
    if len(g.g_cands) > 1:
        num_phases = max(1, math.ceil(math.log2(len(g.g_considered))))
        per = max(1, simulations // (num_phases * len(g.g_cands)))
        if g.g_phase_used >= per * len(g.g_cands):
            g.g_cands.sort(
                key=lambda a: _root_action_score(g.root, a, g.g_gumbel, g.g_logits, c_visit, c_scale),
                reverse=True,
            )
            g.g_cands = g.g_cands[: max(1, len(g.g_cands) // 2)]
            g.g_phase_used = 0
            g.g_rr = 0
    a = g.g_cands[g.g_rr % len(g.g_cands)]
    g.g_rr += 1
    g.g_phase_used += 1
    g.g_total_used += 1
    return a


def _descend_gumbel_collect(g: GameState, action: int, c_visit: float, c_scale: float):
    """Play `action` at the root, descend deterministically to a leaf. Returns
    (leaf_node, path, position) to evaluate, or None if the line ended terminal."""
    root = g.root
    assert root is not None
    child = root.children[action]
    path: List[MCTSNode] = [root, child]
    stepped = _apply_edge(g.black, g.white, action, g.to_play)
    if stepped is None:
        return None
    cb, cw, ctp = stepped
    node = child
    while node.children:
        move, nxt = _select_child_gumbel(node, c_visit, c_scale)
        st = _apply_edge(cb, cw, move, ctp)
        if st is None:
            break
        cb, cw, ctp = st
        node = nxt
        path.append(node)

    if terminal(cb, cw):
        _backprop(path, _value_target(winner(cb, cw), ctp))
        return None
    return node, path, (cb, cw, ctp)


def _play_wave_gumbel(
    model: torch.nn.Module,
    num_games: int,
    simulations: int,
    opening_plies: int,
    max_considered: int,
    c_visit: float,
    c_scale: float,
    device: torch.device,
) -> List[GameState]:
    games: List[GameState] = []
    for _ in range(num_games):
        b, w = initial_position()
        games.append(GameState(black=b, white=w, to_play=BLACK))

    while True:
        movers = _advance_to_movers(games)
        if not movers:
            break

        # Gumbel draws its exploration from Gumbel noise on the logits, not
        # Dirichlet noise on the priors, so root noise is disabled here.
        _prepare_roots(movers, model, device, 0.0, 0.0, add_root_noise=False)
        for g in movers:
            _gumbel_setup(g, max_considered)

        for _ in range(simulations):
            eval_positions: List[Tuple[int, int, int]] = []
            eval_targets: List[Tuple[MCTSNode, List[MCTSNode], int]] = []
            for g in movers:
                action = _gumbel_next_action(g, simulations, c_visit, c_scale)
                if action is None:
                    continue
                res = _descend_gumbel_collect(g, action, c_visit, c_scale)
                if res is None:
                    continue
                node, path, (cb, cw, ctp) = res
                eval_positions.append((cb, cw, ctp))
                eval_targets.append((node, path, ctp))

            if eval_positions:
                results = batched_evaluate(model, eval_positions, device)
                for (node, path, ctp), (priors, value) in zip(eval_targets, results):
                    if priors and not node.children:
                        node.nn_value = value
                        for move, p in priors.items():
                            node.children[move] = MCTSNode(prior=p, to_play=opponent(ctp))
                    _backprop(path, value)

        for g in movers:
            assert g.root is not None
            pi = _completed_policy(g.root, c_visit, c_scale)
            policy = [0.0 for _ in range(64)]
            for move, p in pi.items():
                if move < 64:
                    policy[move] = p

            winner_move = max(
                g.g_considered,
                key=lambda a: _root_action_score(g.root, a, g.g_gumbel, g.g_logits, c_visit, c_scale),
            )
            if g.ply < opening_plies:
                chosen = _sample_from_policy(policy)
                if chosen not in legal_moves(g.black, g.white, g.to_play):
                    chosen = winner_move
            else:
                chosen = winner_move

            planes = encode_state_planes(g.black, g.white, g.to_play)
            root_q = g.root.value
            g.raw_samples.append((planes, policy, g.to_play, root_q))

            stepped = _apply_edge(g.black, g.white, chosen, g.to_play)
            if stepped is None:
                g.done = True
                g.result = winner(g.black, g.white)
                continue
            g.black, g.white, g.to_play = stepped
            g.consecutive_passes = 0
            g.ply += 1
            g.root = None  # Gumbel rebuilds a fresh, freshly-perturbed root each move

    return games


def run_parallel_self_play(
    model: torch.nn.Module,
    total_games: int,
    parallel_games: int,
    simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    opening_plies: int,
    device: torch.device,
    value_target_blend: float = 1.0,
    fpu_reduction: float = 0.2,
    use_tree_reuse: bool = True,
    use_gumbel: bool = False,
    gumbel_max_considered: int = 16,
    gumbel_c_visit: float = 50.0,
    gumbel_c_scale: float = 1.0,
) -> Tuple[List[Sample], Dict[str, float]]:
    """Play `total_games` games in waves of `parallel_games`, batching NN evals.

    `value_target_blend` mixes the value training target as
    `blend * game_outcome + (1 - blend) * mcts_root_value`. 1.0 reproduces the
    pure-outcome AlphaZero target; lower values cut target variance.

    `fpu_reduction` sharpens PUCT search; `use_tree_reuse` carries each chosen
    subtree into the next move. `use_gumbel` switches to Gumbel AlphaZero search
    with a policy-improvement training target (tree reuse does not apply there).
    """
    all_samples: List[Sample] = []
    total_plies = 0.0
    draws = 0
    corner_sum = 0.0
    stable_sum = 0.0
    played = 0

    remaining = total_games
    while remaining > 0:
        wave = min(parallel_games, remaining)
        if use_gumbel:
            games = _play_wave_gumbel(
                model, wave, simulations, opening_plies, gumbel_max_considered,
                gumbel_c_visit, gumbel_c_scale, device,
            )
        else:
            games = _play_wave(
                model, wave, simulations, c_puct, dirichlet_alpha, dirichlet_epsilon,
                opening_plies, device, fpu_reduction, use_tree_reuse,
            )
        for g in games:
            for planes, policy, sp, root_q in g.raw_samples:
                z = _value_target(g.result, sp)
                v = value_target_blend * z + (1.0 - value_target_blend) * root_q
                all_samples.extend(symmetry_augment_sample(planes, policy, v))

            total_plies += float(max(1, g.ply))
            if g.result == EMPTY:
                draws += 1
            cb = corner_count(g.black, g.white, BLACK)
            cw = corner_count(g.black, g.white, WHITE)
            corner_sum += max(cb, cw) / 4.0
            stable_sum += approximate_stable_ratio(g.black, g.white)
            played += 1

        remaining -= wave

    stats = {
        "games": float(played),
        "avg_game_length": total_plies / max(1, played),
        "draw_rate": (100.0 * draws) / max(1, played),
        "corner_occupancy_rate": (100.0 * corner_sum) / max(1, played),
        "stability_ratio": (100.0 * stable_sum) / max(1, played),
    }
    return all_samples, stats
