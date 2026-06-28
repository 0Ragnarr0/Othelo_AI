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


def _select_child(node: MCTSNode, c_puct: float) -> Tuple[int, MCTSNode]:
    sqrt_parent = math.sqrt(max(1, node.visits))
    best_score = -1e18
    best_move = -1
    best_child: MCTSNode | None = None
    for move, child in node.children.items():
        # child.value is from the child's (opponent's) perspective; negate it so
        # that a high score corresponds to a good move for the current player.
        q = -child.value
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
    root = MCTSNode(prior=1.0, to_play=to_play)
    priors, _ = _expand_priors_and_value(model, black_bits, white_bits, to_play, device)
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
            move, child = _select_child(node, config.c_puct)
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
