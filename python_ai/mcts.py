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


def _evaluate_leaf(
    model: torch.nn.Module,
    black_bits: int,
    white_bits: int,
    to_play: int,
    device: torch.device,
) -> Tuple[Dict[int, float], float]:
    if terminal(black_bits, white_bits):
        w = winner(black_bits, white_bits)
        if w == EMPTY:
            return {}, 0.0
        return {}, 1.0 if w == to_play else -1.0

    legal = legal_moves(black_bits, white_bits, to_play)
    if not legal:
        # No move for side to play: pass with neutral prior and leaf value from opponent state.
        opp = opponent(to_play)
        priors, value = _evaluate_leaf(model, black_bits, white_bits, opp, device)
        return priors, -value

    with torch.no_grad():
        x = _encode_tensor(black_bits, white_bits, to_play, device)
        policy_logits, value = model(x)

    priors = _masked_priors(policy_logits[0], legal)
    leaf_value = float(value.item())
    return priors, leaf_value


def _dirichlet_noise(size: int, alpha: float) -> List[float]:
    if size <= 0:
        return []
    samples = [random.gammavariate(alpha, 1.0) for _ in range(size)]
    total = sum(samples)
    if total <= 0.0:
        return [1.0 / size for _ in range(size)]
    return [s / total for s in samples]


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
    priors, _ = _evaluate_leaf(model, black_bits, white_bits, to_play, device)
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

        while node.children:
            sqrt_parent = math.sqrt(max(1, node.visits))
            best_score = -1e18
            best_move = -1
            best_child = None
            for move, child in node.children.items():
                q = child.value
                u = config.c_puct * child.prior * sqrt_parent / (1 + child.visits)
                score = q + u
                if score > best_score:
                    best_score = score
                    best_move = move
                    best_child = child

            assert best_child is not None
            applied = apply_move(cur_black, cur_white, best_move, cur_to_play)
            if applied is None:
                # Should not happen for legal child, but guard against corrupt state.
                break

            cur_black, cur_white = applied
            cur_to_play = opponent(cur_to_play)
            node = best_child
            path.append(node)

        priors, leaf_value = _evaluate_leaf(model, cur_black, cur_white, cur_to_play, device)
        if not terminal(cur_black, cur_white) and priors and not node.children:
            for move, p in priors.items():
                node.children[move] = MCTSNode(prior=p, to_play=opponent(cur_to_play))

        value = leaf_value
        for visited in reversed(path):
            visited.visits += 1
            visited.value_sum += value
            value = -value

    policy = [0.0 for _ in range(64)]
    total_visits = sum(child.visits for child in root.children.values())
    if total_visits > 0:
        for move, child in root.children.items():
            policy[move] = child.visits / total_visits

    if not root.children:
        return policy, -1

    best_move = max(root.children.items(), key=lambda kv: kv[1].visits)[0]
    return policy, best_move
