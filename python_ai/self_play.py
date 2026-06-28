"""Batched parallel self-play.

Plays many games at once and batches every neural-network evaluation across all
active games into a single forward pass. This turns the previous batch-size-1,
fully-serial self-play into something that actually saturates a GPU.

The per-game MCTS is identical in behaviour to mcts.run_mcts (same selection,
expansion, pass handling and back-propagation); the only difference is that leaf
evaluations from independent games are collected and evaluated together.
"""
from __future__ import annotations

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
    _dirichlet_noise,
    _masked_priors,
    _select_child,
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


def _init_roots(
    movers: List[GameState],
    model: torch.nn.Module,
    device: torch.device,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    add_root_noise: bool,
) -> None:
    results = batched_evaluate(model, [(g.black, g.white, g.to_play) for g in movers], device)
    for g, (priors, _) in zip(movers, results):
        root = MCTSNode(prior=1.0, to_play=g.to_play)
        for move, p in priors.items():
            root.children[move] = MCTSNode(prior=p, to_play=opponent(g.to_play))
        if add_root_noise and root.children:
            keys = list(root.children.keys())
            noise = _dirichlet_noise(len(keys), dirichlet_alpha)
            for idx, move in enumerate(keys):
                child = root.children[move]
                child.prior = (1.0 - dirichlet_epsilon) * child.prior + dirichlet_epsilon * noise[idx]
        g.root = root


def _run_sims_batched(
    movers: List[GameState],
    simulations: int,
    c_puct: float,
    model: torch.nn.Module,
    device: torch.device,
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
                move, child = _select_child(node, c_puct)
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


def _play_wave(
    model: torch.nn.Module,
    num_games: int,
    simulations: int,
    c_puct: float,
    dirichlet_alpha: float,
    dirichlet_epsilon: float,
    opening_plies: int,
    device: torch.device,
) -> List[GameState]:
    games: List[GameState] = []
    for _ in range(num_games):
        b, w = initial_position()
        games.append(GameState(black=b, white=w, to_play=BLACK))

    while True:
        # Advance every game past forced passes / terminal until it is ready to move.
        movers: List[GameState] = []
        for g in games:
            if g.done:
                continue
            while True:
                if terminal(g.black, g.white) or g.consecutive_passes >= 2:
                    g.done = True
                    g.result = winner(g.black, g.white)
                    break
                if legal_moves(g.black, g.white, g.to_play):
                    break
                g.consecutive_passes += 1
                g.to_play = opponent(g.to_play)
            if not g.done:
                movers.append(g)

        if not movers:
            break

        _init_roots(movers, model, device, dirichlet_alpha, dirichlet_epsilon, add_root_noise=True)
        _run_sims_batched(movers, simulations, c_puct, model, device)

        for g in movers:
            policy, chosen = _select_move(g, opening_plies)
            planes = encode_state_planes(g.black, g.white, g.to_play)
            # Root Q (average search value) from the side-to-move's perspective -
            # the same perspective as the eventual game-outcome target z. Stored so
            # the trainer can blend this low-variance search value with the noisy
            # single-game outcome (KataGo-style value targets).
            root_q = g.root.value if g.root is not None else 0.0
            g.raw_samples.append((planes, policy, g.to_play, root_q))

            stepped = _apply_edge(g.black, g.white, chosen, g.to_play)
            if stepped is None:
                g.done = True
                g.result = winner(g.black, g.white)
                continue
            g.black, g.white, g.to_play = stepped
            g.consecutive_passes = 0
            g.ply += 1
            g.root = None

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
) -> Tuple[List[Sample], Dict[str, float]]:
    """Play `total_games` games in waves of `parallel_games`, batching NN evals.

    `value_target_blend` mixes the value training target as
    `blend * game_outcome + (1 - blend) * mcts_root_value`. 1.0 reproduces the
    pure-outcome AlphaZero target; lower values cut target variance.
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
        games = _play_wave(
            model, wave, simulations, c_puct, dirichlet_alpha, dirichlet_epsilon, opening_plies, device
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
