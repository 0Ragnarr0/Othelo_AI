from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
import sys

if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from bitboard import (  # noqa: E402
    BLACK,
    EMPTY,
    WHITE,
    apply_move,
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
from mcts import MCTSConfig, run_mcts  # noqa: E402
from nn_model import create_model, load_model, save_model  # noqa: E402


@dataclass
class TrainingConfig:
    iterations: int
    self_play_games: int
    mcts_simulations: int
    arena_games: int
    batch_size: int
    epochs: int
    learning_rate: float
    l2: float
    model_path: Path
    best_model_path: Path
    report_path: Path
    state_path: Path
    device: torch.device


def soft_cross_entropy(logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
    return -(target_prob * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def sample_from_policy(policy: List[float]) -> int:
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


def value_target_for_winner(w: int, player_to_move: int) -> float:
    if w == EMPTY:
        return 0.0
    return 1.0 if w == player_to_move else -1.0


def self_play_one_game(model: torch.nn.Module, cfg: TrainingConfig) -> Tuple[List[Tuple[List[List[List[float]]], List[float], float]], Dict[str, float]]:
    black_bits, white_bits = initial_position()
    to_play = BLACK
    consecutive_passes = 0
    ply = 0

    raw_samples: List[Tuple[List[List[List[float]]], List[float], int]] = []

    while consecutive_passes < 2:
        legal = legal_moves(black_bits, white_bits, to_play)
        if not legal:
            consecutive_passes += 1
            to_play = opponent(to_play)
            continue

        consecutive_passes = 0
        policy_target, best_move = run_mcts(
            model=model,
            black_bits=black_bits,
            white_bits=white_bits,
            to_play=to_play,
            config=MCTSConfig(
                simulations=cfg.mcts_simulations,
                c_puct=1.5,
                dirichlet_alpha=0.3,
                dirichlet_epsilon=0.25,
            ),
            device=cfg.device,
            add_root_noise=True,
        )

        # Higher exploration in opening, then greedy by visits.
        if ply < 16:
            chosen_move = sample_from_policy(policy_target)
            if chosen_move not in legal:
                chosen_move = best_move
        else:
            chosen_move = best_move

        state_planes = encode_state_planes(black_bits, white_bits, to_play)
        raw_samples.append((state_planes, policy_target, to_play))

        applied = apply_move(black_bits, white_bits, chosen_move, to_play)
        if applied is None:
            break

        black_bits, white_bits = applied
        to_play = opponent(to_play)
        ply += 1

        if terminal(black_bits, white_bits):
            break

    w = winner(black_bits, white_bits)
    samples: List[Tuple[List[List[List[float]]], List[float], float]] = []
    for planes, policy, sample_player in raw_samples:
        v = value_target_for_winner(w, sample_player)
        samples.extend(symmetry_augment_sample(planes, policy, v))

    corners_black = corner_count(black_bits, white_bits, BLACK)
    corners_white = corner_count(black_bits, white_bits, WHITE)
    corner_occupancy = max(corners_black, corners_white) / 4.0
    stable_ratio = approximate_stable_ratio(black_bits, white_bits)

    metrics = {
        "plies": float(max(1, ply)),
        "winner": float(w),
        "corner_occupancy": corner_occupancy,
        "stable_ratio": stable_ratio,
    }
    return samples, metrics


def run_self_play(model: torch.nn.Module, cfg: TrainingConfig) -> Tuple[List[Tuple[List[List[List[float]]], List[float], float]], Dict[str, float]]:
    all_samples: List[Tuple[List[List[List[float]]], List[float], float]] = []
    total_plies = 0.0
    draws = 0
    corner_sum = 0.0
    stable_sum = 0.0

    for _ in range(cfg.self_play_games):
        samples, metrics = self_play_one_game(model, cfg)
        all_samples.extend(samples)
        total_plies += metrics["plies"]
        corner_sum += metrics["corner_occupancy"]
        stable_sum += metrics["stable_ratio"]
        if int(metrics["winner"]) == EMPTY:
            draws += 1

    stats = {
        "games": float(cfg.self_play_games),
        "avg_game_length": total_plies / max(1, cfg.self_play_games),
        "draw_rate": (100.0 * draws) / max(1, cfg.self_play_games),
        "corner_occupancy_rate": (100.0 * corner_sum) / max(1, cfg.self_play_games),
        "stability_ratio": (100.0 * stable_sum) / max(1, cfg.self_play_games),
    }
    return all_samples, stats


def train_network(
    model: torch.nn.Module,
    samples: List[Tuple[List[List[List[float]]], List[float], float]],
    cfg: TrainingConfig,
) -> Dict[str, float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    random.shuffle(samples)

    losses = {"policy": 0.0, "value": 0.0, "total": 0.0}
    batches = 0

    for _ in range(cfg.epochs):
        random.shuffle(samples)
        for start in range(0, len(samples), cfg.batch_size):
            batch = samples[start:start + cfg.batch_size]
            if not batch:
                continue

            states = torch.tensor([item[0] for item in batch], dtype=torch.float32, device=cfg.device)
            target_policy = torch.tensor([item[1] for item in batch], dtype=torch.float32, device=cfg.device)
            target_value = torch.tensor([[item[2]] for item in batch], dtype=torch.float32, device=cfg.device)

            logits, values = model(states)
            p_loss = soft_cross_entropy(logits, target_policy)
            v_loss = F.mse_loss(values, target_value)

            l2_term = torch.tensor(0.0, device=cfg.device)
            for p in model.parameters():
                l2_term = l2_term + (p * p).sum()

            total = p_loss + v_loss + (cfg.l2 * l2_term)

            optimizer.zero_grad()
            total.backward()
            optimizer.step()

            losses["policy"] += float(p_loss.item())
            losses["value"] += float(v_loss.item())
            losses["total"] += float(total.item())
            batches += 1

    if batches > 0:
        losses = {k: v / batches for k, v in losses.items()}
    return losses


def play_match(candidate: torch.nn.Module, best: torch.nn.Module, cfg: TrainingConfig, candidate_black: bool) -> int:
    black_bits, white_bits = initial_position()
    to_play = BLACK
    consecutive_passes = 0

    while consecutive_passes < 2:
        legal = legal_moves(black_bits, white_bits, to_play)
        if not legal:
            consecutive_passes += 1
            to_play = opponent(to_play)
            continue

        consecutive_passes = 0
        model = candidate if (candidate_black and to_play == BLACK) or ((not candidate_black) and to_play == WHITE) else best
        _, move = run_mcts(
            model=model,
            black_bits=black_bits,
            white_bits=white_bits,
            to_play=to_play,
            config=MCTSConfig(simulations=max(20, cfg.mcts_simulations // 2), c_puct=1.5, dirichlet_alpha=0.3, dirichlet_epsilon=0.0),
            device=cfg.device,
            add_root_noise=False,
        )

        applied = apply_move(black_bits, white_bits, move, to_play)
        if applied is None:
            break
        black_bits, white_bits = applied
        to_play = opponent(to_play)

    return winner(black_bits, white_bits)


def arena_evaluate(candidate: torch.nn.Module, best: torch.nn.Module, cfg: TrainingConfig) -> Dict[str, float]:
    wins = 0
    losses = 0
    draws = 0

    for game_idx in range(cfg.arena_games):
        candidate_black = (game_idx % 2 == 0)
        w = play_match(candidate, best, cfg, candidate_black)

        if w == EMPTY:
            draws += 1
        elif (candidate_black and w == BLACK) or ((not candidate_black) and w == WHITE):
            wins += 1
        else:
            losses += 1

    win_rate = (100.0 * wins) / max(1, cfg.arena_games)
    return {
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_rate": win_rate,
    }


def load_state(path: Path) -> Dict[str, int]:
    if not path.exists():
        return {"iteration": 0, "total_games": 0}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"iteration": 0, "total_games": 0}


def save_state(path: Path, state: Dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def append_report(
    cfg: TrainingConfig,
    iteration: int,
    total_games: int,
    data_stats: Dict[str, float],
    losses: Dict[str, float],
    arena: Dict[str, float],
    best_saved: bool,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.report_path.open("a", encoding="utf-8") as out:
        out.write("======================================================\n")
        out.write(f"[DATA]  Self-Play Games: {cfg.self_play_games:,} (Total: {total_games:,})\n")
        out.write(
            f"[DATA]  Avg Game Length: {data_stats['avg_game_length']:.2f} moves | Draw Rate: {data_stats['draw_rate']:.2f}%\n"
        )
        out.write(
            f"[BEHAVIOR] Corner Occupancy Rate: {data_stats['corner_occupancy_rate']:.2f}% | Stability Ratio: {data_stats['stability_ratio']:.2f}%\n"
        )
        out.write(
            f"[LOSS]  Total: {losses['total']:.4f} | Policy Loss: {losses['policy']:.4f} | Value Loss: {losses['value']:.4f}\n"
        )
        out.write(
            f"[EVAL]  Arena Test vs Iteration {max(0, iteration - 1)}: {int(arena['wins'])} Wins / {int(arena['losses'])} Losses / {int(arena['draws'])} Draws\n"
        )
        line = f"[EVAL]  Candidate Win Rate: {arena['win_rate']:.2f}%"
        if best_saved:
            line += " --> NEW BEST MODEL SAVED!"
        out.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deep RL style Othello training (MCTS + policy/value network)")
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--self-play-games", type=int, default=200)
    parser.add_argument("--mcts-simulations", type=int, default=80)
    parser.add_argument("--arena-games", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-6)
    parser.add_argument("--model", default="python_ai/nn_latest.pt")
    parser.add_argument("--best-model", default="python_ai/nn_best.pt")
    parser.add_argument("--report", default="training_report.md")
    parser.add_argument("--state", default="python_ai/training_state.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    cfg = TrainingConfig(
        iterations=max(1, args.iterations),
        self_play_games=max(1, args.self_play_games),
        mcts_simulations=max(4, args.mcts_simulations),
        arena_games=max(2, args.arena_games),
        batch_size=max(16, args.batch_size),
        epochs=max(1, args.epochs),
        learning_rate=max(1e-6, args.lr),
        l2=max(0.0, args.l2),
        model_path=Path(args.model),
        best_model_path=Path(args.best_model),
        report_path=Path(args.report),
        state_path=Path(args.state),
        device=device,
    )

    candidate = create_model(device)
    best = create_model(device)

    load_model(cfg.model_path, candidate, device)
    best_meta = load_model(cfg.best_model_path, best, device)
    if not best_meta:
        best.load_state_dict(candidate.state_dict())

    state = load_state(cfg.state_path)
    iteration_base = int(state.get("iteration", 0))
    total_games = int(state.get("total_games", 0))

    print(f"Device: {device}")
    print("Starting deep RL training...")

    for local_iter in range(1, cfg.iterations + 1):
        iteration = iteration_base + local_iter
        t0 = time.time()

        samples, data_stats = run_self_play(candidate, cfg)
        losses = train_network(candidate, samples, cfg)
        arena = arena_evaluate(candidate, best, cfg)

        best_saved = False
        if arena["win_rate"] >= 55.0:
            best.load_state_dict(candidate.state_dict())
            save_model(cfg.best_model_path, best, metadata={"iteration": iteration})
            best_saved = True

        save_model(cfg.model_path, candidate, metadata={"iteration": iteration})

        total_games += cfg.self_play_games
        save_state(cfg.state_path, {"iteration": iteration, "total_games": total_games})

        append_report(
            cfg=cfg,
            iteration=iteration,
            total_games=total_games,
            data_stats=data_stats,
            losses=losses,
            arena=arena,
            best_saved=best_saved,
        )

        elapsed = time.time() - t0
        print(f"Iteration {iteration} complete in {elapsed:.1f}s")
        print(
            f"[LOSS] total={losses['total']:.4f}, policy={losses['policy']:.4f}, value={losses['value']:.4f} | "
            f"[EVAL] win_rate={arena['win_rate']:.2f}%"
        )

    print(f"Saved latest model to {cfg.model_path}")
    print(f"Saved best model to {cfg.best_model_path}")
    print(f"Appended training summary to {cfg.report_path}")


if __name__ == "__main__":
    main()
