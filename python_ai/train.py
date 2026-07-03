from __future__ import annotations

import argparse
import collections
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Tuple

import torch
import torch._dynamo  # noqa: F401  (registers torch._dynamo for suppress_errors below)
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
    initial_position,
    legal_moves,
    opponent,
    winner,
)
from mcts import MCTSConfig, run_mcts  # noqa: E402
from nn_model import autocast_context, create_model, load_model, save_model  # noqa: E402
from self_play import run_parallel_self_play  # noqa: E402

# Type alias for a single training sample
Sample = Tuple[List[List[List[float]]], List[float], float]


@dataclass
class TrainingConfig:
    iterations: int
    self_play_games: int
    parallel_games: int         # games played simultaneously (batched NN evals)
    mcts_simulations: int
    opening_plies: int          # plies of stochastic move sampling per game
    c_puct: float
    dirichlet_alpha: float
    dirichlet_epsilon: float
    lr_total_iterations: int    # cosine LR horizon in global iterations (resume-safe)
    no_arena: bool              # skip arena + promotion gate; best tracks latest
    arena_games: int
    arena_opening_plies: int    # random opening plies per arena game (diversity)
    value_target_blend: float   # value target = blend*outcome + (1-blend)*root_Q
    fpu_reduction: float        # first-play-urgency reduction for PUCT search
    use_tree_reuse: bool        # carry chosen subtree into the next self-play move
    use_gumbel: bool            # use Gumbel AlphaZero search + improved-policy target
    gumbel_max_considered: int
    gumbel_c_visit: float
    gumbel_c_scale: float
    batch_size: int
    epochs: int
    learning_rate: float
    lr_min: float
    l2: float
    grad_clip: float
    replay_window: int          # keep samples from this many past iterations
    arena_threshold: float      # win-rate % needed to promote candidate
    model_path: Path
    best_model_path: Path
    report_path: Path
    state_path: Path
    device: torch.device


def soft_cross_entropy(logits: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
    return -(target_prob * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def train_network(
    model: torch.nn.Module,
    samples: List[Sample],
    cfg: TrainingConfig,
    optimizer: torch.optim.Optimizer,
) -> Dict[str, float]:
    losses = {"policy": 0.0, "value": 0.0, "total": 0.0}
    batches = 0

    for _ in range(cfg.epochs):
        random.shuffle(samples)
        for start in range(0, len(samples), cfg.batch_size):
            batch = samples[start : start + cfg.batch_size]
            if not batch:
                continue

            states = torch.tensor(
                [item[0] for item in batch], dtype=torch.float32, device=cfg.device
            )
            target_policy = torch.tensor(
                [item[1] for item in batch], dtype=torch.float32, device=cfg.device
            )
            target_value = torch.tensor(
                [[item[2]] for item in batch], dtype=torch.float32, device=cfg.device
            )

            with autocast_context(cfg.device):
                logits, values = model(states)
                p_loss = soft_cross_entropy(logits, target_policy)
                v_loss = F.mse_loss(values, target_value)
                total = p_loss + v_loss

            optimizer.zero_grad()
            total.backward()  # bf16 needs no GradScaler
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            losses["policy"] += float(p_loss.item())
            losses["value"] += float(v_loss.item())
            losses["total"] += float(total.item())
            batches += 1

    if batches > 0:
        losses = {k: v / batches for k, v in losses.items()}
    return losses


def play_match(
    candidate: torch.nn.Module,
    best: torch.nn.Module,
    cfg: TrainingConfig,
    candidate_black: bool,
) -> int:
    black_bits, white_bits = initial_position()
    to_play = BLACK
    consecutive_passes = 0
    # Full search strength for an accurate gate; arena is a small fraction of
    # self-play cost, so there is no reason to weaken it.
    arena_sims = cfg.mcts_simulations
    ply = 0

    while consecutive_passes < 2:
        legal = legal_moves(black_bits, white_bits, to_play)
        if not legal:
            consecutive_passes += 1
            to_play = opponent(to_play)
            continue

        consecutive_passes = 0

        # Arena MCTS is deterministic (no Dirichlet noise, greedy move choice), so
        # without opening variety every game would be identical and "N games" would
        # really be 2 outcomes repeated. Playing the first few plies with random
        # legal moves diversifies the games so the promotion gate is statistically
        # meaningful. Both sides randomize symmetrically, so it stays a fair test.
        if ply < cfg.arena_opening_plies:
            move = random.choice(legal)
        else:
            is_candidate = (candidate_black and to_play == BLACK) or (
                (not candidate_black) and to_play == WHITE
            )
            model = candidate if is_candidate else best
            _, move = run_mcts(
                model=model,
                black_bits=black_bits,
                white_bits=white_bits,
                to_play=to_play,
                config=MCTSConfig(
                    simulations=arena_sims,
                    c_puct=cfg.c_puct,
                    dirichlet_alpha=cfg.dirichlet_alpha,
                    dirichlet_epsilon=0.0,
                    fpu_reduction=cfg.fpu_reduction,
                    use_gumbel=cfg.use_gumbel,
                    gumbel_max_considered=cfg.gumbel_max_considered,
                    gumbel_c_visit=cfg.gumbel_c_visit,
                    gumbel_c_scale=cfg.gumbel_c_scale,
                ),
                device=cfg.device,
                add_root_noise=False,
            )

        applied = apply_move(black_bits, white_bits, move, to_play)
        if applied is None:
            break
        black_bits, white_bits = applied
        to_play = opponent(to_play)
        ply += 1

    return winner(black_bits, white_bits)


def arena_evaluate(
    candidate: torch.nn.Module,
    best: torch.nn.Module,
    cfg: TrainingConfig,
) -> Dict[str, float]:
    wins = 0
    losses = 0
    draws = 0

    for game_idx in range(cfg.arena_games):
        candidate_black = game_idx % 2 == 0
        w = play_match(candidate, best, cfg, candidate_black)

        if w == EMPTY:
            draws += 1
        elif (candidate_black and w == BLACK) or ((not candidate_black) and w == WHITE):
            wins += 1
        else:
            losses += 1

    games = max(1, cfg.arena_games)
    win_rate = (100.0 * wins) / games
    # Promotion uses match score (a draw counts as half a win) - the standard,
    # lower-variance measure of relative strength. Counting only outright wins
    # would reject an equal-or-better model that draws a lot of games.
    score_rate = (100.0 * (wins + 0.5 * draws)) / games
    return {
        "wins": float(wins),
        "losses": float(losses),
        "draws": float(draws),
        "win_rate": win_rate,
        "score_rate": score_rate,
    }


def cosine_lr(lr_max: float, lr_min: float, iteration: int, total: int) -> float:
    """Cosine annealing from lr_max down to lr_min over `total` iterations."""
    if total <= 1:
        return lr_max
    t = min(iteration - 1, total - 1)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t / (total - 1)))


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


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
    current_lr: float,
    replay_size: int,
) -> None:
    cfg.report_path.parent.mkdir(parents=True, exist_ok=True)
    with cfg.report_path.open("a", encoding="utf-8") as out:
        out.write("======================================================\n")
        out.write(f"Iteration {iteration} | LR: {current_lr:.2e} | Replay buffer: {replay_size:,} samples\n")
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
        if arena.get("skipped"):
            out.write("[EVAL]  Arena skipped (no gating; best = latest model)\n")
        else:
            out.write(
                f"[EVAL]  Arena Test vs best: {int(arena['wins'])} Wins / {int(arena['losses'])} Losses / {int(arena['draws'])} Draws\n"
            )
            line = f"[EVAL]  Candidate Score: {arena['score_rate']:.2f}% (raw win rate {arena['win_rate']:.2f}%)"
            if best_saved:
                line += " --> NEW BEST MODEL SAVED!"
            out.write(line + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Deep RL style Othello training (MCTS + residual policy/value network)"
    )
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--lr-total-iterations", type=int, default=0,
                        help="Horizon (in global iterations) the cosine LR anneals over. "
                             "0 = use --iterations. Set to the full planned length so the "
                             "schedule stays correct across pod restarts/resumes instead of "
                             "sawtoothing back to the max LR each run.")
    parser.add_argument("--self-play-games", type=int, default=512)
    parser.add_argument("--parallel-games", type=int, default=512,
                        help="Games played simultaneously; larger = better GPU use (more memory)")
    parser.add_argument("--mcts-simulations", type=int, default=800)
    parser.add_argument("--opening-plies", type=int, default=16,
                        help="Plies of stochastic (visit-proportional) move sampling per game")
    parser.add_argument("--c-puct", type=float, default=1.5)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.3)
    parser.add_argument("--dirichlet-epsilon", type=float, default=0.25)
    parser.add_argument("--arena-games", type=int, default=40,
                        help="Arena games per iteration. More = a less noisy, more "
                             "trustworthy promotion decision (cheap relative to self-play).")
    parser.add_argument("--arena-opening-plies", type=int, default=6,
                        help="Random opening plies per arena game. Arena MCTS is otherwise "
                             "deterministic, so this is what makes the games distinct and the "
                             "win rate statistically meaningful.")
    parser.add_argument("--value-target-blend", type=float, default=0.5,
                        help="Value target = blend*game_outcome + (1-blend)*MCTS_root_value. "
                             "1.0 = pure outcome (AlphaZero); lower cuts target variance "
                             "(KataGo-style). 0.5 is a safe, well-tested middle.")
    parser.add_argument("--fpu-reduction", type=float, default=0.2,
                        help="First-play-urgency reduction for PUCT search. Sharpens search "
                             "per simulation; 0 restores the old optimistic behaviour.")
    parser.add_argument("--no-tree-reuse", action="store_true",
                        help="Disable carrying the chosen subtree into the next self-play move.")
    parser.add_argument("--use-gumbel", action="store_true",
                        help="Use Gumbel AlphaZero search (Sequential Halving + improved-policy "
                             "target). Strong at low sim counts, but A/B test strength before a "
                             "trusted long run.")
    parser.add_argument("--gumbel-max-considered", type=int, default=16,
                        help="Max root actions considered by Gumbel Sequential Halving.")
    parser.add_argument("--gumbel-c-visit", type=float, default=50.0)
    parser.add_argument("--gumbel-c-scale", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=512)
    # With a replay buffer, 1 pass/iter means each sample is reused ~replay_window
    # times over its lifetime. More epochs over the buffer overfits to self-play targets.
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--replay-window", type=int, default=10,
                        help="Number of past iterations to keep in replay buffer")
    parser.add_argument("--arena-threshold", type=float, default=55.0)
    parser.add_argument("--no-arena", action="store_true",
                        help="Skip the candidate-vs-best arena and promotion gate. Modern "
                             "AlphaZero does no gating: best simply tracks the latest model. "
                             "Saves the arena's self-play games every iteration.")
    parser.add_argument("--model", default="python_ai/nn_latest.pt")
    parser.add_argument("--best-model", default="python_ai/nn_best.pt")
    parser.add_argument("--report", default="training_report.md")
    parser.add_argument("--state", default="python_ai/training_state.json")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--compile", action="store_true",
                        help="Enable torch.compile (recommended on Linux GPU; falls back to eager if unavailable)")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def maybe_compile(model: torch.nn.Module, enabled: bool, device: torch.device) -> torch.nn.Module:
    """Wrap with torch.compile when requested. Returns the original model on any
    failure (e.g. native Windows / missing C++ compiler) so training still runs.

    torch.compile is lazy, so we force a warmup forward pass here to surface
    platform failures now and fall back cleanly instead of crashing mid-run.
    """
    if not enabled:
        return model
    try:
        compiled = torch.compile(model, dynamic=True)
        was_training = model.training
        model.eval()
        with torch.no_grad(), autocast_context(device):
            compiled(torch.zeros(1, 3, 8, 8, device=device))  # trigger lazy compile now
        model.train(was_training)
    except Exception as exc:  # platform dependent; eager fallback keeps training working
        print(f"torch.compile unavailable, using eager model: {exc}")
        return model

    # Compilation works here; guard the long run so a rare per-shape graph break
    # falls back to eager instead of killing a multi-hour job.
    try:
        torch._dynamo.config.suppress_errors = True
    except Exception:
        pass
    print("torch.compile enabled (dynamic shapes).")
    return compiled


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    if device.type == "cuda":
        # Allow TF32 for the fp32 ops that bf16 autocast leaves in fp32.
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    cfg = TrainingConfig(
        iterations=max(1, args.iterations),
        self_play_games=max(1, args.self_play_games),
        parallel_games=max(1, args.parallel_games),
        mcts_simulations=max(4, args.mcts_simulations),
        opening_plies=max(0, args.opening_plies),
        c_puct=args.c_puct,
        dirichlet_alpha=args.dirichlet_alpha,
        dirichlet_epsilon=args.dirichlet_epsilon,
        lr_total_iterations=(args.lr_total_iterations if args.lr_total_iterations > 0
                             else max(1, args.iterations)),
        no_arena=args.no_arena,
        arena_games=max(2, args.arena_games),
        arena_opening_plies=max(0, args.arena_opening_plies),
        value_target_blend=min(1.0, max(0.0, args.value_target_blend)),
        fpu_reduction=max(0.0, args.fpu_reduction),
        use_tree_reuse=not args.no_tree_reuse,
        use_gumbel=args.use_gumbel,
        gumbel_max_considered=max(2, args.gumbel_max_considered),
        gumbel_c_visit=args.gumbel_c_visit,
        gumbel_c_scale=args.gumbel_c_scale,
        batch_size=max(16, args.batch_size),
        epochs=max(1, args.epochs),
        learning_rate=max(1e-6, args.lr),
        lr_min=max(0.0, args.lr_min),
        l2=max(0.0, args.l2),
        grad_clip=max(0.1, args.grad_clip),
        replay_window=max(1, args.replay_window),
        arena_threshold=args.arena_threshold,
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

    # Persistent optimizer so momentum/Adam state accumulates across iterations.
    optimizer = torch.optim.Adam(candidate.parameters(), lr=cfg.learning_rate, weight_decay=cfg.l2)

    # Compiled views are used for forward passes; the original (uncompiled) modules
    # are kept for save/load/promotion so checkpoints have clean state_dict keys.
    # They share parameter tensors, so weight updates are visible to both.
    candidate_fwd = maybe_compile(candidate, args.compile, device)
    best_fwd = maybe_compile(best, args.compile, device)

    state = load_state(cfg.state_path)
    iteration_base = int(state.get("iteration", 0))
    total_games = int(state.get("total_games", 0))

    # Sliding replay buffer: each entry is one iteration's worth of samples.
    replay_buffer: Deque[List[Sample]] = collections.deque(maxlen=cfg.replay_window)

    print(f"Device: {device}")
    print(f"Network: {candidate.NUM_BLOCKS} SE-residual blocks x {candidate.NUM_FILTERS} filters")
    print(f"Self-play: {cfg.self_play_games} games ({cfg.parallel_games} in parallel) x {cfg.mcts_simulations} sims")
    if cfg.use_gumbel:
        print(f"Search: Gumbel AlphaZero (max_considered={cfg.gumbel_max_considered}, "
              f"c_visit={cfg.gumbel_c_visit:g}, c_scale={cfg.gumbel_c_scale:g})")
    else:
        print(f"Search: PUCT (c_puct={cfg.c_puct:g}, fpu_reduction={cfg.fpu_reduction:g}, "
              f"tree_reuse={cfg.use_tree_reuse})")
    print(f"Value target: {cfg.value_target_blend:.2f}*outcome + {1.0 - cfg.value_target_blend:.2f}*root_Q")
    print(f"LR: cosine {cfg.learning_rate:g} -> {cfg.lr_min:g} over {cfg.lr_total_iterations} iterations")
    if cfg.no_arena:
        print("Arena: disabled (no promotion gate; best = latest model each iteration)")
    else:
        print(f"Arena: {cfg.arena_games} games x {cfg.mcts_simulations} sims, "
              f"{cfg.arena_opening_plies} random opening plies, promote at score >= {cfg.arena_threshold:.0f}%")
    print("Starting deep RL training...")

    for local_iter in range(1, cfg.iterations + 1):
        iteration = iteration_base + local_iter
        t0 = time.time()

        # --- Cosine LR schedule (keyed to the global iteration so a resumed run
        # continues the curve instead of jumping back to the max LR) ---
        current_lr = cosine_lr(cfg.learning_rate, cfg.lr_min, iteration, cfg.lr_total_iterations)
        set_lr(optimizer, current_lr)

        # --- Self-play (batched, many games in parallel) ---
        candidate_fwd.eval()
        new_samples, data_stats = run_parallel_self_play(
            model=candidate_fwd,
            total_games=cfg.self_play_games,
            parallel_games=cfg.parallel_games,
            simulations=cfg.mcts_simulations,
            c_puct=cfg.c_puct,
            dirichlet_alpha=cfg.dirichlet_alpha,
            dirichlet_epsilon=cfg.dirichlet_epsilon,
            opening_plies=cfg.opening_plies,
            device=cfg.device,
            value_target_blend=cfg.value_target_blend,
            fpu_reduction=cfg.fpu_reduction,
            use_tree_reuse=cfg.use_tree_reuse,
            use_gumbel=cfg.use_gumbel,
            gumbel_max_considered=cfg.gumbel_max_considered,
            gumbel_c_visit=cfg.gumbel_c_visit,
            gumbel_c_scale=cfg.gumbel_c_scale,
        )
        replay_buffer.append(new_samples)

        # Train on all samples in the replay buffer.
        all_samples: List[Sample] = [s for batch in replay_buffer for s in batch]

        # --- Training ---
        candidate_fwd.train()
        losses = train_network(candidate_fwd, all_samples, cfg, optimizer)

        # --- Arena (optional promotion gate) ---
        if cfg.no_arena:
            # No gating (modern AlphaZero): best simply follows the latest model.
            best.load_state_dict(candidate.state_dict())
            save_model(cfg.best_model_path, best, metadata={"iteration": iteration})
            best_saved = True
            arena = {"wins": 0.0, "losses": 0.0, "draws": 0.0,
                     "win_rate": 0.0, "score_rate": 0.0, "skipped": True}
        else:
            candidate_fwd.eval()
            best_fwd.eval()
            arena = arena_evaluate(candidate_fwd, best_fwd, cfg)
            best_saved = arena["score_rate"] >= cfg.arena_threshold
            if best_saved:
                best.load_state_dict(candidate.state_dict())
                save_model(cfg.best_model_path, best, metadata={"iteration": iteration})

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
            current_lr=current_lr,
            replay_size=len(all_samples),
        )

        elapsed = time.time() - t0
        if arena.get("skipped"):
            eval_str = "arena skipped"
        else:
            eval_str = (f"score={arena['score_rate']:.2f}% (win {arena['win_rate']:.2f}%)"
                        + (" BEST SAVED" if best_saved else ""))
        print(f"Iteration {iteration} | LR={current_lr:.2e} | {elapsed:.1f}s")
        print(
            f"  [LOSS] total={losses['total']:.4f}, policy={losses['policy']:.4f}, value={losses['value']:.4f}"
            f" | [EVAL] {eval_str}"
        )

    print(f"Saved latest model to {cfg.model_path}")
    print(f"Saved best model to {cfg.best_model_path}")
    print(f"Appended training summary to {cfg.report_path}")


if __name__ == "__main__":
    main()
