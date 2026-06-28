"""Smoke test for FPU reduction, tree reuse, and Gumbel AlphaZero.

Runs a tiny untrained network on CPU and checks invariants that a correct
search must satisfy: every chosen move is legal, every policy target is a valid
probability distribution over legal moves, and none of the new code paths crash.

It does NOT measure strength (that needs a real A/B); it verifies correctness of
the machinery so a broken path can't silently corrupt training.

Run:  OTHELLO_FILTERS=8 OTHELLO_BLOCKS=1 python python_ai/smoke_search.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Keep it fast: tiny net, CPU.
os.environ.setdefault("OTHELLO_FILTERS", "8")
os.environ.setdefault("OTHELLO_BLOCKS", "1")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

import torch  # noqa: E402

from bitboard import initial_position, legal_moves, BLACK  # noqa: E402
from mcts import MCTSConfig, run_mcts  # noqa: E402
from nn_model import create_model  # noqa: E402
from self_play import run_parallel_self_play  # noqa: E402

EPS = 1e-4
failures = []


def check(cond: bool, msg: str) -> None:
    status = "ok  " if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        failures.append(msg)


def policy_is_valid(policy, legal) -> bool:
    if any(p < -EPS for p in policy):
        return False
    illegal_mass = sum(p for i, p in enumerate(policy) if i not in legal)
    total = sum(policy)
    return illegal_mass <= EPS and abs(total - 1.0) <= 1e-2


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = create_model(device)
    model.eval()

    b, w = initial_position()
    legal = legal_moves(b, w, BLACK)

    print("1) PUCT search with FPU reduction (run_mcts)")
    cfg = MCTSConfig(simulations=32, fpu_reduction=0.2)
    policy, move = run_mcts(model, b, w, BLACK, cfg, device, add_root_noise=True)
    check(move in legal, f"chosen move {move} is legal")
    check(policy_is_valid(policy, legal), "policy is a valid distribution over legal moves")

    print("2) FPU disabled still works (fpu_reduction=0)")
    policy0, move0 = run_mcts(model, b, w, BLACK, MCTSConfig(simulations=32, fpu_reduction=0.0), device, False)
    check(move0 in legal, f"chosen move {move0} is legal")
    check(policy_is_valid(policy0, legal), "policy is a valid distribution")

    print("3) Gumbel AlphaZero search (run_gumbel_mcts via config)")
    gcfg = MCTSConfig(simulations=32, use_gumbel=True, gumbel_max_considered=4)
    gpolicy, gmove = run_mcts(model, b, w, BLACK, gcfg, device, add_root_noise=False)
    check(gmove in legal, f"chosen move {gmove} is legal")
    check(policy_is_valid(gpolicy, legal), "improved policy is a valid distribution")

    print("4) Self-play: PUCT + FPU + tree reuse (2 games)")
    samples, stats = run_parallel_self_play(
        model, total_games=2, parallel_games=2, simulations=16, c_puct=1.5,
        dirichlet_alpha=0.3, dirichlet_epsilon=0.25, opening_plies=4, device=device,
        value_target_blend=0.5, fpu_reduction=0.2, use_tree_reuse=True,
    )
    check(len(samples) > 0, f"produced {len(samples)} training samples")
    check(all(abs(sum(s[1]) - 1.0) <= 1e-2 for s in samples), "all sample policies sum to ~1")
    check(all(-1.0 - EPS <= s[2] <= 1.0 + EPS for s in samples), "all value targets in [-1, 1]")
    check(58.0 <= stats["avg_game_length"] <= 60.0, f"avg game length {stats['avg_game_length']:.1f} sane")

    print("5) Self-play: Gumbel (2 games, improved-policy targets)")
    gsamples, gstats = run_parallel_self_play(
        model, total_games=2, parallel_games=2, simulations=16, c_puct=1.5,
        dirichlet_alpha=0.3, dirichlet_epsilon=0.25, opening_plies=4, device=device,
        value_target_blend=0.5, use_gumbel=True, gumbel_max_considered=4,
    )
    check(len(gsamples) > 0, f"produced {len(gsamples)} training samples")
    check(all(abs(sum(s[1]) - 1.0) <= 1e-2 for s in gsamples), "all improved-policy targets sum to ~1")
    check(all(-1.0 - EPS <= s[2] <= 1.0 + EPS for s in gsamples), "all value targets in [-1, 1]")

    print()
    if failures:
        print(f"SMOKE TEST FAILED: {len(failures)} check(s) failed")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
