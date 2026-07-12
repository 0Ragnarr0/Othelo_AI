"""Head-to-head match between two trained Othello models.

Both models play with the SAME neutral search (PUCT, fixed sims, no Dirichlet
noise) so the result reflects *model strength*, not which search was used during
training. Colors alternate each game and the first few plies are random, so the
games are diverse and the score is statistically meaningful.

Usage (load both checkpoints at the architecture they were trained with -
default 256x20, so do NOT set OTHELLO_FILTERS/OTHELLO_BLOCKS unless you trained
with different values):

  python python_ai/head_to_head.py \
      --model-a default_nn_best.pt --model-b gumbel_nn_best.pt \
      --games 100 --simulations 400
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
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
from nn_model import create_model, load_model  # noqa: E402


def load(path: str, device: torch.device) -> torch.nn.Module:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"Model file not found: {p}")
    model = create_model(device)
    meta = load_model(p, model, device)
    if not meta:
        print(f"WARNING: {p} loaded no metadata - if you see a fresh-weights "
              f"warning above, the architecture (OTHELLO_FILTERS/OTHELLO_BLOCKS) "
              f"does not match this checkpoint.")
    model.eval()
    return model


def play_game(model_black, model_white, sims, opening_plies, device, rng) -> int:
    b, w = initial_position()
    to_play = BLACK
    passes = 0
    ply = 0
    cfg = MCTSConfig(simulations=sims, c_puct=1.5, dirichlet_epsilon=0.0,
                     fpu_reduction=0.2, use_gumbel=False)
    while passes < 2:
        legal = legal_moves(b, w, to_play)
        if not legal:
            passes += 1
            to_play = opponent(to_play)
            continue
        passes = 0
        if ply < opening_plies:
            move = rng.choice(legal)            # random opening for diversity
        else:
            model = model_black if to_play == BLACK else model_white
            _, move = run_mcts(model=model, black_bits=b, white_bits=w,
                               to_play=to_play, config=cfg, device=device,
                               add_root_noise=False)
        applied = apply_move(b, w, move, to_play)
        if applied is None:
            break
        b, w = applied
        to_play = opponent(to_play)
        ply += 1
    return winner(b, w)


def main() -> None:
    ap = argparse.ArgumentParser(description="Head-to-head match between two Othello models")
    ap.add_argument("--model-a", required=True)
    ap.add_argument("--model-b", required=True)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--simulations", type=int, default=400)
    ap.add_argument("--opening-plies", type=int, default=6)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rng = random.Random(args.seed)
    model_a = load(args.model_a, device)
    model_b = load(args.model_b, device)

    a_wins = b_wins = draws = 0
    for g in range(args.games):
        a_is_black = (g % 2 == 0)
        mb, mw = (model_a, model_b) if a_is_black else (model_b, model_a)
        result = play_game(mb, mw, args.simulations, args.opening_plies, device, rng)
        if result == EMPTY:
            draws += 1
        elif (result == BLACK and a_is_black) or (result == WHITE and not a_is_black):
            a_wins += 1
        else:
            b_wins += 1

    games = max(1, args.games)
    a_score = 100.0 * (a_wins + 0.5 * draws) / games
    print("=" * 50)
    print(f"Model A: {args.model_a}")
    print(f"Model B: {args.model_b}")
    print(f"Device: {device} | Games: {games} | Sims: {args.simulations} | "
          f"Opening plies: {args.opening_plies}")
    print(f"A: {a_wins} wins | B: {b_wins} wins | draws: {draws}")
    print(f"A score: {a_score:.1f}%   (>50% = A stronger, <50% = B stronger)")
    print("=" * 50)


if __name__ == "__main__":
    main()
