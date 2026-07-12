"""Per-square importance heat map from EDAX self-play (strong play).

Random-play maps reveal structural patterns (corners) but miss strategic ones.
Strong play should surface them -- notably X-squares (diagonally next to corners)
turning NEGATIVE, because Edax punishes them by taking the corner.

Run:
  python python_ai/edax_heatmap.py --edax C:\\edax\\wEdax-x86-64.exe --games 200
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from bitboard import (  # noqa: E402
    BLACK, EMPTY, WHITE, apply_move, initial_position, legal_moves,
    opponent, piece_at, winner,
)
from play_vs_edax import EdaxEngine  # noqa: E402


def edax_heatmap(edax, games, opening_plies, rng):
    sb = [0.0]*64; cb = [0]*64; sw = [0.0]*64; cw = [0]*64
    bw = ww = dr = 0
    for g in range(games):
        b, w = initial_position(); tp = BLACK; passes = 0; ply = 0; boards = []
        while passes < 2:
            legal = legal_moves(b, w, tp)
            if not legal:
                passes += 1; tp = opponent(tp); continue
            passes = 0
            boards.append((b, w))
            if ply < opening_plies:
                mv = rng.choice(legal)                    # random opening for diversity
            else:
                mv = edax.get_move(b, w, tp, legal)       # Edax plays (strong)
                if mv is None:
                    mv = rng.choice(legal)
            ap = apply_move(b, w, mv, tp)
            if ap is None:
                break
            b, w = ap; tp = opponent(tp); ply += 1
        boards.append((b, w))
        res = winner(b, w)
        outcome = 1.0 if res == BLACK else -1.0 if res == WHITE else 0.0
        if res == BLACK: bw += 1
        elif res == WHITE: ww += 1
        else: dr += 1
        for (bb, ww_) in boards:
            for s in range(64):
                p = piece_at(bb, ww_, s)
                if p == BLACK: sb[s] += outcome; cb[s] += 1
                elif p == WHITE: sw[s] += outcome; cw[s] += 1
        if (g + 1) % 25 == 0:
            print(f"  ...{g+1}/{games} games", flush=True)
    imp = [(sb[s]/cb[s] if cb[s] else 0) - (sw[s]/cw[s] if cw[s] else 0) for s in range(64)]
    return imp, (bw, ww, dr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edax", required=True)
    ap.add_argument("--edax-level", type=int, default=8)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--opening-plies", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    edax = EdaxEngine(args.edax, args.edax_level, debug=args.debug)
    try:
        imp, (bw, ww, dr) = edax_heatmap(edax, args.games, args.opening_plies, rng)
    finally:
        edax.close()

    print(f"\nEdax self-play heat map (level {args.edax_level}, {args.games} games):")
    print(f"results: Black {bw} / White {ww} / Draw {dr}")
    for r in range(8):
        print("  " + " ".join(f"{imp[r*8+c]:+6.2f}" for c in range(8)))
    corners = [0, 7, 56, 63]
    xsq = [9, 14, 49, 54]
    print(f"\ncorner avg:   {sum(imp[s] for s in corners)/4:+.2f}")
    print(f"X-square avg: {sum(imp[s] for s in xsq)/4:+.2f}   "
          f"(engines rate these strongly NEGATIVE; random play did NOT)")


if __name__ == "__main__":
    main()
