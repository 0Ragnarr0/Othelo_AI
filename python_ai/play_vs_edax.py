"""Benchmark your trained Othello model against Edax (the standard strong engine).

Your model plays with full PUCT MCTS at --simulations; Edax plays at --edax-level.
Colors alternate each game; the first few plies are random for variety.

------------------------------------------------------------------------------
IMPORTANT: Edax's text protocol differs slightly between versions, and this could
not be tested against a real Edax binary here. Treat `EdaxEngine` as a TEMPLATE:

  1. First run `./edax` (or `edax.exe`) by hand and type `help` to see the exact
     commands and how it reports its move.
  2. Run this script with --debug to print every line Edax sends back.
  3. If moves aren't being parsed, adjust the board chars (B/W/E) and/or the
     command sequence in EdaxEngine.get_move() to match your version.

Edax download/build: https://github.com/abulmo/edax-reversi
------------------------------------------------------------------------------
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

import random  # noqa: E402

from bitboard import (  # noqa: E402
    BLACK, EMPTY, WHITE, apply_move, index_to_rc, initial_position,
    legal_moves, opponent, rc_to_index, winner,
)
from mcts import MCTSConfig, run_mcts  # noqa: E402
from nn_model import create_model, load_model  # noqa: E402


def move_to_coord(move: int) -> str:
    r, c = index_to_rc(move)
    return f"{chr(ord('a') + c)}{r + 1}"


def coord_to_move(coord: str) -> int:
    coord = coord.strip().lower()
    c = ord(coord[0]) - ord('a')
    r = int(coord[1]) - 1
    return rc_to_index(r, c)


class EdaxEngine:
    """Minimal wrapper around the Edax binary. VERIFY against your version."""
    # Edax board characters: black, white, empty. Adjust if your Edax differs.
    B, W, E = 'X', 'O', '-'

    def __init__(self, path: str, level: int, debug: bool = False) -> None:
        self.debug = debug
        exe = Path(path).resolve()
        if not exe.exists():
            raise SystemExit(f"Edax exe not found: {exe}")
        # Launch Edax with its own folder as the working directory, so it finds
        # its data/eval.dat weights regardless of where this script was started.
        self.p = subprocess.Popen(
            [str(exe)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1, cwd=str(exe.parent),
        )
        self._send(f"level {level}")

    def _send(self, cmd: str) -> None:
        if self.debug:
            print(f"   > edax: {cmd}")
        assert self.p.stdin is not None
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def _board_str(self, black: int, white: int, to_play: int) -> str:
        cells = []
        for i in range(64):
            m = 1 << i
            cells.append(self.B if black & m else self.W if white & m else self.E)
        return "".join(cells) + " " + (self.B if to_play == BLACK else self.W)

    def get_move(self, black: int, white: int, to_play: int, legal: list[int]) -> int | None:
        # Feed Edax the exact position each turn (our board is the source of truth),
        # then let it search and announce a move.
        self._send("setboard " + self._board_str(black, white, to_play))
        self._send("go")
        assert self.p.stdout is not None
        for _ in range(400):
            line = self.p.stdout.readline()
            if not line:
                break
            if self.debug:
                print(f"   < edax: {line.rstrip()}")
            m = re.search(r"\b([a-hA-H][1-8])\b", line)
            if m:
                mv = coord_to_move(m.group(1))
                if mv in legal:        # only accept a legal coordinate
                    return mv
        return None

    def close(self) -> None:
        try:
            self._send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


def play_game(model, device, sims, edax: EdaxEngine, model_is_black: bool,
              opening_plies: int, rng: random.Random) -> int:
    black, white = initial_position()
    to_play = BLACK
    passes = 0
    ply = 0
    cfg = MCTSConfig(simulations=sims, c_puct=1.5, dirichlet_epsilon=0.0,
                     fpu_reduction=0.2, use_gumbel=False)
    while passes < 2:
        legal = legal_moves(black, white, to_play)
        if not legal:
            passes += 1
            to_play = opponent(to_play)
            continue
        passes = 0
        model_turn = (model_is_black and to_play == BLACK) or \
                     (not model_is_black and to_play == WHITE)
        if ply < opening_plies:
            move = rng.choice(legal)
        elif model_turn:
            _, move = run_mcts(model=model, black_bits=black, white_bits=white,
                               to_play=to_play, config=cfg, device=device,
                               add_root_noise=False)
        else:
            move = edax.get_move(black, white, to_play, legal)
            if move is None:
                print("   [warn] couldn't parse Edax move; picking randomly. "
                      "Run with --debug and check the protocol.")
                move = rng.choice(legal)
        applied = apply_move(black, white, move, to_play)
        if applied is None:
            break
        black, white = applied
        to_play = opponent(to_play)
        ply += 1
    return winner(black, white)


def main() -> None:
    ap = argparse.ArgumentParser(description="Match your model against Edax")
    ap.add_argument("--model", required=True, help="path to nn_best.pt")
    ap.add_argument("--edax", required=True, help="path to the edax binary")
    ap.add_argument("--edax-level", type=int, default=6, help="Edax search level (strength)")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--simulations", type=int, default=800, help="your model's MCTS sims")
    ap.add_argument("--opening-plies", type=int, default=4)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--debug", action="store_true", help="print Edax's raw I/O")
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(args.model).exists():
        raise SystemExit(f"Model not found: {args.model}")
    model = create_model(device)
    load_model(Path(args.model), model, device)
    model.eval()

    rng = random.Random(args.seed)
    edax = EdaxEngine(args.edax, args.edax_level, debug=args.debug)

    wins = losses = draws = 0
    try:
        for g in range(args.games):
            model_is_black = (g % 2 == 0)
            result = play_game(model, device, args.simulations, edax,
                               model_is_black, args.opening_plies, rng)
            if result == EMPTY:
                draws += 1
            elif (result == BLACK and model_is_black) or (result == WHITE and not model_is_black):
                wins += 1
            else:
                losses += 1
            print(f"Game {g + 1}/{args.games}: model={'B' if model_is_black else 'W'} "
                  f"-> running W/L/D = {wins}/{losses}/{draws}")
    finally:
        edax.close()

    games = max(1, args.games)
    score = 100.0 * (wins + 0.5 * draws) / games
    print("=" * 50)
    print(f"Model {args.simulations} sims  vs  Edax level {args.edax_level}")
    print(f"Wins {wins} | Losses {losses} | Draws {draws}  over {games} games")
    print(f"Model score: {score:.1f}%   (>50% = your model is beating this Edax level)")
    print("=" * 50)


if __name__ == "__main__":
    main()
