from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from bitboard import BLACK, WHITE, from_compact, index_to_rc, legal_moves  # noqa: E402
from mcts import MCTSConfig, run_mcts  # noqa: E402
from nn_model import create_model, load_model  # noqa: E402


def player_code(ch: str) -> int:
    return BLACK if ch == "B" else WHITE


def main() -> None:
    parser = argparse.ArgumentParser(description="Infer Othello move using trained NN + MCTS model")
    parser.add_argument("--board", required=True, help="64-char board, row-major")
    parser.add_argument("--player", required=True, choices=["B", "W"])
    parser.add_argument("--model", default="python_ai/nn_latest.pt")
    parser.add_argument("--best-model", default="python_ai/nn_best.pt")
    parser.add_argument("--use-best", action="store_true")
    parser.add_argument("--simulations", type=int, default=400)
    parser.add_argument("--fpu-reduction", type=float, default=0.2)
    parser.add_argument("--use-gumbel", action="store_true",
                        help="Use Gumbel AlphaZero search instead of PUCT.")
    args = parser.parse_args()

    model_path = Path(args.best_model if args.use_best else args.model)
    if not model_path.exists():
        model_path = Path(args.model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(device)
    load_model(model_path, model, device)
    model.eval()

    black_bits, white_bits = from_compact(args.board)
    to_play = player_code(args.player)

    legal = legal_moves(black_bits, white_bits, to_play)
    if not legal:
        print("-1 -1")
        return

    _, move = run_mcts(
        model=model,
        black_bits=black_bits,
        white_bits=white_bits,
        to_play=to_play,
        config=MCTSConfig(
            simulations=max(4, args.simulations),
            c_puct=1.5,
            dirichlet_alpha=0.3,
            dirichlet_epsilon=0.0,
            fpu_reduction=max(0.0, args.fpu_reduction),
            use_gumbel=args.use_gumbel,
        ),
        device=device,
        add_root_noise=False,
    )

    if move < 0:
        move = legal[0]
    row, col = index_to_rc(move)
    print(f"{row} {col}")


if __name__ == "__main__":
    main()
