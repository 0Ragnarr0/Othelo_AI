#include "game.hpp"
#include "python_bridge.hpp"

#include <cctype>
#include <iostream>
#include <string>

int main() {
    Game game;
    Cell humanColor = Cell::Black;
    char choice = 'B';

    std::cout << "Othello Hybrid Starter\n";
    std::cout << "Choose your color: [B]lack or [W]hite: ";
    if (!(std::cin >> choice)) {
        std::cout << "Invalid input. Exiting.\n";
        return 1;
    }

    choice = static_cast<char>(std::toupper(static_cast<unsigned char>(choice)));
    if (choice == 'W') {
        humanColor = Cell::White;
    } else if (choice != 'B') {
        std::cout << "Invalid choice. Please restart and pick B or W.\n";
        return 1;
    }

    const Cell aiColor = opposite(humanColor);
    std::cout << "You are " << cellName(humanColor) << " (" << static_cast<char>(humanColor)
              << "). Python AI is " << cellName(aiColor) << " (" << static_cast<char>(aiColor)
              << ").\n\n";

    // Run this app from workspace root so this relative script path resolves.
    const std::string aiScriptPath = "python_ai/infer.py";

    while (!game.isGameOver()) {
        std::cout << game.board().toPrettyString() << '\n';

        if (game.passTurnIfNeeded()) {
            std::cout << "No legal moves for " << cellName(opposite(game.currentPlayer()))
                      << ". Turn passed to " << cellName(game.currentPlayer()) << ".\n\n";
            continue;
        }

        const Cell player = game.currentPlayer();
        if (player == humanColor) {
            int row = -1;
            int col = -1;

            std::cout << "Your move (row col): ";
            if (!(std::cin >> row >> col)) {
                std::cout << "Invalid input. Exiting.\n";
                return 1;
            }

            if (!game.playMove(row, col)) {
                std::cout << "Illegal move, try again.\n\n";
                continue;
            }
        } else {
            Move move{-1, -1};
            std::string error;
            if (!requestMoveFromPython(game.board(), player, aiScriptPath, move, error)) {
                std::cout << "AI error: " << error << '\n';
                return 1;
            }

            if (move.row < 0 || move.col < 0) {
                std::cout << "AI has no legal move and passes.\n\n";
                continue;
            }

            std::cout << "AI move: " << move.row << ' ' << move.col << "\n\n";
            if (!game.playMove(move.row, move.col)) {
                std::cout << "AI returned illegal move. Exiting.\n";
                return 1;
            }
        }
    }

    const int black = game.board().countPieces(Cell::Black);
    const int white = game.board().countPieces(Cell::White);

    std::cout << "Final board:\n" << game.board().toPrettyString() << '\n';
    std::cout << "Black: " << black << " | White: " << white << '\n';
    if (black > white) {
        std::cout << "Black wins.\n";
    } else if (white > black) {
        std::cout << "White wins.\n";
    } else {
        std::cout << "Draw.\n";
    }

    return 0;
}
