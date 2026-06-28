#include <array>
#include <iostream>

constexpr int SIZE = 8;
constexpr int EMPTY = 0;
constexpr int BLACK = 1;
constexpr int WHITE = 2;

using Board = std::array<std::array<int, SIZE>, SIZE>;

void initBoard(Board& board) {
    for (auto& row : board) {
        row.fill(EMPTY);
    }

    board[3][3] = WHITE;
    board[3][4] = BLACK;
    board[4][3] = BLACK;
    board[4][4] = WHITE;
}

const char* cellSymbol(int cell) {
    if (cell == BLACK) {
        return "⚫";
    }
    if (cell == WHITE) {
        return "⚪";
    }
    return "-";
}

void printBoard(const Board& board) {
    std::cout << "    ";
    for (int c = 0; c < SIZE; ++c) {
        std::cout << " " << c << "  ";
    }
    std::cout << "\n";

    for (int r = 0; r < SIZE; ++r) {
        std::cout << "   +";
        for (int c = 0; c < SIZE; ++c) {
            std::cout << "---+";
        }
        std::cout << "\n";

        std::cout << " " << r << " |";
        for (int c = 0; c < SIZE; ++c) {
            std::cout << " " << cellSymbol(board[r][c]) << " |";
        }
        std::cout << "\n";
    }

    std::cout << "   +";
    for (int c = 0; c < SIZE; ++c) {
        std::cout << "---+";
    }
    std::cout << "\n";
}

int main() {
    Board board;
    initBoard(board);

    std::cout << "Simple Othello Board\n\n";
    printBoard(board);

    return 0;
}
