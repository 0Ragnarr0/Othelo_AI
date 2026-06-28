#include "board.hpp"

#include <sstream>

namespace {
constexpr int kDirs[8][2] = {
    {-1, -1}, {-1, 0}, {-1, 1},
    {0, -1},           {0, 1},
    {1, -1},  {1, 0},  {1, 1}
};
}

Board::Board() {
    reset();
}

void Board::reset() {
    for (auto& row : cells_) {
        row.fill(Cell::Empty);
    }

    cells_[3][3] = Cell::White;
    cells_[3][4] = Cell::Black;
    cells_[4][3] = Cell::Black;
    cells_[4][4] = Cell::White;
}

Cell Board::at(int row, int col) const {
    return cells_[row][col];
}

bool Board::isOnBoard(int row, int col) const {
    return row >= 0 && row < kSize && col >= 0 && col < kSize;
}

std::vector<std::pair<int, int>> Board::collectFlips(int row, int col, Cell player) const {
    std::vector<std::pair<int, int>> flips;
    if (!isOnBoard(row, col) || cells_[row][col] != Cell::Empty) {
        return flips;
    }

    const Cell enemy = opposite(player);
    for (const auto& dir : kDirs) {
        const int dr = dir[0];
        const int dc = dir[1];

        int r = row + dr;
        int c = col + dc;
        std::vector<std::pair<int, int>> line;

        while (isOnBoard(r, c) && cells_[r][c] == enemy) {
            line.push_back({r, c});
            r += dr;
            c += dc;
        }

        if (!line.empty() && isOnBoard(r, c) && cells_[r][c] == player) {
            flips.insert(flips.end(), line.begin(), line.end());
        }
    }

    return flips;
}

bool Board::isLegalMove(int row, int col, Cell player) const {
    return !collectFlips(row, col, player).empty();
}

std::vector<Move> Board::legalMoves(Cell player) const {
    std::vector<Move> moves;
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            if (isLegalMove(r, c, player)) {
                moves.push_back({r, c});
            }
        }
    }
    return moves;
}

bool Board::applyMove(int row, int col, Cell player) {
    auto flips = collectFlips(row, col, player);
    if (flips.empty()) {
        return false;
    }

    cells_[row][col] = player;
    for (const auto& p : flips) {
        cells_[p.first][p.second] = player;
    }
    return true;
}

int Board::countPieces(Cell piece) const {
    int count = 0;
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            if (cells_[r][c] == piece) {
                ++count;
            }
        }
    }
    return count;
}

std::string Board::toPrettyString() const {
    std::ostringstream out;
    out << "  0 1 2 3 4 5 6 7\n";
    for (int r = 0; r < kSize; ++r) {
        out << r << ' ';
        for (int c = 0; c < kSize; ++c) {
            out << static_cast<char>(cells_[r][c]);
            if (c < kSize - 1) {
                out << ' ';
            }
        }
        out << '\n';
    }
    return out.str();
}

std::string Board::toCompactString() const {
    std::string s;
    s.reserve(kSize * kSize);
    for (int r = 0; r < kSize; ++r) {
        for (int c = 0; c < kSize; ++c) {
            s.push_back(static_cast<char>(cells_[r][c]));
        }
    }
    return s;
}

Cell opposite(Cell player) {
    return player == Cell::Black ? Cell::White : Cell::Black;
}

std::string cellName(Cell c) {
    if (c == Cell::Black) {
        return "Black";
    }
    if (c == Cell::White) {
        return "White";
    }
    return "Empty";
}
