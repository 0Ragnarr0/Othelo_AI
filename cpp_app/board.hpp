#pragma once

#include <array>
#include <string>
#include <utility>
#include <vector>

enum class Cell : char {
    Empty = '.',
    Black = 'B',
    White = 'W'
};

struct Move {
    int row;
    int col;
};

class Board {
public:
    static constexpr int kSize = 8;

    Board();

    void reset();
    Cell at(int row, int col) const;
    bool isOnBoard(int row, int col) const;
    bool isLegalMove(int row, int col, Cell player) const;
    std::vector<Move> legalMoves(Cell player) const;
    bool applyMove(int row, int col, Cell player);
    int countPieces(Cell piece) const;
    std::string toPrettyString() const;
    std::string toCompactString() const;

private:
    std::array<std::array<Cell, kSize>, kSize> cells_{};

    std::vector<std::pair<int, int>> collectFlips(int row, int col, Cell player) const;
};

Cell opposite(Cell player);
std::string cellName(Cell c);
