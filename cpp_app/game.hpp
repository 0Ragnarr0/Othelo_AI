#pragma once

#include "board.hpp"

class Game {
public:
    Game();

    const Board& board() const;
    Cell currentPlayer() const;
    bool playMove(int row, int col);
    bool hasAnyMove(Cell player) const;
    bool passTurnIfNeeded();
    bool isGameOver() const;

private:
    Board board_;
    Cell turn_ = Cell::Black;
    int consecutivePasses_ = 0;
};
