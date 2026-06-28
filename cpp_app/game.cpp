#include "game.hpp"

Game::Game() = default;

const Board& Game::board() const {
    return board_;
}

Cell Game::currentPlayer() const {
    return turn_;
}

bool Game::playMove(int row, int col) {
    if (!board_.applyMove(row, col, turn_)) {
        return false;
    }
    turn_ = opposite(turn_);
    consecutivePasses_ = 0;
    return true;
}

bool Game::hasAnyMove(Cell player) const {
    return !board_.legalMoves(player).empty();
}

bool Game::passTurnIfNeeded() {
    if (hasAnyMove(turn_)) {
        return false;
    }
    turn_ = opposite(turn_);
    ++consecutivePasses_;
    return true;
}

bool Game::isGameOver() const {
    return consecutivePasses_ >= 2 ||
           (!hasAnyMove(Cell::Black) && !hasAnyMove(Cell::White));
}
