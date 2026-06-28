#pragma once

#include "board.hpp"

#include <string>

bool requestMoveFromPython(
    const Board& board,
    Cell player,
    const std::string& scriptPath,
    Move& outMove,
    std::string& error
);
