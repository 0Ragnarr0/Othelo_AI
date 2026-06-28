#include "python_bridge.hpp"

#include <cstdio>
#include <sstream>

bool requestMoveFromPython(
    const Board& board,
    Cell player,
    const std::string& scriptPath,
    Move& outMove,
    std::string& error
) {
    const std::string compact = board.toCompactString();
    const std::string playerChar(1, static_cast<char>(player));

    const std::string command =
        "python \"" + scriptPath + "\" --board " + compact + " --player " + playerChar;

    FILE* pipe = nullptr;
#if defined(_WIN32)
    pipe = _popen(command.c_str(), "r");
#else
    pipe = popen(command.c_str(), "r");
#endif
    if (!pipe) {
        error = "Failed to run Python process. Make sure Python is installed and in PATH.";
        return false;
    }

    std::string output;
    char buffer[256];
    while (fgets(buffer, static_cast<int>(sizeof(buffer)), pipe) != nullptr) {
        output += buffer;
    }

#if defined(_WIN32)
    const int exitCode = _pclose(pipe);
#else
    const int exitCode = pclose(pipe);
#endif
    if (exitCode != 0) {
        error = "Python script failed. Output:\n" + output;
        return false;
    }

    std::istringstream in(output);
    int row = -1;
    int col = -1;
    if (!(in >> row >> col)) {
        error = "Could not parse AI move from Python output: " + output;
        return false;
    }

    outMove = {row, col};
    return true;
}
