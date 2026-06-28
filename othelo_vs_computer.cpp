#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int SIZE = 8;
constexpr int EMPTY = 0;
constexpr int BLACK = 1;
constexpr int WHITE = 2;

constexpr std::array<std::array<int, 2>, 8> DIRECTIONS = {{{-1, -1}, {-1, 0}, {-1, 1},
															{0, -1},           {0, 1},
															{1, -1},  {1, 0},  {1, 1}}};

using Board = std::array<std::array<int, SIZE>, SIZE>;

struct Move {
	int row = -1;
	int col = -1;
};

struct GameResult {
	int blackCount = 0;
	int whiteCount = 0;
	int winner = EMPTY;
	int plies = 0;
};

struct TrainingStats {
	int games = 0;
	int totalPlies = 0;
	int blackWins = 0;
	int whiteWins = 0;
	int draws = 0;
};

bool inBounds(int row, int col) {
	return row >= 0 && row < SIZE && col >= 0 && col < SIZE;
}

int opponentOf(int player) {
	return player == BLACK ? WHITE : BLACK;
}

void initBoard(Board &board) {
	for (auto &row : board) {
		row.fill(EMPTY);
	}

	board[3][3] = WHITE;
	board[3][4] = BLACK;
	board[4][3] = BLACK;
	board[4][4] = WHITE;
}

char pieceSymbol(int piece) {
	if (piece == BLACK) {
		return 'B';
	}
	if (piece == WHITE) {
		return 'W';
	}
	return '.';
}

void printBoard(const Board &board) {
	std::cout << "\n    ";
	for (int c = 0; c < SIZE; ++c) {
		std::cout << "  " << static_cast<char>('a' + c) << " ";
	}
	std::cout << "\n";

	std::cout << "   +";
	for (int c = 0; c < SIZE; ++c) {
		std::cout << "---+";
	}
	std::cout << "\n";

	for (int r = 0; r < SIZE; ++r) {
		std::cout << " " << (r + 1) << " |";
		for (int c = 0; c < SIZE; ++c) {
			std::cout << ' ' << pieceSymbol(board[r][c]) << " |";
		}
		std::cout << "\n   +";
		for (int c = 0; c < SIZE; ++c) {
			std::cout << "---+";
		}
		std::cout << "\n";
	}
}

int countFlipsInDirection(const Board &board, int row, int col, int dr, int dc, int player) {
	int opponent = opponentOf(player);
	int currentRow = row + dr;
	int currentCol = col + dc;
	int seenOpponent = 0;

	while (inBounds(currentRow, currentCol) && board[currentRow][currentCol] == opponent) {
		++seenOpponent;
		currentRow += dr;
		currentCol += dc;
	}

	if (seenOpponent == 0 || !inBounds(currentRow, currentCol) || board[currentRow][currentCol] != player) {
		return 0;
	}

	return seenOpponent;
}

bool isValidMove(const Board &board, int row, int col, int player) {
	if (!inBounds(row, col) || board[row][col] != EMPTY) {
		return false;
	}

	for (const auto &dir : DIRECTIONS) {
		if (countFlipsInDirection(board, row, col, dir[0], dir[1], player) > 0) {
			return true;
		}
	}

	return false;
}

std::vector<Move> legalMoves(const Board &board, int player) {
	std::vector<Move> moves;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (isValidMove(board, r, c, player)) {
				moves.push_back({r, c});
			}
		}
	}
	return moves;
}

int applyMove(Board &board, int row, int col, int player) {
	if (!isValidMove(board, row, col, player)) {
		return 0;
	}

	int totalFlipped = 0;
	board[row][col] = player;

	for (const auto &dir : DIRECTIONS) {
		int flips = countFlipsInDirection(board, row, col, dir[0], dir[1], player);
		for (int step = 1; step <= flips; ++step) {
			board[row + dir[0] * step][col + dir[1] * step] = player;
		}
		totalFlipped += flips;
	}

	return totalFlipped;
}

std::optional<Move> parseMoveInput(const std::string &token) {
	if (token.size() < 2 || token.size() > 3) {
		return std::nullopt;
	}

	char file = static_cast<char>(std::tolower(static_cast<unsigned char>(token[0])));
	if (file < 'a' || file > 'h') {
		return std::nullopt;
	}

	int rank = 0;
	try {
		rank = std::stoi(token.substr(1));
	} catch (...) {
		return std::nullopt;
	}

	if (rank < 1 || rank > 8) {
		return std::nullopt;
	}

	return Move{rank - 1, file - 'a'};
}

std::pair<int, int> pieceCounts(const Board &board) {
	int black = 0;
	int white = 0;
	for (const auto &row : board) {
		for (int cell : row) {
			if (cell == BLACK) {
				++black;
			} else if (cell == WHITE) {
				++white;
			}
		}
	}
	return {black, white};
}

int positionalWeight(int row, int col) {
	static constexpr int WEIGHTS[SIZE][SIZE] = {
		{120, -20, 20, 5, 5, 20, -20, 120},
		{-20, -40, -5, -5, -5, -5, -40, -20},
		{20, -5, 15, 3, 3, 15, -5, 20},
		{5, -5, 3, 3, 3, 3, -5, 5},
		{5, -5, 3, 3, 3, 3, -5, 5},
		{20, -5, 15, 3, 3, 15, -5, 20},
		{-20, -40, -5, -5, -5, -5, -40, -20},
		{120, -20, 20, 5, 5, 20, -20, 120},
	};

	return WEIGHTS[row][col];
}

int countDiscs(const Board &board, int player) {
	int count = 0;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (board[r][c] == player) {
				++count;
			}
		}
	}
	return count;
}

int countEmpty(const Board &board) {
	int empty = 0;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (board[r][c] == EMPTY) {
				++empty;
			}
		}
	}
	return empty;
}

int countCorners(const Board &board, int player) {
	int corners = 0;
	if (board[0][0] == player) {
		++corners;
	}
	if (board[0][SIZE - 1] == player) {
		++corners;
	}
	if (board[SIZE - 1][0] == player) {
		++corners;
	}
	if (board[SIZE - 1][SIZE - 1] == player) {
		++corners;
	}
	return corners;
}

int countCornerAdjacents(const Board &board, int player) {
	int score = 0;
	const std::array<std::array<int, 2>, 12> nearCorners = {{{0, 1}, {1, 0}, {1, 1},
																 {0, 6}, {1, 6}, {1, 7},
																 {6, 0}, {6, 1}, {7, 1},
																 {6, 6}, {6, 7}, {7, 6}}};

	for (const auto &p : nearCorners) {
		if (board[p[0]][p[1]] == player) {
			++score;
		}
	}
	return score;
}

int countFrontierDiscs(const Board &board, int player) {
	int frontier = 0;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (board[r][c] != player) {
				continue;
			}

			for (const auto &dir : DIRECTIONS) {
				int nr = r + dir[0];
				int nc = c + dir[1];
				if (inBounds(nr, nc) && board[nr][nc] == EMPTY) {
					++frontier;
					break;
				}
			}
		}
	}
	return frontier;
}

int quickMoveScore(const Board &board, const Move &move, int player) {
	Board trial = board;
	int flipped = applyMove(trial, move.row, move.col, player);
	int score = positionalWeight(move.row, move.col);

	if ((move.row == 0 || move.row == SIZE - 1) && (move.col == 0 || move.col == SIZE - 1)) {
		score += 120;
	}

	int oppMobility = static_cast<int>(legalMoves(trial, opponentOf(player)).size());
	score += flipped * 6;
	score -= oppMobility * 3;
	return score;
}

int evaluateBoard(const Board &board, int maximizingPlayer) {
	const int minimizingPlayer = opponentOf(maximizingPlayer);
	const int empties = countEmpty(board);

	const int myDiscs = countDiscs(board, maximizingPlayer);
	const int oppDiscs = countDiscs(board, minimizingPlayer);
	const int discDiff = myDiscs - oppDiscs;

	const int myMobility = static_cast<int>(legalMoves(board, maximizingPlayer).size());
	const int oppMobility = static_cast<int>(legalMoves(board, minimizingPlayer).size());
	const int mobilityDiff = myMobility - oppMobility;

	const int myCorners = countCorners(board, maximizingPlayer);
	const int oppCorners = countCorners(board, minimizingPlayer);
	const int cornerDiff = myCorners - oppCorners;

	const int myNearCorners = countCornerAdjacents(board, maximizingPlayer);
	const int oppNearCorners = countCornerAdjacents(board, minimizingPlayer);
	const int nearCornerDiff = myNearCorners - oppNearCorners;

	const int myFrontier = countFrontierDiscs(board, maximizingPlayer);
	const int oppFrontier = countFrontierDiscs(board, minimizingPlayer);
	const int frontierDiff = myFrontier - oppFrontier;

	int positionalDiff = 0;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (board[r][c] == maximizingPlayer) {
				positionalDiff += positionalWeight(r, c);
			} else if (board[r][c] == minimizingPlayer) {
				positionalDiff -= positionalWeight(r, c);
			}
		}
	}

	if (empties <= 10) {
		return (discDiff * 25) + (cornerDiff * 500) + (mobilityDiff * 8) - (frontierDiff * 4) + positionalDiff;
	}

	return (discDiff * 3) + (mobilityDiff * 22) + (cornerDiff * 350) - (nearCornerDiff * 40) - (frontierDiff * 6) + positionalDiff;
}

int chooseSearchDepth(const Board &board) {
	const int empties = countEmpty(board);
	if (empties > 44) {
		return 4;
	}
	if (empties > 24) {
		return 5;
	}
	if (empties > 14) {
		return 6;
	}
	return 8;
}

std::uint64_t boardHash(const Board &board, int playerToMove) {
	std::uint64_t h = 1469598103934665603ULL;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			h ^= static_cast<std::uint64_t>(board[r][c] + 3 * (r * SIZE + c + 1));
			h *= 1099511628211ULL;
		}
	}
	h ^= static_cast<std::uint64_t>(playerToMove * 1315423911U);
	h *= 1099511628211ULL;
	return h;
}

struct TranspositionEntry {
	int depth = 0;
	int score = 0;
};

int negamax(const Board &board, int currentPlayer, int maximizingPlayer, int depth, int alpha, int beta,
			int consecutivePasses, std::unordered_map<std::uint64_t, TranspositionEntry> &tt) {
	if (depth == 0 || consecutivePasses >= 2) {
		return evaluateBoard(board, maximizingPlayer);
	}

	const std::uint64_t key = boardHash(board, currentPlayer) ^ (static_cast<std::uint64_t>(depth) << 48);
	const auto it = tt.find(key);
	if (it != tt.end() && it->second.depth >= depth) {
		return it->second.score;
	}

	std::vector<Move> moves = legalMoves(board, currentPlayer);
	if (moves.empty()) {
		const int passScore = -negamax(board, opponentOf(currentPlayer), maximizingPlayer, depth - 1, -beta, -alpha,
				consecutivePasses + 1, tt);
		tt[key] = TranspositionEntry{depth, passScore};
		return passScore;
	}

	std::sort(moves.begin(), moves.end(), [&](const Move &a, const Move &b) {
		return quickMoveScore(board, a, currentPlayer) > quickMoveScore(board, b, currentPlayer);
	});

	int best = std::numeric_limits<int>::min();
	for (const Move &move : moves) {
		Board trial = board;
		applyMove(trial, move.row, move.col, currentPlayer);

		const int score = -negamax(trial, opponentOf(currentPlayer), maximizingPlayer, depth - 1, -beta, -alpha, 0, tt);
		best = std::max(best, score);
		alpha = std::max(alpha, score);
		if (alpha >= beta) {
			break;
		}
	}

	tt[key] = TranspositionEntry{depth, best};
	return best;
}

Move chooseComputerMove(const Board &board, int player, std::mt19937 &rng, double exploreRate) {
	std::vector<Move> moves = legalMoves(board, player);
	std::uniform_real_distribution<double> chance(0.0, 1.0);

	if (moves.empty()) {
		return Move{-1, -1};
	}

	if (chance(rng) < exploreRate) {
		std::uniform_int_distribution<int> pick(0, static_cast<int>(moves.size() - 1));
		return moves[pick(rng)];
	}

	const int depth = chooseSearchDepth(board);
	std::sort(moves.begin(), moves.end(), [&](const Move &a, const Move &b) {
		return quickMoveScore(board, a, player) > quickMoveScore(board, b, player);
	});

	Move best = moves.front();
	int bestScore = std::numeric_limits<int>::min();
	std::unordered_map<std::uint64_t, TranspositionEntry> tt;
	tt.reserve(100000);

	for (const Move &move : moves) {
		Board trial = board;
		applyMove(trial, move.row, move.col, player);

		const int score = -negamax(trial, opponentOf(player), player, depth - 1,
				std::numeric_limits<int>::min() / 2,
				std::numeric_limits<int>::max() / 2, 0, tt);

		if (score > bestScore) {
			bestScore = score;
			best = move;
		}
	}

	return best;
}

GameResult playSingleGame(bool humanVsComputer, int humanColor, std::mt19937 &rng, double exploreRate,
						  bool verbose) {
	Board board;
	initBoard(board);

	int currentPlayer = BLACK;
	int consecutivePasses = 0;
	int plies = 0;

	if (verbose) {
		printBoard(board);
	}

	while (consecutivePasses < 2) {
		std::vector<Move> moves = legalMoves(board, currentPlayer);
		if (moves.empty()) {
			++consecutivePasses;
			if (verbose) {
				std::cout << (currentPlayer == BLACK ? "Black" : "White") << " has no legal moves and passes.\n";
			}
			currentPlayer = opponentOf(currentPlayer);
			continue;
		}

		consecutivePasses = 0;
		Move chosen;

		if (humanVsComputer && currentPlayer == humanColor) {
			while (true) {
				std::string token;
				std::cout << "Your move (e.g., d3): ";
				std::cin >> token;

				auto parsed = parseMoveInput(token);
				if (!parsed.has_value() || !isValidMove(board, parsed->row, parsed->col, currentPlayer)) {
					std::cout << "Invalid move. Try again.\n";
					continue;
				}

				chosen = parsed.value();
				break;
			}
		} else {
			chosen = chooseComputerMove(board, currentPlayer, rng, exploreRate);
			if (verbose) {
				char file = static_cast<char>('a' + chosen.col);
				int rank = chosen.row + 1;
				std::cout << (currentPlayer == BLACK ? "Black" : "White") << " AI plays " << file << rank << "\n";
			}
		}

		applyMove(board, chosen.row, chosen.col, currentPlayer);
		++plies;

		if (verbose) {
			printBoard(board);
		}

		currentPlayer = opponentOf(currentPlayer);
	}

	auto [blackCount, whiteCount] = pieceCounts(board);
	int winner = EMPTY;
	if (blackCount > whiteCount) {
		winner = BLACK;
	} else if (whiteCount > blackCount) {
		winner = WHITE;
	}

	if (verbose) {
		std::cout << "\nFinal score - Black: " << blackCount << " White: " << whiteCount << "\n";
		if (winner == EMPTY) {
			std::cout << "Result: Draw (reward 0)\n";
		} else {
			std::cout << "Winner: " << (winner == BLACK ? "Black" : "White")
					  << " (winner reward +1, loser reward -1)\n";
		}
	}

	return GameResult{blackCount, whiteCount, winner, plies};
}

void updateTrainingStats(TrainingStats &stats, const GameResult &result) {
	++stats.games;
	stats.totalPlies += result.plies;
	if (result.winner == BLACK) {
		++stats.blackWins;
	} else if (result.winner == WHITE) {
		++stats.whiteWins;
	} else {
		++stats.draws;
	}
}

void printTrainingStats(const TrainingStats &stats) {
	double avgLength = stats.games == 0 ? 0.0 : static_cast<double>(stats.totalPlies) / stats.games;
	double drawRate = stats.games == 0 ? 0.0 : (100.0 * stats.draws) / stats.games;

	std::cout << "\n[DATA] Self-Play Games: " << stats.games << "\n";
	std::cout << "[DATA] Avg Game Length: " << std::fixed << std::setprecision(2) << avgLength
			  << " moves | Draw Rate: " << drawRate << "%\n";
	std::cout << "[EVAL] Wins (Black/White/Draw): " << stats.blackWins << "/" << stats.whiteWins << "/"
			  << stats.draws << "\n";
}

void runPlayMode(std::mt19937 &rng) {
	std::cout << "Choose your color: (1) Black moves first, (2) White moves second: ";
	int colorChoice = 1;
	std::cin >> colorChoice;
	int humanColor = (colorChoice == 2) ? WHITE : BLACK;

	std::cout << "\nMode: Human vs Computer\n";
	std::cout << "Input moves like a1, d3, h8.\n";
	playSingleGame(true, humanColor, rng, 0.0, true);
}

void runTrainingMode(std::mt19937 &rng) {
	int games = 1000;
	std::cout << "Number of self-play games to simulate: ";
	if (!(std::cin >> games) || games <= 0) {
		std::cout << "Invalid count. Defaulting to 1000 games.\n";
		games = 1000;
	}

	TrainingStats stats;
	for (int i = 0; i < games; ++i) {
		GameResult result = playSingleGame(false, BLACK, rng, 0.15, false);
		updateTrainingStats(stats, result);
	}

	std::cout << "\nMode: Training (self-play baseline)\n";
	std::cout << "Rewards: winner +1, draw 0, loser -1\n";
	printTrainingStats(stats);
	std::cout << "\nNote: Uses alpha-beta search with improved evaluation. You can still add MCTS + neural network later.\n";
}

} // namespace

int main() {
	std::random_device rd;
	std::mt19937 rng(rd());

	std::cout << "Othello AI - choose mode\n";
	std::cout << "1. Use model for moves (play vs computer)\n";
	std::cout << "2. Training mode (self-play simulation)\n";
	std::cout << "Enter 1 or 2: ";

	int mode = 0;
	std::cin >> mode;

	if (mode == 1) {
		runPlayMode(rng);
	} else if (mode == 2) {
		runTrainingMode(rng);
	} else {
		std::cout << "Invalid mode selected.\n";
	}

	return 0;
}
