#include <algorithm>
#include <array>
#include <cstdint>
#include <cctype>
#include <ctime>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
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

struct FeatureVector {
	double discDiff = 0.0;
	double mobilityDiff = 0.0;
	double cornerDiff = 0.0;
	double nearCornerDiff = 0.0;
	double frontierDiff = 0.0;
	double positionalDiff = 0.0;
};

struct AIWeights {
	double discDiff = 0.60;
	double mobilityDiff = 2.20;
	double cornerDiff = 5.50;
	double nearCornerDiff = -2.10;
	double frontierDiff = -0.60;
	double positionalDiff = 1.00;
};

struct GameTrace {
	FeatureVector blackSum;
	FeatureVector whiteSum;
	int blackSamples = 0;
	int whiteSamples = 0;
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

struct ArenaStats {
	int games = 0;
	int candidateWins = 0;
	int candidateLosses = 0;
	int draws = 0;
	double candidateWinRate = 0.0;
};

enum class SearchEngine {
	AlphaBeta,
	MCTS
};

struct MCTSConfig {
	int simulations = 200;
	double exploration = 1.414;
};

constexpr const char *MODEL_FILE = "othello_model_weights.txt";
constexpr const char *BEST_MODEL_FILE = "othello_best_model_weights.txt";
constexpr const char *TRAINING_REPORT_FILE = "training_report.md";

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

bool isTerminalPosition(const Board &board) {
	return legalMoves(board, BLACK).empty() && legalMoves(board, WHITE).empty();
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

FeatureVector extractFeatures(const Board &board, int player) {
	const int enemy = opponentOf(player);
	const int discDiff = countDiscs(board, player) - countDiscs(board, enemy);
	const int mobilityDiff = static_cast<int>(legalMoves(board, player).size()) -
							 static_cast<int>(legalMoves(board, enemy).size());
	const int cornerDiff = countCorners(board, player) - countCorners(board, enemy);
	const int nearCornerDiff = countCornerAdjacents(board, player) - countCornerAdjacents(board, enemy);
	const int frontierDiff = countFrontierDiscs(board, player) - countFrontierDiscs(board, enemy);

	int positionalDiff = 0;
	for (int r = 0; r < SIZE; ++r) {
		for (int c = 0; c < SIZE; ++c) {
			if (board[r][c] == player) {
				positionalDiff += positionalWeight(r, c);
			} else if (board[r][c] == enemy) {
				positionalDiff -= positionalWeight(r, c);
			}
		}
	}

	FeatureVector f;
	// Normalize to keep training updates stable.
	f.discDiff = static_cast<double>(discDiff) / 64.0;
	f.mobilityDiff = static_cast<double>(mobilityDiff) / 20.0;
	f.cornerDiff = static_cast<double>(cornerDiff) / 4.0;
	f.nearCornerDiff = static_cast<double>(nearCornerDiff) / 12.0;
	f.frontierDiff = static_cast<double>(frontierDiff) / 64.0;
	f.positionalDiff = static_cast<double>(positionalDiff) / 1000.0;
	return f;
}

double evaluateWithWeights(const FeatureVector &f, const AIWeights &w) {
	return (w.discDiff * f.discDiff) + (w.mobilityDiff * f.mobilityDiff) + (w.cornerDiff * f.cornerDiff) +
		   (w.nearCornerDiff * f.nearCornerDiff) + (w.frontierDiff * f.frontierDiff) +
		   (w.positionalDiff * f.positionalDiff);
}

FeatureVector averageFeatureVector(const FeatureVector &sum, int samples) {
	if (samples <= 0) {
		return FeatureVector{};
	}

	FeatureVector out;
	out.discDiff = sum.discDiff / samples;
	out.mobilityDiff = sum.mobilityDiff / samples;
	out.cornerDiff = sum.cornerDiff / samples;
	out.nearCornerDiff = sum.nearCornerDiff / samples;
	out.frontierDiff = sum.frontierDiff / samples;
	out.positionalDiff = sum.positionalDiff / samples;
	return out;
}

void accumulateFeatures(FeatureVector &sum, const FeatureVector &f) {
	sum.discDiff += f.discDiff;
	sum.mobilityDiff += f.mobilityDiff;
	sum.cornerDiff += f.cornerDiff;
	sum.nearCornerDiff += f.nearCornerDiff;
	sum.frontierDiff += f.frontierDiff;
	sum.positionalDiff += f.positionalDiff;
}

void printWeights(const AIWeights &w) {
	std::cout << "[MODEL] Weights: "
			  << "disc=" << std::fixed << std::setprecision(4) << w.discDiff << ", "
			  << "mobility=" << w.mobilityDiff << ", "
			  << "corner=" << w.cornerDiff << ", "
			  << "nearCorner=" << w.nearCornerDiff << ", "
			  << "frontier=" << w.frontierDiff << ", "
			  << "positional=" << w.positionalDiff << "\n";
}

bool saveWeights(const AIWeights &w, const std::string &path) {
	std::ofstream out(path, std::ios::trunc);
	if (!out) {
		return false;
	}

	out << std::setprecision(17)
		<< "discDiff " << w.discDiff << '\n'
		<< "mobilityDiff " << w.mobilityDiff << '\n'
		<< "cornerDiff " << w.cornerDiff << '\n'
		<< "nearCornerDiff " << w.nearCornerDiff << '\n'
		<< "frontierDiff " << w.frontierDiff << '\n'
		<< "positionalDiff " << w.positionalDiff << '\n';

	return true;
}

bool loadWeights(AIWeights &w, const std::string &path) {
	std::ifstream in(path);
	if (!in) {
		return false;
	}

	AIWeights loaded = w;
	std::string key;
	double value = 0.0;
	while (in >> key >> value) {
		if (key == "discDiff") {
			loaded.discDiff = value;
		} else if (key == "mobilityDiff") {
			loaded.mobilityDiff = value;
		} else if (key == "cornerDiff") {
			loaded.cornerDiff = value;
		} else if (key == "nearCornerDiff") {
			loaded.nearCornerDiff = value;
		} else if (key == "frontierDiff") {
			loaded.frontierDiff = value;
		} else if (key == "positionalDiff") {
			loaded.positionalDiff = value;
		}
	}

	w = loaded;
	return true;
}

void trainFromTrace(AIWeights &weights, const GameTrace &trace, int winner, double learningRate) {
	int blackReward = 0;
	if (winner == BLACK) {
		blackReward = 1;
	} else if (winner == WHITE) {
		blackReward = -1;
	}
	const int whiteReward = -blackReward;

	const FeatureVector blackAvg = averageFeatureVector(trace.blackSum, trace.blackSamples);
	const FeatureVector whiteAvg = averageFeatureVector(trace.whiteSum, trace.whiteSamples);

	const double signalDisc = (blackReward * blackAvg.discDiff) + (whiteReward * whiteAvg.discDiff);
	const double signalMobility = (blackReward * blackAvg.mobilityDiff) + (whiteReward * whiteAvg.mobilityDiff);
	const double signalCorner = (blackReward * blackAvg.cornerDiff) + (whiteReward * whiteAvg.cornerDiff);
	const double signalNearCorner = (blackReward * blackAvg.nearCornerDiff) + (whiteReward * whiteAvg.nearCornerDiff);
	const double signalFrontier = (blackReward * blackAvg.frontierDiff) + (whiteReward * whiteAvg.frontierDiff);
	const double signalPositional = (blackReward * blackAvg.positionalDiff) + (whiteReward * whiteAvg.positionalDiff);

	weights.discDiff += learningRate * signalDisc;
	weights.mobilityDiff += learningRate * signalMobility;
	weights.cornerDiff += learningRate * signalCorner;
	weights.nearCornerDiff += learningRate * signalNearCorner;
	weights.frontierDiff += learningRate * signalFrontier;
	weights.positionalDiff += learningRate * signalPositional;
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

double evaluateBoard(const Board &board, int maximizingPlayer, const AIWeights &weights) {
	const FeatureVector f = extractFeatures(board, maximizingPlayer);
	return evaluateWithWeights(f, weights) * 1000.0;
}

int chooseSearchDepth(const Board &board, int depthCap) {
	const int empties = countEmpty(board);
	int depth = 8;
	if (empties > 44) {
		depth = 4;
	} else if (empties > 24) {
		depth = 5;
	} else if (empties > 14) {
		depth = 6;
	} else {
		depth = 8;
	}

	if (depthCap < 2) {
		depthCap = 2;
	}
	if (depth > depthCap) {
		depth = depthCap;
	}
	return depth;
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
	double score = 0.0;
};

double negamax(const Board &board, int currentPlayer, int maximizingPlayer, int depth, double alpha, double beta,
			   int consecutivePasses, std::unordered_map<std::uint64_t, TranspositionEntry> &tt,
			   const AIWeights &weights) {
	if (depth == 0 || consecutivePasses >= 2) {
		return evaluateBoard(board, maximizingPlayer, weights);
	}

	const std::uint64_t key = boardHash(board, currentPlayer) ^ (static_cast<std::uint64_t>(depth) << 48);
	const auto it = tt.find(key);
	if (it != tt.end() && it->second.depth >= depth) {
		return it->second.score;
	}

	std::vector<Move> moves = legalMoves(board, currentPlayer);
	if (moves.empty()) {
		const double passScore = -negamax(board, opponentOf(currentPlayer), maximizingPlayer, depth - 1, -beta,
				-alpha, consecutivePasses + 1, tt, weights);
		tt[key] = TranspositionEntry{depth, passScore};
		return passScore;
	}

	std::sort(moves.begin(), moves.end(), [&](const Move &a, const Move &b) {
		return quickMoveScore(board, a, currentPlayer) > quickMoveScore(board, b, currentPlayer);
	});

	double best = -1e18;
	for (const Move &move : moves) {
		Board trial = board;
		applyMove(trial, move.row, move.col, currentPlayer);

		const double score = -negamax(trial, opponentOf(currentPlayer), maximizingPlayer, depth - 1, -beta,
				-alpha, 0, tt, weights);
		best = std::max(best, score);
		alpha = std::max(alpha, score);
		if (alpha >= beta) {
			break;
		}
	}

	tt[key] = TranspositionEntry{depth, best};
	return best;
}

Move chooseComputerMove(const Board &board, int player, std::mt19937 &rng, double exploreRate,
						const AIWeights &weights, int depthCap) {
	std::vector<Move> moves = legalMoves(board, player);
	std::uniform_real_distribution<double> chance(0.0, 1.0);

	if (moves.empty()) {
		return Move{-1, -1};
	}

	if (chance(rng) < exploreRate) {
		std::uniform_int_distribution<int> pick(0, static_cast<int>(moves.size() - 1));
		return moves[pick(rng)];
	}

	const int depth = chooseSearchDepth(board, depthCap);
	std::sort(moves.begin(), moves.end(), [&](const Move &a, const Move &b) {
		return quickMoveScore(board, a, player) > quickMoveScore(board, b, player);
	});

	Move best = moves.front();
	double bestScore = -1e18;
	std::unordered_map<std::uint64_t, TranspositionEntry> tt;
	if (depth <= 4) {
		tt.reserve(25000);
	} else if (depth <= 6) {
		tt.reserve(60000);
	} else {
		tt.reserve(100000);
	}

	for (const Move &move : moves) {
		Board trial = board;
		applyMove(trial, move.row, move.col, player);

		const double score = -negamax(trial, opponentOf(player), player, depth - 1,
				-1e18, 1e18, 0, tt, weights);

		if (score > bestScore) {
			bestScore = score;
			best = move;
		}
	}

	return best;
}

int rolloutWinner(Board board, int currentPlayer, std::mt19937 &rng) {
	int consecutivePasses = 0;
	while (consecutivePasses < 2) {
		std::vector<Move> moves = legalMoves(board, currentPlayer);
		if (moves.empty()) {
			++consecutivePasses;
			currentPlayer = opponentOf(currentPlayer);
			continue;
		}

		consecutivePasses = 0;
		// Bias random rollout slightly toward stronger tactical moves.
		std::sort(moves.begin(), moves.end(), [&](const Move &a, const Move &b) {
			return quickMoveScore(board, a, currentPlayer) > quickMoveScore(board, b, currentPlayer);
		});

		int topK = static_cast<int>(moves.size());
		if (topK > 3) {
			topK = 3;
		}
		std::uniform_int_distribution<int> pick(0, topK - 1);
		const Move chosen = moves[pick(rng)];
		applyMove(board, chosen.row, chosen.col, currentPlayer);
		currentPlayer = opponentOf(currentPlayer);
	}

	auto [blackCount, whiteCount] = pieceCounts(board);
	if (blackCount > whiteCount) {
		return BLACK;
	}
	if (whiteCount > blackCount) {
		return WHITE;
	}
	return EMPTY;
}

Move chooseComputerMoveMCTS(const Board &board, int rootPlayer, std::mt19937 &rng, const MCTSConfig &cfg) {
	std::vector<Move> rootMoves = legalMoves(board, rootPlayer);
	if (rootMoves.empty()) {
		return Move{-1, -1};
	}
	if (rootMoves.size() == 1) {
		return rootMoves.front();
	}

	struct RootChild {
		Move move;
		int visits = 0;
		double valueSum = 0.0;
	};

	std::vector<RootChild> children;
	children.reserve(rootMoves.size());
	for (const Move &m : rootMoves) {
		children.push_back(RootChild{m, 0, 0.0});
	}

	const int simulations = std::max(cfg.simulations, static_cast<int>(rootMoves.size()));
	for (int sim = 0; sim < simulations; ++sim) {
		double bestUcb = -1e18;
		int bestIndex = 0;

		double totalVisits = 0.0;
		for (const RootChild &child : children) {
			totalVisits += static_cast<double>(child.visits);
		}
		if (totalVisits < 1.0) {
			totalVisits = 1.0;
		}

		for (int i = 0; i < static_cast<int>(children.size()); ++i) {
			const RootChild &child = children[i];
			double ucb = 0.0;
			if (child.visits == 0) {
				ucb = 1e9;
			} else {
				double mean = child.valueSum / static_cast<double>(child.visits);
				double explore = cfg.exploration * std::sqrt(std::log(totalVisits + 1.0) / child.visits);
				ucb = mean + explore;
			}

			if (ucb > bestUcb) {
				bestUcb = ucb;
				bestIndex = i;
			}
		}

		Board trial = board;
		const Move selected = children[bestIndex].move;
		applyMove(trial, selected.row, selected.col, rootPlayer);
		int winner = rolloutWinner(trial, opponentOf(rootPlayer), rng);

		double reward = 0.0;
		if (winner == rootPlayer) {
			reward = 1.0;
		} else if (winner == EMPTY) {
			reward = 0.0;
		} else {
			reward = -1.0;
		}

		children[bestIndex].visits += 1;
		children[bestIndex].valueSum += reward;
	}

	int bestVisits = -1;
	double bestMean = -1e18;
	Move bestMove = children.front().move;
	for (const RootChild &child : children) {
		double mean = (child.visits == 0) ? -1e18 : child.valueSum / child.visits;
		if (child.visits > bestVisits || (child.visits == bestVisits && mean > bestMean)) {
			bestVisits = child.visits;
			bestMean = mean;
			bestMove = child.move;
		}
	}

	return bestMove;
}

GameResult playSingleGame(bool humanVsComputer, int humanColor, std::mt19937 &rng, double exploreRate,
						  bool verbose, const AIWeights &weights, int depthCap,
						  SearchEngine engine, const MCTSConfig &mctsCfg,
						  GameTrace *trace = nullptr) {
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
			if (engine == SearchEngine::MCTS) {
				chosen = chooseComputerMoveMCTS(board, currentPlayer, rng, mctsCfg);
			} else {
				chosen = chooseComputerMove(board, currentPlayer, rng, exploreRate, weights, depthCap);
			}
			if (verbose) {
				char file = static_cast<char>('a' + chosen.col);
				int rank = chosen.row + 1;
				std::cout << (currentPlayer == BLACK ? "Black" : "White") << " AI plays " << file << rank << "\n";
			}
		}

		applyMove(board, chosen.row, chosen.col, currentPlayer);
		if (trace != nullptr) {
			const FeatureVector fv = extractFeatures(board, currentPlayer);
			if (currentPlayer == BLACK) {
				accumulateFeatures(trace->blackSum, fv);
				++trace->blackSamples;
			} else {
				accumulateFeatures(trace->whiteSum, fv);
				++trace->whiteSamples;
			}
		}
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

GameResult playAIVsAI(std::mt19937 &rng, const AIWeights &blackWeights, const AIWeights &whiteWeights,
					 int depthCap, double exploreRate, SearchEngine engine, const MCTSConfig &mctsCfg) {
	Board board;
	initBoard(board);

	int currentPlayer = BLACK;
	int consecutivePasses = 0;
	int plies = 0;

	while (consecutivePasses < 2) {
		std::vector<Move> moves = legalMoves(board, currentPlayer);
		if (moves.empty()) {
			++consecutivePasses;
			currentPlayer = opponentOf(currentPlayer);
			continue;
		}

		consecutivePasses = 0;
		const AIWeights &activeWeights = (currentPlayer == BLACK) ? blackWeights : whiteWeights;
		Move chosen;
		if (engine == SearchEngine::MCTS) {
			chosen = chooseComputerMoveMCTS(board, currentPlayer, rng, mctsCfg);
		} else {
			chosen = chooseComputerMove(board, currentPlayer, rng, exploreRate, activeWeights, depthCap);
		}
		applyMove(board, chosen.row, chosen.col, currentPlayer);
		++plies;
		currentPlayer = opponentOf(currentPlayer);
	}

	auto [blackCount, whiteCount] = pieceCounts(board);
	int winner = EMPTY;
	if (blackCount > whiteCount) {
		winner = BLACK;
	} else if (whiteCount > blackCount) {
		winner = WHITE;
	}

	return GameResult{blackCount, whiteCount, winner, plies};
}

ArenaStats runArenaEvaluation(std::mt19937 &rng, const AIWeights &candidate, const AIWeights &baseline,
					 int games, SearchEngine engine, const MCTSConfig &mctsCfg) {
	ArenaStats out;
	if (games <= 0) {
		return out;
	}

	for (int i = 0; i < games; ++i) {
		const bool candidateAsBlack = (i % 2 == 0);
		GameResult result;
		if (candidateAsBlack) {
			result = playAIVsAI(rng, candidate, baseline, 6, 0.0, engine, mctsCfg);
			if (result.winner == BLACK) {
				++out.candidateWins;
			} else if (result.winner == WHITE) {
				++out.candidateLosses;
			} else {
				++out.draws;
			}
		} else {
			result = playAIVsAI(rng, baseline, candidate, 6, 0.0, engine, mctsCfg);
			if (result.winner == WHITE) {
				++out.candidateWins;
			} else if (result.winner == BLACK) {
				++out.candidateLosses;
			} else {
				++out.draws;
			}
		}
	}

	out.games = games;
	out.candidateWinRate = (games == 0) ? 0.0 : (100.0 * static_cast<double>(out.candidateWins) / games);
	return out;
}

void appendTrainingReportMarkdown(const TrainingStats &stats, const ArenaStats &arena,
						  const AIWeights &before, const AIWeights &after,
						  int games, double learningRate, bool newBestSaved,
						  SearchEngine engine, int mctsSimulations) {
	std::ofstream out(TRAINING_REPORT_FILE, std::ios::app);
	if (!out) {
		return;
	}

	std::time_t now = std::time(nullptr);
	std::string timestamp = std::ctime(&now);
	if (!timestamp.empty() && timestamp.back() == '\n') {
		timestamp.pop_back();
	}

	double avgLength = stats.games == 0 ? 0.0 : static_cast<double>(stats.totalPlies) / stats.games;
	double drawRate = stats.games == 0 ? 0.0 : (100.0 * stats.draws) / stats.games;

	out << "======================================================\n";
	out << "Training Run: " << timestamp << "\n";
	out << "[DATA] Self-Play Games: " << games << "\n";
	out << "[DATA] Engine: " << (engine == SearchEngine::MCTS ? "MCTS" : "AlphaBeta") << "\n";
	if (engine == SearchEngine::MCTS) {
		out << "[DATA] MCTS Simulations Per Move: " << mctsSimulations << "\n";
	}
	out << "[DATA] Learning Rate: " << std::fixed << std::setprecision(4) << learningRate << "\n";
	out << "[DATA] Avg Game Length: " << std::setprecision(2) << avgLength << " moves | Draw Rate: "
		<< drawRate << "%\n";
	out << "[EVAL] Wins (Black/White/Draw): " << stats.blackWins << "/" << stats.whiteWins << "/" << stats.draws << "\n";
	out << "[EVAL] Arena vs Previous: " << arena.candidateWins << " Wins / "
		<< arena.candidateLosses << " Losses / " << arena.draws << " Draws\n";
	out << "[EVAL] Candidate Win Rate: " << std::setprecision(2) << arena.candidateWinRate << "%"
		<< (newBestSaved ? " --> NEW BEST MODEL SAVED!" : "") << "\n";
	out << "[MODEL] Before: disc=" << std::setprecision(4) << before.discDiff
		<< ", mobility=" << before.mobilityDiff << ", corner=" << before.cornerDiff
		<< ", nearCorner=" << before.nearCornerDiff << ", frontier=" << before.frontierDiff
		<< ", positional=" << before.positionalDiff << "\n";
	out << "[MODEL] After : disc=" << after.discDiff
		<< ", mobility=" << after.mobilityDiff << ", corner=" << after.cornerDiff
		<< ", nearCorner=" << after.nearCornerDiff << ", frontier=" << after.frontierDiff
		<< ", positional=" << after.positionalDiff << "\n\n";
}

void runPlayMode(std::mt19937 &rng, const AIWeights &weights) {
	std::cout << "Choose your color: (1) Black moves first, (2) White moves second: ";
	int colorChoice = 1;
	std::cin >> colorChoice;
	int humanColor = (colorChoice == 2) ? WHITE : BLACK;

	std::cout << "\nMode: Human vs Computer\n";
	std::cout << "Input moves like a1, d3, h8.\n";
	printWeights(weights);
	MCTSConfig mctsCfg;
	playSingleGame(true, humanColor, rng, 0.0, true, weights, 8, SearchEngine::AlphaBeta, mctsCfg);
}

void runTrainingMode(std::mt19937 &rng, AIWeights &weights) {
	int games = 1000;
	int arenaGames = 20;
	int engineChoice = 1;
	double learningRate = 0.08;
	MCTSConfig mctsCfg;
	std::cout << "Number of self-play games to simulate: ";
	if (!(std::cin >> games) || games <= 0) {
		std::cout << "Invalid count. Defaulting to 1000 games.\n";
		games = 1000;
	}

	std::cout << "Learning rate (suggest 0.02 to 0.15): ";
	if (!(std::cin >> learningRate) || learningRate <= 0.0) {
		std::cout << "Invalid learning rate. Defaulting to 0.08.\n";
		learningRate = 0.08;
	}

	std::cout << "Training engine: (1) AlphaBeta, (2) MCTS: ";
	if (!(std::cin >> engineChoice) || (engineChoice != 1 && engineChoice != 2)) {
		std::cout << "Invalid engine. Defaulting to AlphaBeta.\n";
		engineChoice = 1;
	}

	SearchEngine engine = (engineChoice == 2) ? SearchEngine::MCTS : SearchEngine::AlphaBeta;
	if (engine == SearchEngine::MCTS) {
		std::cout << "MCTS simulations per move (suggest 80 to 300): ";
		if (!(std::cin >> mctsCfg.simulations) || mctsCfg.simulations <= 0) {
			std::cout << "Invalid simulation count. Defaulting to 120.\n";
			mctsCfg.simulations = 120;
		}
	}

	std::cout << "Arena games vs previous model (suggest 10 to 30): ";
	if (!(std::cin >> arenaGames) || arenaGames <= 0) {
		std::cout << "Invalid arena games. Defaulting to 20.\n";
		arenaGames = 20;
	}

	TrainingStats stats;
	const AIWeights before = weights;
	for (int i = 0; i < games; ++i) {
		GameTrace trace;
		double explore = 0.20;
		if (games > 1) {
			explore = 0.20 - 0.15 * (static_cast<double>(i) / (games - 1));
		}
		if (explore < 0.05) {
			explore = 0.05;
		}

		GameResult result = playSingleGame(false, BLACK, rng, explore, false, weights, 4, engine, mctsCfg, &trace);
		trainFromTrace(weights, trace, result.winner, learningRate);
		updateTrainingStats(stats, result);
	}

	std::cout << "\nMode: Training (self-play baseline)\n";
	std::cout << "Rewards: winner +1, draw 0, loser -1\n";
	if (engine == SearchEngine::MCTS) {
		std::cout << "Search: MCTS training mode (simulations per move = " << mctsCfg.simulations << ")\n";
	} else {
		std::cout << "Search: fast training depth cap = 4 (play mode still uses depth up to 8)\n";
	}
	printTrainingStats(stats);

	std::cout << "\n[MODEL] Before training\n";
	printWeights(before);
	std::cout << "[MODEL] After training\n";
	printWeights(weights);

	ArenaStats arena = runArenaEvaluation(rng, weights, before, arenaGames, engine, mctsCfg);
	std::cout << "[EVAL] Arena vs previous: " << arena.candidateWins << "W/"
			  << arena.candidateLosses << "L/" << arena.draws << "D"
			  << " | Candidate Win Rate: " << std::fixed << std::setprecision(2)
			  << arena.candidateWinRate << "%\n";

	bool newBestSaved = false;
	if (arena.candidateWinRate >= 55.0 && saveWeights(weights, BEST_MODEL_FILE)) {
		newBestSaved = true;
		std::cout << "[MODEL] New best saved to " << BEST_MODEL_FILE << "\n";
	}

	if (saveWeights(weights, MODEL_FILE)) {
		std::cout << "[MODEL] Saved to " << MODEL_FILE << "\n";
	} else {
		std::cout << "[MODEL] Failed to save to " << MODEL_FILE << "\n";
	}

	appendTrainingReportMarkdown(stats, arena, before, weights, games, learningRate, newBestSaved,
							engine, mctsCfg.simulations);
	std::cout << "[REPORT] Appended to " << TRAINING_REPORT_FILE << "\n";

	std::cout << "\nNote: This is lightweight reinforcement-style self-play with persistent weights.\n";
}

} // namespace

int main() {
	std::random_device rd;
	std::mt19937 rng(rd());
	AIWeights weights;

	if (loadWeights(weights, MODEL_FILE)) {
		std::cout << "Loaded model weights from " << MODEL_FILE << "\n";
	} else {
		std::cout << "No saved model found. Using default weights.\n";
	}

	std::cout << "Othello AI - choose mode\n";
	std::cout << "1. Use model for moves (play vs computer)\n";
	std::cout << "2. Training mode (self-play simulation)\n";
	std::cout << "Enter 1 or 2: ";

	int mode = 0;
	std::cin >> mode;

	if (mode == 1) {
		runPlayMode(rng, weights);
	} else if (mode == 2) {
		runTrainingMode(rng, weights);
	} else {
		std::cout << "Invalid mode selected.\n";
	}

	return 0;
}
