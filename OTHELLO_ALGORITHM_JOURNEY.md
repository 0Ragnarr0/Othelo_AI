# Solving Othello: An Idea, and the Algorithms Behind It

*A write-up of an original idea for playing/solving Othello, how the reasoning
evolved, and the AI techniques — search trees, MCTS, neural networks — that turn
that idea into a working system.*

---

## 1. The Original Idea

The starting idea was simple and, it turns out, fundamentally correct:

- Model the game as a **tree**. Each layer is one move played (Black or White,
  alternating). A full Othello game is at most ~60 moves, so the tree is at most
  ~60 layers deep (fewer if the game ends early).
- The first layer is Black's opening move. A `playable_moves()` function gives
  the branches — 4 at the start, so 4 nodes.
- Explore a branch all the way to the end. When a game finishes, look at who won
  and **back-propagate** the result up the path:
  - Black wins → **+1** to every Black node on the path, **−1** to every White node.
  - White wins → the reverse.
  - Draw → **+0** to all.
- Each square/move accumulates a running score across all the games that passed
  through it. After exploring, **play the move with the highest score.**

Two insights in the original idea were especially sharp:

1. **"Unexplored *move*, not unexplored *square*."** The same square (say `c2`)
   can be explored in one branch but not another, because its value depends on
   the *path* (the game context), not just the square. This path-dependence is
   exactly why a tree is the right structure.
2. A **depth-first traversal**: don't restart from the root for every ending —
   descend to a leaf, then backtrack one layer, explore the neighbouring nodes,
   and when a layer is exhausted, back up another layer. Reuse the path.

**What this idea actually is:** the tree + back-propagation of win/loss is the
core of **Monte Carlo Tree Search (MCTS)** and of classical **game-tree search**
(minimax). The idea was correct in spirit — it was reinvented from first
principles.

---

## 2. How the Reasoning Evolved

The idea ran into one wall and, in solving it, walked straight down the
historical path of computer Othello.

### 2.1 The exponential wall
"Explore all branches to the end" is impossible for full Othello:
- ~**10²⁸** legal positions; a game tree of ~**10⁵⁴–10⁵⁸** possible games.
- Even an exascale supercomputer (10¹⁸ evaluations/sec) would need ~10³⁶ seconds
  ≈ **10¹⁸ times the age of the universe.**
- Depth-first traversal helps the *cost per leaf* (a factor of ~60), but the wall
  is the *number of leaves* — and no traversal order changes a count.
- 8×8 Othello wasn't solved until **2023**, and only with specialized methods.

### 2.2 More hardware doesn't rescue it
- **Parallelism** (many computers, tree-splitting at a frontier layer) gives a
  *linear* speedup. But the problem is *exponential*: each extra ply of depth
  multiplies the work by the branching factor (~10×). Linear resources can't keep
  pace. Finishing in a year would need ~10²⁸ computers (≈ atoms in a human body).
- **A different computing substrate** (multi-valued logic, and ultimately
  *quantum computing*) only helps so much: for search, Grover's algorithm gives a
  *quadratic* speedup — √(10⁵⁴) = 10²⁷ — still astronomically infeasible.
  **Exponential problems resist even quantum.**

### 2.3 The escape: don't search everything — recognize patterns
The key turn in the reasoning: *stop trying to visit every position; learn to
**judge** a position from patterns instead.* Othello is full of them:
- **Corners** are powerful.
- **Mobility** (having more moves than the opponent) matters.
- Certain squares are traps.

### 2.4 The evaluation function
The next idea: **list all the factors** (remaining empty squares, which squares
are captured and by whom, neighbouring squares…), **find each factor's
importance (a weight)**, and **combine them into a single number** that ranks
moves. A "universal function" of the position.

This is exactly a **game evaluation function** — and it's the method that first
beat humans: **Logistello** (Michael Buro, 1990s) defined pattern features,
learned their weights from data, combined them into one score, and **defeated the
human World Champion 6–0 in 1997.**

### 2.5 Stability — the deepest insight
Then the sharpest observation of all: **it's really all about *stable* pieces —
pieces the enemy can never retake.**
- Corners are strongest because they are **permanently, unconditionally stable**
  (a corner can never be flipped).
- Edges are strong because they're stable on the edge side.
- Even a **middle piece can be very strong if it becomes stable** (locked in).
- A corner is only worth the stable region it anchors — a *contained* corner can
  be nearly worthless.
- Therefore "grab the stable square" isn't automatically the best move; the best
  move is whatever leads to the best **final disc count** — which integrates
  stability, mobility, corner context, sacrifice, and parity.

This insight is what proves you need a **flexible, learned** evaluation and not a
fixed weight table: the value of a square is *conditional* ("center is strong
*if* stable"), and only a function that captures **interactions between factors**
can express that. That function is a **neural network.**

**The whole arc:** brute-force search (impossible) → patterns/features
(Logistello, beat humans) → a flexible learned function capturing feature
interactions (**neural network → AlphaZero**). The reasoning independently traced
the real history of the field.

---

## 3. The Techniques and Algorithms

### 3.1 Game-tree search (minimax)
Both players play optimally; each position has a **true value** = the perfect-play
disc margin. Exact, but exponential to compute fully.

### 3.2 Alpha-beta pruning + transposition tables + symmetry
- **Alpha-beta** prunes branches that cannot affect the result.
- A **transposition table** never re-solves a position reached two different ways
  (many move orders lead to the same board).
- **Symmetry** collapses the 8 rotations/reflections (D4) of a board into one.
- **Move ordering** (try corners first) makes alpha-beta cut earlier.

Stacked together, these solved **4×4 Othello in 599 nodes** (vs 70,249 by brute
enumeration) — a ~120× reduction. This is *the* lesson: **attack the exponent
algorithmically; don't try to out-muscle it with hardware.**

### 3.3 Monte Carlo Tree Search (MCTS)
The feasible version of the original idea. Instead of visiting every leaf:
1. **Selection** — descend the tree, preferring promising moves (PUCT: balances
   a move's value `Q` with an exploration bonus `U`).
2. **Expansion** — add a new node at a leaf.
3. **Simulation/Evaluation** — estimate the leaf's value.
4. **Back-propagation** — push the value up the path (the original +1/−1/0 idea).
Repeat for a fixed number of *simulations*, then play the most-visited move.
MCTS gets a strong answer from visiting *thousands* of nodes instead of 10⁵⁴.

### 3.4 Neural networks — the learned evaluation
A deep network that looks at a board and outputs two things:
- **Value head** — "how good is this *position*?" (the evaluation function; ≈ the
  stability/positional judgment).
- **Policy head** — "which *moves* are strong here?" (move quality; where
  patterns like X-square danger live).

The network **generalizes** — it evaluates positions it has never seen, from
patterns it learned. A network is a *universal function approximator*, so it can
approximate the true value function far better than any fixed weighted sum, and
it captures **factor interactions** (e.g. "center is valuable *only when
stable*") that a flat table cannot.

### 3.5 AlphaZero = MCTS + neural network + self-play
- The network guides MCTS (its policy focuses the search, its value replaces
  random rollouts).
- The system **plays itself** millions of times; the MCTS results become training
  targets for the network; the improved network makes better self-play. It
  learns **with no human knowledge** — corners, mobility, and stability *emerge*.

This is the architecture of the training pipeline in this project.

### 3.6 The training pipeline built here
- **Batched parallel self-play** — many games at once, all NN evaluations batched
  into single GPU passes.
- **Replay buffer** — recent self-play samples reused for training.
- **Arena evaluation** — a new model must beat the current best (with random
  opening plies + draw-aware scoring) to be promoted; this is the safeguard
  against "training in the wrong direction."
- **Value-target blending** — mix the final game outcome with the MCTS search
  value (KataGo-style) to cut variance.
- **FPU reduction** — sharpen the search per simulation.
- **Tree reuse** — carry the chosen subtree into the next move.
- **Gumbel AlphaZero** — Sequential Halving over Gumbel-perturbed root actions,
  with an improved-policy training target; strong at *few* simulations.
- **8-fold symmetry augmentation** — every training sample is expanded to its 8
  board symmetries.

### 3.7 Classical strong engines (for comparison)
**Edax** and **Egaroucid** combine a tuned/NN evaluation with deep alpha-beta
search and a **perfect endgame solver**. The strongest practical Othello engine
is a *hybrid*: learned evaluation + alpha-beta + endgame solver.

---

## 4. What the Research Confirmed

Small boards are fully solvable, so the ideas were tested against exact truth:

- **4×4 solved exactly:** White (2nd player) wins by 8 (12–4) — matches known
  theory.
- **Corner dominance is size-invariant:** across 4×4, 6×6, 8×8, the corner is the
  most valuable square by a large margin.
- **Stability, proven with data:** conditioning each square's value on whether the
  disc is stable:
  - **Stable** discs are strongly positive *everywhere* — including the center.
  - **Unstable** discs are *liabilities everywhere* (every value negative) — the
    famous paradox that a mid-game disc lead often means you're losing.
  - **Corners score ~0 in the "unstable" map** — because a corner can *never* be
    unstable. That is the mathematical reason corners are supreme.
- **Value vs. policy:** an ownership heat map (a *value* signal) can't detect
  X-square danger, because that danger is about *playing the move* (a *policy*
  signal). This is exactly why the network needs *both* heads.
- **Implementation matters as much as algorithm:** a full 6×6 solve overflowed a
  laptop's memory. A pure-Python attempt hit the RAM wall; a C++ version with a
  too-small hash table thrashed to **1.25 billion nodes**. The fix is a bigger
  transposition table (more RAM) — proving the wall was *memory/implementation*,
  not the algorithm. (Known 6×6 result: White wins **20–16**.)

---

## 5. Key Takeaways

1. **Brute force is hopeless for exponential problems** — and no amount of
   hardware, parallelism, or even quantum computing changes that. You must shrink
   the *work*, not grow the *machine*.
2. **The winning move is to not search everything** — prune (alpha-beta), sample
   (MCTS), and *recognize* (a learned evaluation).
3. **The value of a position is stability, not position** — corners are just the
   squares that are *always* stable. The true objective is the final disc count.
4. **A fixed rule can't capture conditional value; a neural network can** — which
   is why learned evaluation (Logistello → AlphaZero) is the path to strength.
5. **Implementation efficiency is a first-class concern** — bitboards, compact
   representations, and memory determine whether a correct algorithm actually
   finishes.
6. **On 8×8, perfect play is a draw** — so the realistic goal against top engines
   (Edax, Egaroucid) is to *match* them, and the practical frontier is efficiency
   and larger, unsolved boards (e.g. 10×10).

---

*The idea was right from the start — a tree, explored and scored by outcome. The
journey was learning why it can't be done by force, and how pruning, sampling,
and learned pattern-recognition (MCTS + neural networks = AlphaZero) make it
possible instead.*
