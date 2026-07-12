"""Small-board Othello research: exact solving + pattern extraction across sizes.

Two ways to get a per-square "importance" map:
  * exact_heatmap(n)   -- full game-tree enumeration, perfect-play values.
                          Only feasible for tiny boards (4x4).
  * sampled_heatmap(n) -- play many random games, correlate square ownership with
                          the eventual winner. Works for any size (4x4..8x8).

Also solve_start(n) returns the perfect-play result of the opening position
(alpha-beta). Use it to validate against known results (4x4: White +8;
6x6: White wins 20-16).

Run:  python python_ai/board_research.py
"""
from __future__ import annotations

import random
import sys
from functools import lru_cache

EMPTY, BLACK, WHITE = 0, 1, 2
DIRS = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def opp(p):
    return WHITE if p == BLACK else BLACK


def initial(n):
    b = [EMPTY] * (n * n)
    c = n // 2
    b[(c-1)*n + (c-1)] = WHITE
    b[(c-1)*n + c]     = BLACK
    b[c*n + (c-1)]     = BLACK
    b[c*n + c]         = WHITE
    return tuple(b)


def _flips(board, n, idx, player):
    o = opp(player)
    r, c = idx // n, idx % n
    out = []
    for dr, dc in DIRS:
        line = []
        rr, cc = r + dr, c + dc
        while 0 <= rr < n and 0 <= cc < n and board[rr*n+cc] == o:
            line.append(rr*n+cc); rr += dr; cc += dc
        if line and 0 <= rr < n and 0 <= cc < n and board[rr*n+cc] == player:
            out += line
    return out


def legal(board, n, player):
    return [i for i in range(n*n) if board[i] == EMPTY and _flips(board, n, i, player)]


def play(board, n, idx, player):
    b = list(board); b[idx] = player
    for f in _flips(board, n, idx, player):
        b[f] = player
    return tuple(b)


def disc_diff(board):
    return board.count(BLACK) - board.count(WHITE)


# --- exact perfect-play solving ---------------------------------------------

def build_solver(n):
    sys.setrecursionlimit(1000000)

    @lru_cache(maxsize=None)
    def value(board, player, passed):
        lm = legal(board, n, player)
        if not lm:
            if passed:
                return disc_diff(board)
            return value(board, opp(player), True)
        outs = (value(play(board, n, i, player), opp(player), False) for i in lm)
        return max(outs) if player == BLACK else min(outs)

    return value


def solve_start(n):
    v = build_solver(n)(initial(n), BLACK, False)
    who = "BLACK (1st)" if v > 0 else "WHITE (2nd)" if v < 0 else "DRAW"
    return v, who


# --- fast exact solve: alpha-beta + transposition table + symmetry + ordering ---

def _symmetry_perms(n):
    funcs = [
        lambda r, c: (r, c),
        lambda r, c: (c, n-1-r),        # rot90
        lambda r, c: (n-1-r, n-1-c),    # rot180
        lambda r, c: (n-1-c, r),        # rot270
        lambda r, c: (r, n-1-c),        # flip horizontal
        lambda r, c: (n-1-r, c),        # flip vertical
        lambda r, c: (c, r),            # transpose
        lambda r, c: (n-1-c, n-1-r),    # anti-transpose
    ]
    perms = []
    for f in funcs:
        perm = [0]*(n*n)
        for r in range(n):
            for c in range(n):
                nr, nc = f(r, c)
                perm[nr*n+nc] = r*n+c     # transformed[dest] = board[src]
        perms.append(perm)
    return perms


def _move_weights(n):
    w = [0]*(n*n)
    for r in range(n):
        for c in range(n):
            corner = r in (0, n-1) and c in (0, n-1)
            xsq = r in (1, n-2) and c in (1, n-2)
            edge = r in (0, n-1) or c in (0, n-1)
            w[r*n+c] = 100 if corner else (-50 if xsq else (20 if edge else 0))
    return w


def solve_exact_ab(n, verbose=True):
    """Exact perfect-play black-minus-white margin for the opening, via
    alpha-beta with a transposition table, D4 symmetry, and move ordering."""
    sys.setrecursionlimit(1000000)
    perms = _symmetry_perms(n)
    weights = _move_weights(n)
    tt = {}
    nodes = [0]
    EXACT, LOWER, UPPER = 0, 1, 2
    INF = 10**9

    def canonical(board):
        best = None
        for p in perms:
            t = tuple(board[i] for i in p)
            if best is None or t < best:
                best = t
        return best

    def negamax(board, player, alpha, beta, passed):
        nodes[0] += 1
        if verbose and nodes[0] % 2000000 == 0:
            print(f"  ...{nodes[0]//1000000}M nodes explored, tt={len(tt):,}", flush=True)
        key = (canonical(board), player, passed)
        e = tt.get(key)
        if e is not None:
            val, flag = e
            if flag == EXACT:
                return val
            if flag == LOWER and val > alpha:
                alpha = val
            elif flag == UPPER and val < beta:
                beta = val
            if alpha >= beta:
                return val
        lm = legal(board, n, player)
        if not lm:
            if passed:
                d = disc_diff(board)
                return d if player == BLACK else -d
            return -negamax(board, opp(player), -beta, -alpha, True)
        alpha0 = alpha
        lm.sort(key=lambda i: weights[i], reverse=True)
        best = -INF
        for mv in lm:
            v = -negamax(play(board, n, mv, player), opp(player), -beta, -alpha, False)
            if v > best:
                best = v
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        tt[key] = (best, flag)
        return best

    v = negamax(initial(n), BLACK, -INF, INF, False)
    return v, nodes[0]


# --- exact heat map (small boards only) -------------------------------------

def exact_heatmap(n):
    value = build_solver(n)
    seen = set(); stack = [(initial(n), BLACK, False)]; positions = []
    while stack:
        board, player, passed = stack.pop()
        if (board, player, passed) in seen:
            continue
        seen.add((board, player, passed)); positions.append((board, player))
        lm = legal(board, n, player)
        if not lm:
            if not passed:
                stack.append((board, opp(player), True))
        else:
            for i in lm:
                stack.append((play(board, n, i, player), opp(player), False))
    sb = [0.0]*(n*n); cb = [0]*(n*n); sw = [0.0]*(n*n); cw = [0]*(n*n)
    for board, player in positions:
        val = value(board, player, False)
        for s in range(n*n):
            if board[s] == BLACK: sb[s] += val; cb[s] += 1
            elif board[s] == WHITE: sw[s] += val; cw[s] += 1
    imp = [(sb[s]/cb[s] if cb[s] else 0) - (sw[s]/cw[s] if cw[s] else 0) for s in range(n*n)]
    return imp, len(positions)


# --- sampled heat map (any board) -------------------------------------------

def sampled_heatmap(n, games, seed=0):
    rng = random.Random(seed)
    sb = [0.0]*(n*n); cb = [0]*(n*n); sw = [0.0]*(n*n); cw = [0]*(n*n)
    black_wins = white_wins = draws = 0
    for _ in range(games):
        board = initial(n); player = BLACK; passed = False; boards = []
        while True:
            lm = legal(board, n, player)
            if not lm:
                if passed: break
                passed = True; player = opp(player); continue
            passed = False
            boards.append(board)
            board = play(board, n, rng.choice(lm), player); player = opp(player)
        boards.append(board)
        d = disc_diff(board)
        outcome = 1.0 if d > 0 else -1.0 if d < 0 else 0.0   # black perspective
        if d > 0: black_wins += 1
        elif d < 0: white_wins += 1
        else: draws += 1
        for b in boards:
            for s in range(n*n):
                if b[s] == BLACK: sb[s] += outcome; cb[s] += 1
                elif b[s] == WHITE: sw[s] += outcome; cw[s] += 1
    imp = [(sb[s]/cb[s] if cb[s] else 0) - (sw[s]/cw[s] if cw[s] else 0) for s in range(n*n)]
    return imp, (black_wins, white_wins, draws)


def stability_heatmap(n, games, seed=0):
    """Per-square value split by whether the disc is STABLE (never flipped again
    this game = 'enemy cannot retake it') vs UNSTABLE. Returns (stable, unstable)
    importance maps, each = E[outcome | black owns] - E[outcome | white owns]."""
    rng = random.Random(seed)
    ss_b = [0.0]*(n*n); sc_b = [0]*(n*n); ss_w = [0.0]*(n*n); sc_w = [0]*(n*n)  # stable
    us_b = [0.0]*(n*n); uc_b = [0]*(n*n); us_w = [0.0]*(n*n); uc_w = [0]*(n*n)  # unstable
    for _ in range(games):
        board = initial(n); player = BLACK; passed = False
        states = [board]
        while True:
            lm = legal(board, n, player)
            if not lm:
                if passed:
                    break
                passed = True; player = opp(player); continue
            passed = False
            board = play(board, n, rng.choice(lm), player); player = opp(player)
            states.append(board)
        d = disc_diff(states[-1])
        outcome = 1.0 if d > 0 else -1.0 if d < 0 else 0.0
        # last time each square changed color -> stable from then on
        last_change = [0]*(n*n)
        for t in range(1, len(states)):
            prev, cur = states[t-1], states[t]
            for s in range(n*n):
                if cur[s] != prev[s]:
                    last_change[s] = t
        for t, b in enumerate(states):
            for s in range(n*n):
                v = b[s]
                if v == EMPTY:
                    continue
                stable = t >= last_change[s]
                if v == BLACK:
                    if stable: ss_b[s] += outcome; sc_b[s] += 1
                    else:      us_b[s] += outcome; uc_b[s] += 1
                else:
                    if stable: ss_w[s] += outcome; sc_w[s] += 1
                    else:      us_w[s] += outcome; uc_w[s] += 1
    stab = [(ss_b[s]/sc_b[s] if sc_b[s] else 0) - (ss_w[s]/sc_w[s] if sc_w[s] else 0) for s in range(n*n)]
    unst = [(us_b[s]/uc_b[s] if uc_b[s] else 0) - (us_w[s]/uc_w[s] if uc_w[s] else 0) for s in range(n*n)]
    return stab, unst


def show_grid(imp, n, title):
    print(f"\n{title}")
    for r in range(n):
        print("  " + " ".join(f"{imp[r*n+c]:+6.2f}" for c in range(n)))


if __name__ == "__main__":
    print("=== EXACT (4x4) ===")
    imp4, npos = exact_heatmap(4)
    print(f"reachable states: {npos:,}")
    show_grid(imp4, 4, "4x4 exact per-square importance:")

    for n, games in [(4, 20000), (6, 8000), (8, 2500)]:
        imp, (bw, ww, dr) = sampled_heatmap(n, games)
        print(f"\n=== SAMPLED ({n}x{n}, {games} random games) ===")
        print(f"random-play result: Black {bw} / White {ww} / Draw {dr}")
        show_grid(imp, n, f"{n}x{n} sampled per-square importance:")
