from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

SIZE = 8
EMPTY = 0
BLACK = 1
WHITE = 2

DIRECTIONS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]

# --- Bit-parallel move generation ---------------------------------------------
# Bit i (i = row*8 + col) holds the square at (row, col); bit 0 is (0, 0).
# Move generation and flips are computed with shift+mask "dumb7fill" style
# operations: all eight rays for the whole board at once, instead of scanning
# 64 squares x 8 directions in Python. Behaviour is identical to the previous
# square-scanning implementation (verified by randomized self-play equivalence).
FULL = (1 << 64) - 1
_NOT_A = 0xFEFEFEFEFEFEFEFE  # every square except file A (col 0)
_NOT_H = 0x7F7F7F7F7F7F7F7F  # every square except file H (col 7)


def _e(x: int) -> int:   return (x << 1) & _NOT_A          # col + 1
def _w(x: int) -> int:   return (x >> 1) & _NOT_H          # col - 1
def _n(x: int) -> int:   return (x >> 8) & FULL            # row - 1
def _s(x: int) -> int:   return (x << 8) & FULL            # row + 1
def _ne(x: int) -> int:  return (x >> 7) & _NOT_A          # row - 1, col + 1
def _nw(x: int) -> int:  return (x >> 9) & _NOT_H          # row - 1, col - 1
def _se(x: int) -> int:  return (x << 9) & _NOT_A          # row + 1, col + 1
def _sw(x: int) -> int:  return (x << 7) & _NOT_H          # row + 1, col - 1


_SHIFTS = (_e, _w, _n, _s, _ne, _nw, _se, _sw)


def _legal_mask(own: int, opp: int) -> int:
    """Bitmask of every legal move for `own` against `opp`."""
    empty = ~(own | opp) & FULL
    moves = 0
    for shift in _SHIFTS:
        # Accumulate runs of opponent stones adjacent to our stones along the ray
        # (a flanked run is at most 6 long on an 8-wide board).
        t = shift(own) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        t |= shift(t) & opp
        # One more step landing on an empty square is a legal placement.
        moves |= shift(t) & empty
    return moves


def _flip_mask(own: int, opp: int, move_bit: int) -> int:
    """Bitmask of opponent stones flipped if `own` plays `move_bit`."""
    flips = 0
    for shift in _SHIFTS:
        captured = 0
        cur = shift(move_bit)
        while cur & opp:
            captured |= cur
            cur = shift(cur)
        if captured and (cur & own):  # run is flanked by one of our stones
            flips |= captured
    return flips


def _bits_to_indices(mask: int) -> List[int]:
    """Set-bit positions of `mask`, ascending (matches old range(64) order)."""
    out: List[int] = []
    while mask:
        lsb = mask & (-mask)
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


def opponent(player: int) -> int:
    return WHITE if player == BLACK else BLACK


def rc_to_index(row: int, col: int) -> int:
    return row * SIZE + col


def index_to_rc(index: int) -> Tuple[int, int]:
    return index // SIZE, index % SIZE


def in_bounds(row: int, col: int) -> bool:
    return 0 <= row < SIZE and 0 <= col < SIZE


def piece_at(black_bits: int, white_bits: int, index: int) -> int:
    mask = 1 << index
    if black_bits & mask:
        return BLACK
    if white_bits & mask:
        return WHITE
    return EMPTY


def set_piece(black_bits: int, white_bits: int, index: int, player: int) -> Tuple[int, int]:
    mask = 1 << index
    black_bits &= ~mask
    white_bits &= ~mask
    if player == BLACK:
        black_bits |= mask
    elif player == WHITE:
        white_bits |= mask
    return black_bits, white_bits


def initial_position() -> Tuple[int, int]:
    black_bits = 0
    white_bits = 0
    black_bits |= 1 << rc_to_index(3, 4)
    black_bits |= 1 << rc_to_index(4, 3)
    white_bits |= 1 << rc_to_index(3, 3)
    white_bits |= 1 << rc_to_index(4, 4)
    return black_bits, white_bits


def from_compact(compact: str) -> Tuple[int, int]:
    if len(compact) != SIZE * SIZE:
        raise ValueError("Board compact string must be length 64")

    black_bits = 0
    white_bits = 0
    for idx, ch in enumerate(compact):
        if ch == "B":
            black_bits |= 1 << idx
        elif ch == "W":
            white_bits |= 1 << idx
    return black_bits, white_bits


def to_compact(black_bits: int, white_bits: int) -> str:
    chars = []
    for idx in range(SIZE * SIZE):
        cell = piece_at(black_bits, white_bits, idx)
        if cell == BLACK:
            chars.append("B")
        elif cell == WHITE:
            chars.append("W")
        else:
            chars.append(".")
    return "".join(chars)


def collect_flips(black_bits: int, white_bits: int, move_index: int, player: int) -> List[int]:
    move_bit = 1 << move_index
    if (black_bits | white_bits) & move_bit:
        return []
    own, opp = (black_bits, white_bits) if player == BLACK else (white_bits, black_bits)
    return _bits_to_indices(_flip_mask(own, opp, move_bit))


def legal_moves(black_bits: int, white_bits: int, player: int) -> List[int]:
    own, opp = (black_bits, white_bits) if player == BLACK else (white_bits, black_bits)
    return _bits_to_indices(_legal_mask(own, opp))


def apply_move(black_bits: int, white_bits: int, move_index: int, player: int) -> Tuple[int, int] | None:
    move_bit = 1 << move_index
    if (black_bits | white_bits) & move_bit:
        return None
    own, opp = (black_bits, white_bits) if player == BLACK else (white_bits, black_bits)
    flips = _flip_mask(own, opp, move_bit)
    if not flips:
        return None
    own |= move_bit | flips
    opp &= ~flips
    return (own, opp) if player == BLACK else (opp, own)


def terminal(black_bits: int, white_bits: int) -> bool:
    if _legal_mask(black_bits, white_bits):
        return False
    if _legal_mask(white_bits, black_bits):
        return False
    return True


def winner(black_bits: int, white_bits: int) -> int:
    black_count = int(black_bits.bit_count())
    white_count = int(white_bits.bit_count())
    if black_count > white_count:
        return BLACK
    if white_count > black_count:
        return WHITE
    return EMPTY


def corner_count(black_bits: int, white_bits: int, player: int) -> int:
    corners = [rc_to_index(0, 0), rc_to_index(0, 7), rc_to_index(7, 0), rc_to_index(7, 7)]
    return sum(1 for idx in corners if piece_at(black_bits, white_bits, idx) == player)


def approximate_stable_ratio(black_bits: int, white_bits: int) -> float:
    # Fast edge stability approximation: corner-anchored edge chains.
    stable = 0
    total = int((black_bits | white_bits).bit_count())
    if total == 0:
        return 0.0

    def edge_chain(indices: Sequence[int], color: int) -> int:
        count = 0
        for idx in indices:
            if piece_at(black_bits, white_bits, idx) == color:
                count += 1
            else:
                break
        return count

    top = [rc_to_index(0, c) for c in range(8)]
    bottom = [rc_to_index(7, c) for c in range(8)]
    left = [rc_to_index(r, 0) for r in range(8)]
    right = [rc_to_index(r, 7) for r in range(8)]

    for edge in (top, bottom, left, right):
        first = piece_at(black_bits, white_bits, edge[0])
        last = piece_at(black_bits, white_bits, edge[-1])
        if first in (BLACK, WHITE):
            stable += edge_chain(edge, first)
        if last in (BLACK, WHITE):
            stable += edge_chain(list(reversed(edge)), last)

    stable = min(stable, total)
    return stable / total


def encode_state_planes(black_bits: int, white_bits: int, to_play: int) -> List[List[List[float]]]:
    own_bits, opp_bits = (black_bits, white_bits) if to_play == BLACK else (white_bits, black_bits)
    turn_val = 1.0 if to_play == BLACK else 0.0

    own = [[float((own_bits >> (r * SIZE + c)) & 1) for c in range(SIZE)] for r in range(SIZE)]
    opp = [[float((opp_bits >> (r * SIZE + c)) & 1) for c in range(SIZE)] for r in range(SIZE)]
    turn = [[turn_val for _ in range(SIZE)] for _ in range(SIZE)]
    return [own, opp, turn]


def transform_rc(row: int, col: int, symmetry_id: int) -> Tuple[int, int]:
    if symmetry_id == 0:
        return row, col
    if symmetry_id == 1:  # rot90
        return col, SIZE - 1 - row
    if symmetry_id == 2:  # rot180
        return SIZE - 1 - row, SIZE - 1 - col
    if symmetry_id == 3:  # rot270
        return SIZE - 1 - col, row
    if symmetry_id == 4:  # flip horizontal
        return row, SIZE - 1 - col
    if symmetry_id == 5:  # flip vertical
        return SIZE - 1 - row, col
    if symmetry_id == 6:  # main diagonal
        return col, row
    if symmetry_id == 7:  # anti-diagonal
        return SIZE - 1 - col, SIZE - 1 - row
    raise ValueError("Invalid symmetry id")


def apply_symmetry_to_planes(planes: List[List[List[float]]], symmetry_id: int) -> List[List[List[float]]]:
    out = [[[0.0 for _ in range(SIZE)] for _ in range(SIZE)] for _ in range(len(planes))]
    for p in range(len(planes)):
        for row in range(SIZE):
            for col in range(SIZE):
                nr, nc = transform_rc(row, col, symmetry_id)
                out[p][nr][nc] = planes[p][row][col]
    return out


def apply_symmetry_to_policy(policy: List[float], symmetry_id: int) -> List[float]:
    out = [0.0 for _ in range(SIZE * SIZE)]
    for idx, prob in enumerate(policy):
        row, col = index_to_rc(idx)
        nr, nc = transform_rc(row, col, symmetry_id)
        out[rc_to_index(nr, nc)] = prob
    return out


def symmetry_augment_sample(
    planes: List[List[List[float]]],
    policy: List[float],
    value: float,
) -> List[Tuple[List[List[List[float]]], List[float], float]]:
    augmented = []
    for symmetry_id in range(8):
        augmented.append(
            (
                apply_symmetry_to_planes(planes, symmetry_id),
                apply_symmetry_to_policy(policy, symmetry_id),
                value,
            )
        )
    return augmented
