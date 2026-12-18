"""Exact endgame results on disk, quick enough to look up inside a search.

``core.endgames`` solves small endgames exactly, but keeps them in Python
dicts: far too big for every self-play worker to hold. This module packs the
results of every position with up to four pieces into one flat file, about
53 MB. It is memory-mapped, so all processes share a single copy.

The file
--------
One byte per position, each material class in a block of its own. A position's
place in its block is found by writing its squares one after the other, five
bits each (black men, black kings, white men, white kings; lowest square
first), then one bit for the side to move. Impossible combinations leave
holes, which costs some space but makes the lookup a few shifts. The byte is
for the side to move::

    0          draw
    +n         won in n turns
    -(n + 1)   lost in n turns (so "lost right now" is -1, not 0)
    UNDECIDED  a hole, or a result too slow to store

The draw rule
-------------
The results ignore the draw rule (80 plies without a capture or man move), so
a slow win may be a draw in a real game. ``Tablebase.probe`` answers only
when the result holds whatever the counter says: a draw always does, and a
win in n turns does if n more plies can't reach the limit. Otherwise it
returns None and the game is played as usual.

    python -m core.tablebase        # build the file, a few minutes, once
"""

from __future__ import annotations

import mmap
import os
from pathlib import Path

import numpy as np

from core.endgames import DRAW, LOSS, WIN, Material, Solver, classes
from core.game import Position

PATH = Path(__file__).resolve().parent.parent / 'data' / 'endgames.bin'
MAX_PIECES = 4
UNDECIDED = 127
MAX_STORED = 120  # turns; slower results are never usable under the draw rule
_MASK = (1 << 32) - 1


def _layout(max_pieces: int) -> tuple[dict[Material, int], int]:
    """Where each class's block starts, and the size of the whole file.

    Byte 0 of the file holds ``max_pieces``, so blocks start at 1.
    """
    starts: dict[Material, int] = {}
    size = 1
    for material in classes(max_pieces):
        starts[material] = size
        size += 1 << (5 * sum(material) + 1)
    return starts, size


def _place(black: int, white: int, kings: int, turn: int) -> int:
    """A position's place inside its class's block (see the docstring)."""
    place = 0
    for bits in (black & ~kings, black & kings, white & ~kings, white & kings):
        while bits:
            low = bits & -bits  # the lowest piece
            place = place << 5 | (low.bit_length() - 1)
            bits ^= low
    return place << 1 | turn


def build(
    path: Path = PATH, max_pieces: int = MAX_PIECES, log: bool = False
) -> None:
    """Solve every class with up to ``max_pieces`` and write the file."""
    starts, size = _layout(max_pieces)
    data = np.full(size, UNDECIDED, np.int8)
    data[0] = max_pieces
    solver = Solver(log=log)
    for material, start in starts.items():
        table = solver.table(material)
        places = np.fromiter(
            (
                _place(k & _MASK, k >> 32 & _MASK, k >> 64 & _MASK, k >> 96)
                for k in table.index
            ),
            np.int64,
            len(table.index),
        )
        turns = table.dtw
        codes = np.full(len(places), UNDECIDED, np.int16)
        stored = turns <= MAX_STORED
        won = (table.value == WIN) & stored
        lost = (table.value == LOSS) & stored
        codes[table.value == DRAW] = 0
        codes[won] = turns[won]
        codes[lost] = -turns[lost] - 1
        data[start + places] = codes
    path.parent.mkdir(parents=True, exist_ok=True)
    # written aside, then renamed, so a half-built file is never used
    temp = path.with_suffix('.tmp')
    data.tofile(temp)
    os.replace(temp, path)


class Tablebase:
    """The file of exact results, opened for lookups."""

    def __init__(self, path: Path = PATH) -> None:
        """Map the file; ``FileNotFoundError`` if it hasn't been built."""
        if not path.exists():
            raise FileNotFoundError(
                f'{path} is missing: run "python -m core.tablebase" first'
            )
        with path.open('rb') as file:
            mapped = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        # signed bytes; indexing it gives a plain int, quicker than numpy
        self._data = memoryview(mapped).cast('b')
        self.max_pieces = self._data[0]
        self._starts, size = _layout(self.max_pieces)
        if len(self._data) != size:
            raise ValueError(f'{path} is damaged: build it again')

    def probe(self, pos: Position) -> int | None:
        """The exact result for the side to move: WIN, DRAW or LOSS.

        None if the position has too many pieces, is in the middle of a
        multi-jump, is already over, or if the draw rule could interfere.
        """
        black, white, kings = pos.black, pos.white, pos.kings
        # the common case during a search, so checked first
        if (black | white).bit_count() > self.max_pieces or pos.jump_sq >= 0:
            return None
        if not black or not white:
            return None
        material = (
            (black & ~kings).bit_count(),
            (black & kings).bit_count(),
            (white & ~kings).bit_count(),
            (white & kings).bit_count(),
        )
        start = self._starts[material]
        code = self._data[start + _place(black, white, kings, pos.turn)]
        if code == 0:
            return DRAW
        turns = code if code > 0 else -code - 1
        if code == UNDECIDED or pos.no_progress + turns >= pos.rules.draw_plies:
            return None
        return WIN if code > 0 else LOSS


if __name__ == '__main__':
    build(log=True)
    print(f'wrote {PATH} ({PATH.stat().st_size / 1e6:.0f} MB)')
