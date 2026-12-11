"""The water state of the model's restart files: Initconc.dat (read by a run) and lastconc.xls (written by it).

Layout: six header lines; a row per box with the box number, its water layers and two sediment values; rows of
boxes beyond the box system; the model time on a line of its own. The water concentrations are the analysed
state. A state is written over the file it was read from, so every other value and the time stay as they were.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

N_BOXES = 50


@dataclass(frozen=True)
class WaterState:
    values: np.ndarray                          # (n,) water concentrations, box by box, top layer first
    levels: tuple[int, ...]                     # water layers of boxes 1..N_BOXES
    time: float                                 # model time stamped in the file
    _lines: tuple[str, ...]
    _fields: tuple[tuple[int, int, int], ...]   # (line, start, end) of each water value

    def components(self) -> list[tuple[int, int]]:
        """(box, layer) of every state component, both 1-based."""
        return [(box, layer) for box, n in enumerate(self.levels, 1) for layer in range(1, n + 1)]

    def index(self, box: int, layer: int) -> int:
        """0-based state component of a 1-based box and layer."""
        if not (1 <= box <= len(self.levels) and 1 <= layer <= self.levels[box - 1]):
            raise ValueError(f'no water component in box {box}, layer {layer}')
        return sum(self.levels[:box - 1]) + layer - 1

    def write(self, path, values) -> None:
        """This file with the water concentrations replaced by `values`."""
        values = np.asarray(values, dtype=float)
        if values.shape != self.values.shape or not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError('a restart state needs a finite non-negative concentration per water component')
        lines = list(self._lines)
        for (row, start, end), value, previous in zip(self._fields, values, self.values):
            if value != previous:
                text = f'{value:.3E}'
                if len(text) > end - start:
                    raise ValueError(f'{value} does not fit the {end - start} characters of its field')
                lines[row] = lines[row][:start] + text.rjust(end - start) + lines[row][end:]
        Path(path).write_bytes(''.join(lines).encode('ascii'))


def read_state(path) -> WaterState:
    """The water state of a restart file, in box and layer order."""
    path = Path(path)
    lines = tuple(path.read_bytes().decode('ascii').splitlines(keepends=True))
    boxes, fields, time = {}, {}, None
    for row in range(6, len(lines)):
        tokens = tuple(re.finditer(r'\S+', lines[row]))
        if len(tokens) == 1:
            time = float(tokens[0][0])
        if len(tokens) < 2 or not 1 <= int(tokens[0][0]) <= N_BOXES:
            continue
        box = int(tokens[0][0])
        if box in boxes or not 4 <= len(tokens) <= 7:
            raise ValueError(f'{path}: a repeated or malformed row of box {box}')
        water = tokens[1:-2]                     # the last two values are the sediment
        boxes[box] = [float(t[0].replace('D', 'E')) for t in water]
        fields[box] = [(row, t.start(), t.end()) for t in water]
    if len(boxes) != N_BOXES or time is None:
        raise ValueError(f'{path}: missing box rows or model time')
    order = range(1, N_BOXES + 1)
    values = np.array([v for box in order for v in boxes[box]])
    values.flags.writeable = False
    return WaterState(values, tuple(len(boxes[box]) for box in order), time, lines,
                      tuple(f for box in order for f in fields[box]))
