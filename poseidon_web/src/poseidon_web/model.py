"""POSEIDON runs of one ensemble member in its own work directory.

Checked with the model build of the archived experiment: with Initial = True in Proj.dat a run starts from the
restart state in Initconc.dat, whose time stamp is the start (model years); with Initial = False it starts from
the model's own initial state at model time 0. BLS/release.dat lists the output moments (Nobs, then one offset
in years from the start per line); the run ends at the last one, writes the water state to lastconc.xls and a
row per moment to every result file. The release series (BLS/rlprec<N>.dat from the atmosphere, rlriv<N>.dat from
the rivers: steps of a duration in years and a release) are read from the start of every run too, so a run from a
later state gets them shifted to its start.
"""
from __future__ import annotations

import os
import pty
import re
import select
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .state import read_state

RESULT_FILES = (
    'concbiol_Alg.txt', 'concbiol_Crs.txt', 'concbiol_NPF.txt', 'concbiol_PF.txt', 'concbiol_Zpl.txt',
    'concbiol_BF.txt', 'concbiol_Bpf.txt', 'concbiol_Inv.txt', 'concbiol_Tpf.txt', 'concsed.txt',
    'concwat_2lay.txt', 'concwat_3lay.txt', 'concwat_4lay.txt', 'concwat_1LaY.txt', 'concbiol_MOL.txt',
    'doses_ind_TOT.txt',
)
"""The files the web system loads (preliminary agreements, item 2)."""
RELEASE_SERIES = re.compile(r'rl(?:prec|riv)\d+\.dat', re.IGNORECASE)
SERIES = '.release-series'                      # the member's release series as given, in its work directory


@dataclass(frozen=True)
class Installation:
    """The server's POSEIDON. Every member's work directory is a copy of model_dir with the member's Proj.dat
    and BLS/ over it; the command runs there."""

    model_dir: Path
    command: tuple[str, ...]                    # e.g. ('wine', '/opt/POSEIDON_WEB/Poseidon_Black_Sea/Poseidon4.exe')
    terminal: bool = False                      # run under a pseudo-terminal (a console build under wine needs one)
    workers: int = 1                            # members run at the same time
    result_files: tuple[str, ...] = field(default=RESULT_FILES)


def installation(poseidon, workers=1) -> Installation:
    """The POSEIDON executable in its model folder. A Windows build (.exe) runs under wine, with a pseudo-terminal,
    on other systems."""
    executable = Path(poseidon).resolve()
    wine = executable.suffix.lower() == '.exe' and os.name != 'nt'
    return Installation(executable.parent, ('wine', str(executable)) if wine else (str(executable),), terminal=wine,
                        workers=workers)


def prepare(installation, inputs, work) -> None:
    """A member's work directory: the installation, then the member's own files over it, each replacing the file
    of the same name in any letter case (a native build would otherwise find the installation's proj.dat beside
    the member's Proj.dat). The release series are kept as given for the runs to shift."""
    shutil.copytree(installation.model_dir, work)
    for source in sorted(Path(inputs).rglob('*')):
        if source.is_file():
            folder = work
            for part in source.relative_to(inputs).parent.parts:
                folder = _file(folder, part)
                folder.mkdir(exist_ok=True)
            _file(folder, source.name).unlink(missing_ok=True)
            shutil.copy2(source, folder / source.name)
    (work / SERIES).mkdir()
    for path in _file(work, 'BLS').glob('*'):
        if RELEASE_SERIES.fullmatch(path.name):
            shutil.copy2(path, work / SERIES / path.name)


def run(installation, work, start, values, moments, series_start):
    """One run to the last of `moments` (model years, increasing): from `start` (the WaterState of the member's
    last run, its concentrations replaced by `values`) or, with start None, from the model's own initial state;
    the member's release series, which begin at model time `series_start`, from the start of the run on.
    Returns the water state at the end and {result file: (header lines, one row per moment)}."""
    t0 = 0.0 if start is None else start.time
    bls = _file(work, 'BLS')
    set_initial(_file(work, 'Proj.dat'), start is not None)
    set_moments(_file(bls, 'release.dat'), [m - t0 for m in moments])
    for source in (work / SERIES).iterdir():
        shift_series(source, _file(bls, source.name), t0 - series_start)
    if start is not None:
        start.write(_file(work, 'Initconc.dat'), values)
    for name in ('lastconc.xls', *installation.result_files):
        _file(work, name).unlink(missing_ok=True)
    code, log = _execute(installation.command, work, installation.terminal)
    last = _file(work, 'lastconc.xls')
    if code != 0 or not last.is_file():
        raise RuntimeError(f'POSEIDON failed in {work} (exit code {code}): {log[-800:]}')
    end = read_state(last)
    if not np.isclose(end.time, moments[-1], rtol=1e-9, atol=1e-6):
        raise RuntimeError(f'POSEIDON in {work} ended at model time {end.time}, expected {moments[-1]}')
    return end, {name: read_series(_file(work, name), moments) for name in installation.result_files}


def set_initial(path, restart) -> None:
    """Proj.dat: Initial = True (start from Initconc.dat) or False (the model's own initial state)."""
    text = path.read_bytes().decode('latin-1')
    text, found = re.subn(r'^(\s*)(?:True|False)(?=\s+Initial\b)', lambda m: m[1] + str(bool(restart)), text,
                          count=1, flags=re.MULTILINE | re.IGNORECASE)
    if not found:
        raise ValueError(f'{path}: no Initial line')
    path.write_bytes(text.encode('latin-1'))


def set_moments(path, offsets) -> None:
    """release.dat: the output moments, in years after the start, one per line after the Nobs line."""
    text = path.read_bytes().decode('latin-1')
    eol = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(eol)
    k = next(i for i, line in enumerate(lines) if 'Nobs' in line)
    old = int(lines[k].split()[0])
    comment = lines[k + old].partition('\t')[2]          # what follows the last moment: its description
    moments = [f'{x:.12g}' for x in offsets]
    moments[-1] += '\t' + comment
    lines[k:k + old + 1] = [re.sub(r'^\s*\d+', str(len(offsets)), lines[k]), *moments]
    path.write_bytes(eol.join(lines).encode('latin-1'))


def shift_series(source, target, years) -> None:
    """A release series from `years` after its beginning on: title, Nmsr, the number of boxes, reltp (2: steps),
    the box, then Nmsr steps of a duration in years and the release."""
    text = source.read_bytes().decode('latin-1')
    eol = '\r\n' if '\r\n' in text else '\n'
    lines = text.split(eol)
    n, boxes, kind = (int(lines[k].split()[0]) for k in (1, 2, 3))
    if years and (boxes != 1 or kind != 2):
        raise ValueError(f'{source}: only steps of a release into one box can be continued from a restart')
    steps = []
    for line in lines[5:5 + n]:
        lead, duration, rest = re.match(r'(\s*)(\S+)(.*)', line).groups()
        if float(duration) <= years + 1e-9:                # the step ended before this run
            years -= float(duration)
            continue
        steps.append(f'{lead}{float(duration) - years:.10g}{rest}' if years else line)
        years = 0.0
    if not steps:
        raise ValueError(f'{source}: the release series ends before this run')
    lines[1] = re.sub(r'\d+', str(len(steps)), lines[1], count=1)
    lines[5:5 + n] = steps
    target.write_bytes(eol.join(lines).encode('latin-1'))


def read_series(path, moments):
    """(header lines, data rows) of a result file; its rows must be the output moments."""
    lines = path.read_text(encoding='latin-1').splitlines(keepends=True)
    rows = [i for i, line in enumerate(lines) if line.split() and _number(line.split()[0])]
    times = [float(lines[i].split()[0]) for i in rows]
    if len(times) != len(moments) or not np.allclose(times, moments, rtol=1e-6, atol=1e-9):
        raise RuntimeError(f'{path}: rows at model times {times}, expected {list(moments)}')
    return lines[:rows[0]], [lines[i] for i in rows]


def _number(token) -> bool:
    try:
        float(token)
    except ValueError:
        return False
    return True


def _file(folder, name) -> Path:
    """The file of that name in any letter case (the model and the web system spell them differently)."""
    return next((p for p in folder.iterdir() if p.name.lower() == name.lower()), folder / name)


def _execute(command, work, terminal):
    """Exit code and output of the command run in `work`."""
    if not terminal:
        done = subprocess.run(command, cwd=work, stdin=subprocess.DEVNULL, capture_output=True)
        return done.returncode, (done.stdout + done.stderr).decode('latin-1')
    controller, terminal_end = pty.openpty()
    output = bytearray()
    with subprocess.Popen(command, cwd=work, stdin=terminal_end, stdout=terminal_end, stderr=terminal_end) as p:
        os.close(terminal_end)
        while True:                              # drain until the end of output or the model's exit
            if select.select([controller], [], [], 0.2)[0]:
                try:
                    chunk = os.read(controller, 65536)
                except OSError:                  # every writer has closed the terminal (Linux)
                    chunk = b''
                if not chunk:
                    break
                output += chunk
            elif p.poll() is not None:           # exited; a process it started may still hold the terminal
                break
    os.close(controller)
    return p.returncode, output.decode('latin-1')
