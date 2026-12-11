"""POSEIDON runs of one ensemble member in its own work directory.

Checked with the model build of the archived experiment: with Initial = True in Proj.dat a run starts from the
restart state in Initconc.dat, whose time stamp is the start (model years); with Initial = False it starts from
the model's own initial state at model time 0. BLS/release.dat lists the output moments (Nobs, then one offset
in years from the start per line); the run ends at the last one, writes the water state to lastconc.xls and a
row per moment to every result file. The release series (BLS/rlprec<N>.dat from the atmosphere, rlriv<N>.dat from
the rivers, rloth<N>.dat other releases: steps of a duration in years and a release) begin at model time 0 and
are read from the start of every run too, so a run from a later state gets them shifted to its start.
"""
from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .state import read_state

RESULT_FILES = ('concwat_1Lay.txt', 'concwat_2Lay.txt', 'concwat_3Lay.txt', 'concwat_4Lay.txt')
"""The files the web system loads: the concentrations in water of its 4 layers, named as the model writes them."""
RELEASE_SERIES = re.compile(r'rl(?:prec|riv|oth)\d+\.dat', re.IGNORECASE)
SERIES = '.release-series'                      # the member's release series as given, in its work directory


PAUSE = re.compile(rb'^[ \t]*(?:fortran[ \t]+)?pause\b', re.IGNORECASE | re.MULTILINE)   # the model waits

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
    of the same name in any letter case under the installation's spelling (a native build opens proj.dat and
    initconc.dat as it spells them). The release series are kept as given for the runs to shift."""
    shutil.copytree(installation.model_dir, work)
    for source in sorted(Path(inputs).rglob('*')):
        if source.is_file():
            folder = work
            for part in source.relative_to(inputs).parent.parts:
                folder = _file(folder, part)
                folder.mkdir(exist_ok=True)
            shutil.copy2(source, _file(folder, source.name))
    (work / SERIES).mkdir()
    for path in _file(work, 'BLS').glob('*'):
        if RELEASE_SERIES.fullmatch(path.name):
            shutil.copy2(path, work / SERIES / path.name)


def run(installation, work, start, values, moments):
    """One run to the last of `moments` (model years, increasing): from `start` (the WaterState of the member's
    last run, its concentrations replaced by `values`) or, with start None, from the model's own initial state at
    model time 0; the member's release series from the start of the run on. Returns the water state at the end and
    {result file: (header lines, one row per moment)}."""
    t0 = 0.0 if start is None else start.time
    bls = _file(work, 'BLS')
    set_initial(_file(work, 'Proj.dat'), start is not None)
    set_moments(_file(bls, 'release.dat'), [m - t0 for m in moments])
    for source in (work / SERIES).iterdir():
        shift_series(source, _file(bls, source.name), t0)
    if start is not None:
        start.write(_file(work, 'initconc.dat'), values)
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
    moments = [f'{x:.15g}' for x in offsets]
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
    """Exit code and output of the command run in `work`. The model's checks end in a Fortran PAUSE after their
    message, and a build without a terminal then waits for ever: at a PAUSE the model is stopped, RuntimeError."""
    if terminal:
        import pty                               # Linux and macOS only (wine); not on Windows
        reader, writer = pty.openpty()
        p = subprocess.Popen(command, cwd=work, stdin=writer, stdout=writer, stderr=writer)
        os.close(writer)
    else:
        p = subprocess.Popen(command, cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT)
        reader = p.stdout.fileno()
    output, paused = bytearray(), False
    with p:
        while True:                              # drain until the end of output or the model's exit
            # a pipe ends when the model exits; a terminal may outlive it (a process it started holds it), so it
            # is polled (select works on pipes on Linux and macOS only, on terminals everywhere it exists)
            if terminal and not select.select([reader], [], [], 0.2)[0]:
                if p.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(reader, 65536)
            except OSError:                      # every writer has closed the terminal (Linux)
                chunk = b''
            if not chunk:
                break
            output += chunk
            if PAUSE.search(output, max(0, len(output) - len(chunk) - 64)):
                paused = True
                p.kill()
                break
    if terminal:
        os.close(reader)
    log = output.decode('latin-1')
    if paused:
        raise RuntimeError(f'POSEIDON stopped at a PAUSE in {work}: {log[-800:]}')
    return p.returncode, log
