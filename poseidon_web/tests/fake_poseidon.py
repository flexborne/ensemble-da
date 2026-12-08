"""A stand-in for POSEIDON in the tests: it reads and writes the same files in its work directory.

Water: c(t) = c0 exp(-0.5 dt) + rate dt with the member's rate in BLS/rate.txt, from Initconc.dat (Initial = True)
or from c0 = 1 at model time 0. A file BLS/fail makes it exit with code 3.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import numpy as np  # noqa: E402

from poseidon_web.model import RESULT_FILES  # noqa: E402
from poseidon_web.state import read_state  # noqa: E402

TEMPLATE = Path(__file__).parent / 'data' / 'Initconc.dat'


def main():
    work = Path.cwd()
    if (work / 'BLS' / 'fail').exists():
        sys.exit(3)
    proj = next(p for p in work.iterdir() if p.name.lower() == 'proj.dat').read_text(encoding='latin-1')
    restart = re.search(r'^\s*(True|False)\s+Initial', proj, re.MULTILINE)[1] == 'True'
    release = (work / 'BLS' / 'release.dat').read_text(encoding='latin-1').splitlines()
    k = next(i for i, line in enumerate(release) if 'Nobs' in line)
    offsets = [float(release[k + 1 + j].split()[0]) for j in range(int(release[k].split()[0]))]
    state = read_state(work / 'Initconc.dat' if restart else TEMPLATE)
    t0, c0 = (state.time, state.values) if restart else (0.0, np.ones(state.values.size))
    rate = float((work / 'BLS' / 'rate.txt').read_text())

    def at(dt):
        return c0 * np.exp(-0.5 * dt) + rate * dt

    for name in RESULT_FILES:
        rows = ''.join(f'{t0 + dt:.7E} ' + ' '.join(f'{v:.7E}' for v in at(dt)) + '\n' for dt in offsets)
        (work / name).write_text(f' # {name}\n      time(yr)  water\n{rows}')
    state.write(work / 'lastconc.xls', at(offsets[-1]))
    lines = (work / 'lastconc.xls').read_text().splitlines(keepends=True)
    stamp = max(i for i, line in enumerate(lines) if len(line.split()) == 1)
    lines[stamp] = f'   {t0 + offsets[-1]:.11f}     \r\n'
    (work / 'lastconc.xls').write_text(''.join(lines), newline='')


if __name__ == '__main__':
    main()
