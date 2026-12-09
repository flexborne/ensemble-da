import json
import shutil
import sys
from pathlib import Path

import pytest

from poseidon_web.model import Installation

DATA = Path(__file__).parent / 'data'
FAKE = Path(__file__).parent / 'fake_poseidon.py'
MEMBERS = ((1, 0), (1, 1), (2, 0), (2, 1))
MEASUREMENTS = ('Date,DegN,DegE,Value,Depth\n'
                '1986/07/15,41.5,29.5,1.2,10\n'
                '1986/07/15,41.5,29.5,1.4,10\n'
                '1986/07/15,42.5,29.5,0.9,125\n'
                '1986/08/20,41.5,31.0,1.1,50\n')


@pytest.fixture
def installation(tmp_path):
    (tmp_path / 'model').mkdir()
    return Installation(model_dir=tmp_path / 'model', command=(sys.executable, str(FAKE)))


def make_job(root, measurements=MEASUREMENTS, members=MEMBERS, **settings):
    """A communication folder with the fake model's inputs."""
    for d, h in members:
        folder = root / 'Poseidon_parameters' / str(d) / str(h)
        (folder / 'BLS').mkdir(parents=True)
        shutil.copy(DATA / 'proj.dat', folder / 'Proj.dat')
        shutil.copy(DATA / 'release.dat', folder / 'BLS' / 'release.dat')
        shutil.copy(DATA / 'rlriv1.dat', folder / 'BLS' / 'rlriv1.dat')
        (folder / 'BLS' / 'rate.txt').write_text(str(0.2 * d + 0.1 * h))
    general = root / 'General_parameters'
    general.mkdir(parents=True)
    settings = {'start_date': '1986-07-01', 'end_date': '1986-09-01', 'seed': 4, **settings}
    (general / 'General_parameters.dat').write_text(json.dumps(settings))
    (general / 'Measurements.dat').write_text(measurements)
    return root
