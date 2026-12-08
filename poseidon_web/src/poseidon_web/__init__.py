"""POSEIDON Web calculations with ensemble data assimilation: the web system's communication folder, POSEIDON
runs of the ensemble members, and the ensemble Kalman filter or the window smoother of ensemble_da between them."""
from .model import Installation, installation
from .run import calculate, main, run_job

__all__ = ['Installation', 'calculate', 'installation', 'main', 'run_job']
