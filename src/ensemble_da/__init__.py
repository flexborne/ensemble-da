"""ensemble_da — model-independent ensemble Kalman analysis (filter and smoother).

The package takes a forecast ensemble, observations, an observation operator and observation
errors, and returns the analysis ensemble. It does not implement a forecast model: sequential
cycles receive the model as a callable. For a model without an ensemble, GaussianSampler and
generate_ensemble / generate_trajectory build one from a stated error model.

    from ensemble_da import assimilate, Localization, observation_covariance
"""
from .analysis import analysis_update
from .assimilate import AssimilationResult, assimilate, assimilate_window
from .covariance import Localization, estimate_covariance, great_circle_distance
from .cycle import (CycleResult, CycleStep, SequentialResult, derive_windows, member_forecast, plan_cycle, run_cycle,
                    run_sequential)
from .observations import Observations, observation_covariance, perturbed_observations
from .reference import reference_analysis
from .sampling import GaussianSampler, ar1_step, gaussian_covariance, generate_ensemble, generate_trajectory
from .state import WindowState, build_window_state

__version__ = '0.2.0'

__all__ = [
    '__version__',
    'assimilate', 'assimilate_window', 'AssimilationResult',
    'analysis_update', 'reference_analysis',
    'estimate_covariance', 'Localization', 'great_circle_distance',
    'observation_covariance', 'perturbed_observations', 'Observations',
    'build_window_state', 'WindowState',
    'run_sequential', 'SequentialResult', 'member_forecast',
    'run_cycle', 'plan_cycle', 'derive_windows', 'CycleResult', 'CycleStep',
    'GaussianSampler', 'gaussian_covariance', 'generate_ensemble', 'generate_trajectory', 'ar1_step',
]
