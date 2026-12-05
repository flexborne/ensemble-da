"""Analysis spaces: the state as given ('none') or its natural log ('log', positive quantities)."""
from __future__ import annotations

import numpy as np

TRANSFORMS = ('none', 'log')


def check_transform(transform) -> None:
    if transform not in TRANSFORMS:
        raise ValueError(f'transform must be one of {TRANSFORMS} (got {transform!r})')


def to_space(X, transform) -> np.ndarray:
    """X in the analysis space: log X for transform='log', otherwise X itself (as floats)."""
    return to_log(X) if transform == 'log' else np.asarray(X, dtype=float)


def to_log(X) -> np.ndarray:
    """Natural log of a positive, log-normally distributed quantity."""
    X = np.asarray(X, dtype=float)
    if not np.all(np.isfinite(X) & (X > 0)):
        raise ValueError("transform='log' needs finite positive values")
    return np.log(X)
