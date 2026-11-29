"""Ensemble generation: exact covariance of every sampler, the log-normal contract, AR(1) in time."""
from __future__ import annotations

import numpy as np
import pytest

from ensemble_da import GaussianSampler, ar1_step, gaussian_covariance, generate_ensemble, generate_trajectory


def operator_covariance(sampler):
    """A A^T of the sampler's linear map, from the images of the white-noise basis vectors."""
    A = sampler._apply(np.eye(sampler._noise_size))
    return A @ A.T


def kernel(points, std, length):
    """Independent reference: s_i s_j exp(-sum_a ((x_ia - x_ja) / L_a)^2), element by element."""
    x = np.atleast_2d(np.asarray(points, dtype=float).T).T
    s = np.broadcast_to(std, (len(x),))
    L = np.broadcast_to(length, (x.shape[1],))
    return np.array([[s[i] * s[j] * np.exp(-np.sum(((x[i] - x[j]) / L) ** 2)) for j in range(len(x))]
                     for i in range(len(x))])


def grid_points(shape, spacing):
    axes = [np.arange(n) * h for n, h in zip(shape, np.broadcast_to(spacing, (len(shape),)))]
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, len(shape))


def periodic_kernel(n, h, L, images=400):
    """Periodized Gaussian on a circle of n points by a long direct sum over images."""
    d = (np.arange(n)[:, None] - np.arange(n)[None, :]) * h
    c = sum(np.exp(-(((d + k * n * h) / L) ** 2)) for k in range(-images, images + 1))
    return c / c[0, 0]


def _rel(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def _matrices():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((6, 6))
    low = rng.standard_normal((6, 2))
    x = np.array([0.0, 0.3, 0.3, 1.0, 2.0, 2.5])                       # a repeated point
    return {'spd': A @ A.T + np.eye(6), 'rank 2': low @ low.T, 'fully correlated': np.ones((6, 6)),
            'repeated point': gaussian_covariance(x, std=1.0, correlation_length=0.8)}


MATRICES = _matrices()


@pytest.mark.parametrize('name', list(MATRICES))
@pytest.mark.parametrize('scale', [1e-12, 1.0, 1e12])
def test_covariance_factor_reproduces_the_matrix(name, scale):
    B = MATRICES[name] * scale
    s = GaussianSampler.from_covariance(B)
    assert _rel(operator_covariance(s), B) < 1e-12
    np.testing.assert_allclose(s.variance, np.diag(B), rtol=1e-12)


def test_zero_covariance_gives_exact_zeros():
    s = GaussianSampler.from_covariance(np.zeros((3, 3)))
    assert np.array_equal(s.sample(4, rng=1), np.zeros((3, 4)))


@pytest.mark.parametrize('B, message', [(np.array([[1.0, 0.5], [0.0, 1.0]]), 'symmetric'),
                                        (np.array([[1.0, 2.0], [2.0, 1.0]]), 'positive semi-definite')])
def test_invalid_covariance_is_rejected(B, message):
    with pytest.raises(ValueError, match=message):
        GaussianSampler.from_covariance(B)


def test_std_and_factor_samplers():
    s = GaussianSampler.from_std([0.5, 0.0, 2.0])
    assert np.allclose(operator_covariance(s), np.diag([0.25, 0.0, 4.0]))
    assert GaussianSampler.from_std(0.3, size=4).variance.tolist() == pytest.approx([0.09] * 4)
    A = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 2.0]])
    f = GaussianSampler.from_factor(A)
    assert np.allclose(operator_covariance(f), A @ A.T) and np.allclose(f.variance, [1, 2, 4])
    assert f.sample(5, rng=3).shape == (3, 5) and np.array_equal(f.sample(5, rng=3), f.sample(5, rng=3))


@pytest.mark.parametrize('points, std, length', [
    (np.linspace(0, 1, 5), 1.0, 0.3),                                          # isotropic, 1-D
    (np.random.default_rng(1).uniform(0, 10, (7, 2)), np.linspace(0, 2, 7), (4.0, 1.0)),   # anisotropic
    ([[0, 0, 0], [0, 0, 0], [1, 2, 0.5]], [1.0, 0.0, 3.0], 2.0),              # repeated point, zero std
])
def test_gaussian_covariance_and_coordinate_sampler(points, std, length):
    ref = kernel(points, std, length)
    assert np.allclose(gaussian_covariance(points, std=std, correlation_length=length), ref, rtol=1e-14, atol=0)
    s = GaussianSampler.from_coordinates(points, std=std, correlation_length=length)
    assert np.abs(operator_covariance(s) - ref).max() < 1e-12 * np.abs(ref).max()


@pytest.mark.parametrize('shape, spacing, length', [
    ((7,), 1.0, 2.0), ((8,), 1.0, 2.0), ((9,), 1.0, 50.0), ((8,), 1.0, 0.2),    # odd/even, long and short L
    ((6, 5), (1.0, 0.5), (1.5, 3.0)), ((1, 6), 1.0, (3.0, 1.2)), ((4, 3, 5), (1, 2, 1), (0.7, 5.0, 2.0)),
])
@pytest.mark.parametrize('method', ['automatic', 'fft axes'])
def test_grid_sampler_is_the_exact_grid_kernel(shape, spacing, length, method, monkeypatch):
    if method == 'fft axes':
        monkeypatch.setattr('ensemble_da.sampling._leading_harmonics', lambda P, lam: (lam.size, P))
    std = np.linspace(0.5, 2.0, int(np.prod(shape)))
    s = GaussianSampler.from_grid(shape, std=std.reshape(shape), spacing=spacing, correlation_length=length)
    ref = kernel(grid_points(shape, spacing), std, length)
    assert _rel(operator_covariance(s), ref) < 1e-13
    assert np.allclose(s.variance, std ** 2)


@pytest.mark.parametrize('n, h, L', [(10, 1.0, 2.0), (10, 1.0, 30.0), (16, 0.5, 0.3), (7, 1.0, 7.0)])
def test_periodic_axis_is_the_periodized_gaussian(n, h, L):
    s = GaussianSampler.from_grid(n, std=1.0, spacing=h, correlation_length=L, periodic=True)
    assert np.abs(operator_covariance(s) - periodic_kernel(n, h, L)).max() < 1e-13


def test_mixed_periodic_and_open_axes():
    s = GaussianSampler.from_grid((6, 8), std=1.0, spacing=1.0, correlation_length=(2.0, 3.0), periodic=(False, True))
    ref = np.kron(kernel(np.arange(6.0), 1.0, 2.0), periodic_kernel(8, 1.0, 3.0))   # C order: last axis fastest
    assert np.abs(operator_covariance(s) - ref).max() < 1e-13


def test_large_grid_sample_statistics():
    n, L = 4096, 20.0
    E = GaussianSampler.from_grid(n, std=2.0, spacing=1.0, correlation_length=L).sample(200, rng=5)
    assert E.shape == (n, 200)
    assert abs(E.var() / 4.0 - 1.0) < 0.1                                  # unit correlation, std 2
    lag = int(L)                                                          # correlation e^-1 at one length
    r = np.mean(E[:-lag] * E[lag:]) / 4.0
    assert abs(r - np.exp(-1.0)) < 0.06


def test_log_ensemble_median_and_mean():
    state = np.array([1.0, 5.0, 2.0])
    s = GaussianSampler.from_std([0.5, 0.0, 0.2])
    med = generate_ensemble(state, 4, sampler=s, transform='log', rng=7)
    assert np.allclose(np.log(med), np.log(state)[:, None] + s.sample(4, rng=7))
    assert np.array_equal(med[1], np.full(4, 5.0))                        # zero variance: exact value kept
    mean = generate_ensemble(state, 4, sampler=s, transform='log', log_center='mean', rng=7)
    assert np.allclose(mean, med * np.exp(-s.variance / 2)[:, None])
    add = generate_ensemble(state, 4, sampler=s, rng=7)
    assert np.allclose(add, state[:, None] + s.sample(4, rng=7))


def test_log_ensemble_moments():
    """Large ensemble: median contract has E[log x] = log c0, mean contract has E[x] = c0."""
    c0, sd, M = np.array([2.0, 0.5]), np.array([0.4, 0.8]), 200_000
    s = GaussianSampler.from_std(sd)
    med = generate_ensemble(c0, M, sampler=s, transform='log', rng=11)
    assert np.all(np.abs(np.log(med).mean(axis=1) - np.log(c0)) < 6 * sd / np.sqrt(M))
    mean = generate_ensemble(c0, M, sampler=s, transform='log', log_center='mean', rng=12)
    se = c0 * np.sqrt(np.expm1(sd ** 2) / M)                               # standard error of the mean
    assert np.all(np.abs(mean.mean(axis=1) - c0) < 6 * se)


@pytest.mark.parametrize('kwargs, message', [
    ({'state': [1.0, -1.0], 'transform': 'log'}, 'positive'),
    ({'state': [1.0, 2.0, 3.0]}, 'components'),
    ({'state': [1.0, 2.0], 'transform': 'sqrt'}, 'transform'),
    ({'state': [1.0, 2.0], 'transform': 'log', 'log_center': 'mode'}, 'log_center'),
])
def test_generate_ensemble_rejects_inconsistent_calls(kwargs, message):
    with pytest.raises(ValueError, match=message):
        generate_ensemble(n_members=3, sampler=GaussianSampler.from_std([0.1, 0.1]), **kwargs)


def test_ar1_step_limits():
    prev, new = np.array([1.0, -2.0]), np.array([0.5, 0.5])
    assert np.array_equal(ar1_step(prev, new, dt=0.3, tau=np.inf), prev)
    assert np.array_equal(ar1_step(prev, new, dt=0.3, tau=0.0), new)
    a = np.exp(-0.3 / 2.0)
    assert np.allclose(ar1_step(prev, new, dt=0.3, tau=2.0), a * prev + np.sqrt(1 - a ** 2) * new)
    assert np.allclose(ar1_step(prev, new, dt=1e-12, tau=1.0), prev + np.sqrt(2e-12) * new)   # small dt/tau


def test_trajectory_time_covariance():
    """cov(e(t_i), e(t_j)) = exp(-|t_i - t_j| / tau) B on non-uniform times."""
    times, tau, M = np.array([0.0, 0.1, 0.5, 1.6]), 0.7, 100_000
    B = np.array([[1.0, 0.6], [0.6, 2.0]])
    X = generate_trajectory(np.zeros((4, 2)), times, M, sampler=GaussianSampler.from_covariance(B), tau=tau, rng=13)
    assert X.shape == (4, 2, M)
    for i in range(4):
        for j in range(4):
            target = np.exp(-abs(times[i] - times[j]) / tau) * B
            emp = X[i] @ X[j].T / M
            assert np.abs(emp - target).max() < 6 * np.sqrt(8.0 / M)         # SE^2 <= (B_ii B_jj + B_ij^2) / M


def test_trajectory_limits_and_log_mode():
    s = GaussianSampler.from_std([0.3, 0.1])
    states = np.array([[1.0, 2.0], [1.5, 2.5], [2.0, 3.0]])
    const = generate_trajectory(states, [0.0, 1.0, 2.0], 5, sampler=s, tau=np.inf, transform='log', rng=2)
    assert np.allclose(np.log(const) - np.log(states)[:, :, None], np.log(const[0]) - np.log(states[0])[:, None])
    white = generate_trajectory(states, [0.0, 1.0, 2.0], 5, sampler=s, tau=0.0, rng=2)
    first = generate_ensemble(states[0], 5, sampler=s, rng=2)
    assert np.allclose(white[0], first) and not np.allclose(white[1] - states[1][:, None], first - states[0][:, None])


@pytest.mark.parametrize('ratio', [1e-3, 0.3, 1.0, 30.0, 1000.0])
@pytest.mark.parametrize('method', ['automatic', 'fft axes'])
def test_open_axis_at_extreme_correlation_lengths(ratio, method, monkeypatch):
    if method == 'fft axes':
        monkeypatch.setattr('ensemble_da.sampling._leading_harmonics', lambda P, lam: (lam.size, P))
    s = GaussianSampler.from_grid(9, std=1.0, spacing=1.0, correlation_length=ratio)
    assert _rel(operator_covariance(s), kernel(np.arange(9.0), 1.0, ratio)) < 1e-12


@pytest.mark.parametrize('ratio', [1e-4, 0.5, 1.0, 1.0001, 3.0, 1000.0])    # L / period, both branches
def test_periodic_axis_at_extreme_correlation_lengths(ratio):
    n = 8
    s = GaussianSampler.from_grid(n, std=1.0, spacing=1.0, correlation_length=ratio * n, periodic=True)
    ref = periodic_kernel(n, 1.0, ratio * n, images=int(7 * ratio) + 8)
    assert np.abs(operator_covariance(s) - ref).max() < 1e-12


def test_periodized_spectrum_is_non_negative_and_reproduces_the_open_kernel():
    """FFT axes use the periodized kernel: non-negative by construction; on an open axis a period
    P >= n - 1 + DECAY L/h keeps every element of the correlation within eps of exp(-(d/L)^2)."""
    from ensemble_da.sampling import DECAY, _periodic_spectrum
    worst = 0.0
    for n in (2, 9, 100, 1025, 4000):
        for ratio in np.logspace(-4, 3, 15):
            P = max(n, n - 1 + int(np.ceil(DECAY * ratio)))
            lam = _periodic_spectrum(P, 1.0, ratio)
            assert lam.min() >= 0.0
            row = np.fft.irfft(lam, n=P)[:n]                           # first row of the circulant covariance
            worst = max(worst, np.abs(row - np.exp(-((np.arange(n) / ratio) ** 2))).max())
    assert worst < 1e-14


@pytest.mark.parametrize('n, ratio', [(128, 32.0), (128, 500.0), (1024, 500.0), (1024, 2000.0), (1025, 2000.0),
                                      (10_000, 1e5), (4096, 60.0)])
@pytest.mark.parametrize('periodic', [False, True])
def test_leading_harmonics_factor(n, ratio, periodic):
    """The factor of the leading harmonics (the FFT's spectral square root, truncated below eps) reproduces
    the (periodized) kernel to rounding with few columns."""
    from ensemble_da.sampling import DECAY, _harmonics_factor, _leading_harmonics, _periodic_spectrum
    P = n if periodic else max(n, n - 1 + int(np.ceil(DECAY * ratio)))
    lam = _periodic_spectrum(P, 1.0, ratio)
    K, r = _leading_harmonics(P, lam)
    A = _harmonics_factor(n, P, lam, K)
    assert A.shape == (n, r) and r < 300
    rows = np.unique(np.linspace(0, n - 1, min(n, 400)).astype(int))   # a subset of a long axis
    d = np.subtract.outer(rows, rows)
    if periodic:
        images = range(-int(7 * ratio / n) - 2, int(7 * ratio / n) + 3)
        ref = sum(np.exp(-(((d + k * n) / ratio) ** 2)) for k in images)
        ref = ref / ref[0, 0]
    else:
        ref = np.exp(-((d / ratio) ** 2))
    assert np.abs(A[rows] @ A[rows].T - ref).max() < 1e-14


def test_method_choice_by_operation_count():
    """Few harmonics on a short axis: the factor; a long axis whose factor would be large: the FFT."""
    from ensemble_da.sampling import _axis_plan
    assert _axis_plan(1024, 1.0, 2000.0, False)[3] is not None
    assert _axis_plan(100_000, 1.0, 50.0, False)[3] is None              # n r = 7.5e8 >> P log2 P
    assert _axis_plan(1024, 1.0, 1.0, False)[3] is None                  # broad spectrum


def test_long_correlation_on_a_multi_axis_grid():
    """128 x 128 and 1025 x 1025 with L = 1000-2000 steps: FFT embeddings would need ~1e8 points per member;
    the leading-harmonics factors need a few columns per axis, with no threshold on the axis length."""
    for shape, L in (((128, 128), 1000.0), ((1025, 1025), 2000.0)):
        s = GaussianSampler.from_grid(shape, std=1.0, spacing=1.0, correlation_length=L)
        assert s._noise_size < 1000 and s.sample(2, rng=1).shape == (shape[0] * shape[1], 2)
    small = GaussianSampler.from_grid((7, 6), std=1.0, spacing=1.0, correlation_length=(1000.0, 2.0))
    assert _rel(operator_covariance(small), kernel(grid_points((7, 6), 1.0), 1.0, (1000.0, 2.0))) < 1e-12


def test_coordinate_axes_and_positive_lengths_are_required():
    with pytest.raises(ValueError, match='broadcast'):                  # 2 lengths for 1-D coordinates
        gaussian_covariance(np.arange(4.0), std=1.0, correlation_length=[1.0, 2.0])
    with pytest.raises(ValueError, match='positive'):
        GaussianSampler.from_grid(5, std=1.0, spacing=1.0, correlation_length=0.0)


def test_standard_deviations_are_owned_and_non_negative():
    std = np.array([0.5, 1.0])
    s = GaussianSampler.from_std(std)
    std[0] = 9.0                                                       # the sampler keeps its own copy
    np.testing.assert_array_equal(s.variance, [0.25, 1.0])
    for build in (lambda: GaussianSampler.from_std([0.1, -0.1]),
                  lambda: gaussian_covariance([0.0, 1.0], std=[1.0, -1.0], correlation_length=1.0),
                  lambda: GaussianSampler.from_grid(2, std=[1.0, -1.0], spacing=1.0, correlation_length=1.0)):
        with pytest.raises(ValueError, match='non-negative'):
            build()
    with pytest.raises(TypeError):                                     # 10.9 points is not a grid size
        GaussianSampler.from_grid(10.9, std=1.0, spacing=1.0, correlation_length=1.0)


def test_ar1_and_trajectory_domains():
    prev, new = np.array([1.0, -2.0]), np.array([0.5, 0.5])
    np.testing.assert_array_equal(ar1_step(prev, new, dt=0.0, tau=0.0), prev)    # no time passes
    with pytest.raises(ValueError, match='non-negative'):
        ar1_step(prev, new, dt=-0.1, tau=1.0)
    with pytest.raises(ValueError, match='states for'):
        generate_trajectory(np.zeros((3, 2)), [0.0, 1.0], 4, sampler=GaussianSampler.from_std([1.0, 1.0]), tau=1.0)


def test_log_normal_in_log_space_and_exact_unperturbed_components():
    """sigma = 40 with the mean contract shifts by -800: state * exp(e - 800) underflows, the log-space
    form does not; a zero-variance component keeps its exact value."""
    s = GaussianSampler.from_std([40.0, 0.0])
    X = generate_ensemble([1e300, 0.1 + 0.2], 3, sampler=s, transform='log', log_center='mean', rng=4)
    E = s.sample(3, rng=4)
    np.testing.assert_allclose(np.log(X[0]), np.log(1e300) + E[0] - 800.0, rtol=1e-12)
    assert np.all(X[0] > 0) and np.array_equal(X[1], np.full(3, 0.1 + 0.2))


def test_negative_variance_is_not_rounding():
    with pytest.raises(ValueError, match='negative variance'):
        GaussianSampler.from_covariance(np.diag([1.0, -5e-11]))
    with pytest.raises(ValueError, match='positive semi-definite'):
        GaussianSampler.from_covariance([[1.0, 1.0 + 1e-9], [1.0 + 1e-9, 1.0]])      # correlation above 1


def test_parameter_domains():
    with pytest.raises(ValueError, match='non-negative'):
        ar1_step(np.zeros(2), np.ones(2), dt=float('nan'), tau=1.0)
    s = GaussianSampler.from_std([1.0])
    with pytest.raises(ValueError, match='strictly increasing'):
        generate_trajectory(np.zeros((2, 1)), [0.0, 0.0], 3, sampler=s, tau=1.0)
    with pytest.raises(ValueError, match='non-negative'):
        generate_trajectory(np.zeros((1, 1)), [0.0], 3, sampler=s, tau=-1.0)
    with pytest.raises(ValueError, match='positive'):
        gaussian_covariance(np.arange(3.0), std=1.0, correlation_length=-1.0)


def test_covariance_checks_do_not_depend_on_units():
    with pytest.raises(ValueError, match='negative variance'):
        GaussianSampler.from_covariance(np.diag([1e20, -1.0]))             # -1 is no rounding of 1e20
    B = np.diag([1e20, 1.0, 1.0])
    B[1, 2], B[2, 1] = 0.5, 0.4                                            # asymmetric block of small components
    with pytest.raises(ValueError, match='symmetric'):
        GaussianSampler.from_covariance(B)
    with pytest.raises(ValueError, match='zero variance'):
        GaussianSampler.from_covariance([[0.0, 0.1], [0.1, 1.0]])
    corr = np.array([[1.0, 0.6, 0.2], [0.6, 1.0, 0.3], [0.2, 0.3, 1.0]])
    scale = np.array([1e10, 1.0, 1e-10])                                  # components in very different units
    s = GaussianSampler.from_covariance(corr * np.outer(scale, scale))
    np.testing.assert_allclose(operator_covariance(s) / np.outer(scale, scale), corr, rtol=0, atol=1e-14)


def test_infinite_spatial_parameters_are_rejected():
    for build in (lambda: GaussianSampler.from_grid(4, std=1.0, spacing=1.0, correlation_length=np.inf),
                  lambda: GaussianSampler.from_std([1.0, np.inf]),
                  lambda: gaussian_covariance(np.arange(3.0), std=1.0, correlation_length=np.inf)):
        with pytest.raises(ValueError, match='finite'):
            build()


def test_automatic_choice_is_exact_on_both_sides_of_the_switch():
    """FFT or leading-harmonics evaluation of the same spectrum: only cost differs, not the covariance."""
    from ensemble_da.sampling import _axis_plan
    n, ratios = 40, np.logspace(0, 2, 200)
    k = [_axis_plan(n, 1.0, r, False)[3] is not None for r in ratios].index(True)    # first factor ratio
    for ratio in ratios[k - 1:k + 1]:
        s = GaussianSampler.from_grid(n, std=1.0, spacing=1.0, correlation_length=ratio)
        assert _rel(operator_covariance(s), kernel(np.arange(n, dtype=float), 1.0, ratio)) < 1e-13


def test_mixed_factor_and_fft_axes_and_declared_variance():
    from ensemble_da.sampling import _axis_plan
    shape, length = (30, 24), (1.0, 300.0)
    assert _axis_plan(30, 1.0, 1.0, False)[3] is None and _axis_plan(24, 1.0, 300.0, False)[3] is not None
    std = np.linspace(0.5, 2.0, 720)
    s = GaussianSampler.from_grid(shape, std=std, spacing=1.0, correlation_length=length)
    C = operator_covariance(s)
    assert _rel(C, kernel(grid_points(shape, 1.0), std, length)) < 1e-13
    np.testing.assert_allclose(np.diag(C), s.variance, rtol=1e-13)


def test_huge_embeddings_are_planned_without_allocating_them():
    """128 points with L = 1e8 steps: the embedding has ~6e8 points, but only the few significant
    harmonics are ever computed."""
    from ensemble_da.sampling import _axis_plan
    size, P, lam, K = _axis_plan(128, 1.0, 1e8, False)
    assert P > 5e8 and lam.size < 50 and K is not None and size < 50
    s = GaussianSampler.from_grid((128, 128), std=1.0, spacing=1.0, correlation_length=1e8)
    assert s.sample(2, rng=1).shape == (128 * 128, 2)


def test_tiny_and_non_finite_covariances():
    s = GaussianSampler.from_covariance(np.diag([1e-320, 1.0]))          # inv inv^T would overflow
    np.testing.assert_allclose(operator_covariance(s), np.diag([1e-320, 1.0]), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match='finite'):
        GaussianSampler.from_covariance([[1.0, np.nan], [np.nan, 1.0]])
    with pytest.raises(ValueError, match='finite'):
        generate_trajectory(np.zeros((2, 1)), [0.0, np.inf], 2, sampler=GaussianSampler.from_std([1.0]), tau=np.inf)



def test_covariances_must_be_square():
    with pytest.raises(ValueError, match='square'):
        GaussianSampler.from_covariance(np.array([[1.0, 1.0]]))         # would broadcast to (2, 2)
