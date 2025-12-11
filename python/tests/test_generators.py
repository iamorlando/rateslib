import numpy as np
import pytest
from statistics import NormalDist

from rateslib.generators import Generator, PseudoGenerator, SobolGenerator

_EPS = np.finfo(float).eps


def _inv_norm(data: np.ndarray) -> np.ndarray:
    clip = np.clip(data, _EPS, 1 - _EPS)
    inv_cdf = np.vectorize(NormalDist().inv_cdf)
    return inv_cdf(clip)


def test_sobol_generate_raw_shape_and_kind() -> None:
    gen = SobolGenerator()
    raw = gen.generate_raw(5, 2)

    assert isinstance(raw, np.ndarray)
    assert raw.shape == (5, 2)
    assert raw.dtype == np.float64
    assert gen.kind == "sobol"
    assert isinstance(gen, Generator)
    assert np.all(raw >= 0.0)
    assert np.all(raw < 1.0)


def test_sobol_generate_reproducible() -> None:
    gen = SobolGenerator()

    first = gen.generate_raw(4, 3)
    second = gen.generate_raw(4, 3)

    np.testing.assert_allclose(first, second)


def test_sobol_generate_normalizes_raw() -> None:
    gen = SobolGenerator()
    raw = gen.generate_raw(4, 3)
    normalized = gen.generate_normal(4, 3)

    np.testing.assert_allclose(normalized, _inv_norm(raw))


@pytest.mark.parametrize(
    ("dimensions", "iterations"),
    [(0, 5), (3, 0)],
)
def test_sobol_invalid_inputs(dimensions: int, iterations: int) -> None:
    with pytest.raises(ValueError):
        SobolGenerator().generate_raw(iterations=iterations, dimensions=dimensions)


def test_pseudo_raw_shape_and_kind() -> None:
    gen = PseudoGenerator()
    data = gen.generate_raw(4, 3)

    assert data.shape == (4, 3)
    assert gen.kind == "pseudo"
    assert isinstance(gen, Generator)
    assert np.all(data >= 0.0)
    assert np.all(data < 1.0)


def test_pseudo_reproducible_with_seed() -> None:
    gen = PseudoGenerator(seed=99)
    np.testing.assert_allclose(gen.generate_raw(3, 2), gen.generate_raw(3, 2))


def test_pseudo_generate_normalizes_raw() -> None:
    gen = PseudoGenerator(seed=123)
    raw = gen.generate_raw(3, 2)
    normed = gen.generate_normal(3, 2)
    np.testing.assert_allclose(normed, _inv_norm(raw))


@pytest.mark.parametrize(
    ("dimensions", "iterations"),
    [(0, 1), (2, 0)],
)
def test_pseudo_invalid_inputs(dimensions: int, iterations: int) -> None:
    with pytest.raises(ValueError):
        PseudoGenerator().generate_raw(iterations=iterations, dimensions=dimensions)


def test_generate_corr_identity_matches_normal() -> None:
    gen = PseudoGenerator(seed=7)
    corr = np.eye(2)
    normals = gen.generate_normal(iterations=3, dimensions=2 * 1)
    corr_normals = gen.generate(iterations=3, base_dimensionality=1, corr=corr)
    reshaped = normals.reshape(3, 1, 2)
    np.testing.assert_allclose(corr_normals, reshaped)


def test_generate_corr_applies_cholesky() -> None:
    gen = PseudoGenerator(seed=5)
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    base_dimensionality = 1
    raw = gen.generate_normal(iterations=2, dimensions=2 * base_dimensionality)
    reshaped = raw.reshape(2, base_dimensionality, 2)
    l = np.linalg.cholesky(corr)
    expected = np.einsum("ijk,lk->ijl", reshaped, l.T)
    result = gen.generate(iterations=2, base_dimensionality=base_dimensionality, corr=corr)
    np.testing.assert_allclose(result, expected)


def test_generate_corr_shape_sobol() -> None:
    gen = SobolGenerator()
    corr = np.eye(3)
    out = gen.generate(iterations=4, base_dimensionality=2, corr=corr)
    assert out.shape == (4, 2, 3)
