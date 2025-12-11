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
    gen = SobolGenerator(dimensions=2, iterations=5)
    raw = gen.generate_raw()

    assert isinstance(raw, np.ndarray)
    assert raw.shape == (5, 2)
    assert raw.dtype == np.float64
    assert gen.kind == "sobol"
    assert gen.dimensions == 2
    assert gen.iterations == 5
    assert isinstance(gen, Generator)
    assert np.all(raw >= 0.0)
    assert np.all(raw < 1.0)


def test_sobol_generate_reproducible() -> None:
    gen = SobolGenerator(dimensions=3, iterations=4)

    first = gen.generate_raw()
    second = gen.generate_raw()

    np.testing.assert_allclose(first, second)


def test_sobol_generate_normalizes_raw() -> None:
    gen = SobolGenerator(dimensions=3, iterations=4)
    raw = gen.generate_raw()
    normalized = gen.generate()

    np.testing.assert_allclose(normalized, _inv_norm(raw))


@pytest.mark.parametrize(
    ("dimensions", "iterations"),
    [(0, 5), (3, 0)],
)
def test_sobol_invalid_inputs(dimensions: int, iterations: int) -> None:
    with pytest.raises(ValueError):
        SobolGenerator(dimensions=dimensions, iterations=iterations)


def test_pseudo_raw_shape_and_kind() -> None:
    gen = PseudoGenerator(dimensions=3, iterations=4)
    data = gen.generate_raw()

    assert data.shape == (4, 3)
    assert gen.kind == "pseudo"
    assert isinstance(gen, Generator)
    assert np.all(data >= 0.0)
    assert np.all(data < 1.0)


def test_pseudo_reproducible_with_seed() -> None:
    gen = PseudoGenerator(dimensions=2, iterations=3, seed=99)
    np.testing.assert_allclose(gen.generate_raw(), gen.generate_raw())


def test_pseudo_generate_normalizes_raw() -> None:
    gen = PseudoGenerator(dimensions=2, iterations=3, seed=123)
    raw = gen.generate_raw()
    normed = gen.generate()
    np.testing.assert_allclose(normed, _inv_norm(raw))


@pytest.mark.parametrize(
    ("dimensions", "iterations"),
    [(0, 1), (2, 0)],
)
def test_pseudo_invalid_inputs(dimensions: int, iterations: int) -> None:
    with pytest.raises(ValueError):
        PseudoGenerator(dimensions=dimensions, iterations=iterations)
