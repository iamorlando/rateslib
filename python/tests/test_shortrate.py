from datetime import timedelta
import pytest
import numpy as np

from rateslib import (
    dt,
    Curve,
    Dual,
    HullWhite1FModel,
    HullWhite1FParams,
    VasicekModel,
    VasicekParams,
)
from rateslib.models.shortrate.single_factor import bachelier_call, black_call

valuation_date = dt(2022, 3, 1)


@pytest.fixture
def curve():
    return Curve(
        nodes={
            dt(2022, 3, 1): 1.00,
            dt(2022, 3, 31): 0.99,
        },
        interpolation="linear",
        id="v",
        convention="Act360",
        ad=1,
    )


def test_bachelier_accepts_dual() -> None:
    x = Dual(0.01, ["x"], [])
    out = bachelier_call(x, 0.01, 0.01, 1.0)
    assert isinstance(out, Dual)


def test_black_accepts_dual() -> None:
    x = Dual(0.02, ["x"], [])
    out = black_call(x, 0.01, 0.01, 1.0)
    assert isinstance(out, Dual)


class vasicekSimulationTests:
    def test_vasicek_simulation_shape_and_dual(self, curve) -> None:
        model = VasicekModel()
        params = VasicekParams(a=Dual(0.1, ["a"], []), sigma=0.01)

        curve_dates = np.array(list(curve.nodes.keys), dtype=object)
        grid_dates = np.array(
            [
                valuation_date + timedelta(days=90),
                valuation_date + timedelta(days=180),
                valuation_date + timedelta(days=365),
            ],
            dtype=object,
        )
        normals = np.zeros((2, len(grid_dates)))

        df_paths = model.simulate(
            valuation_date=valuation_date,
            curve_dates=curve_dates,
            grid_dates=grid_dates,
            base_curve=curve,
            params=params,
            normals=normals,
        )

        assert df_paths.shape == (2, len(grid_dates))
        assert isinstance(df_paths[0, 0], Dual)


def test_hw_convexity_adjust() -> None:
    model = HullWhite1FModel()
    params = HullWhite1FParams(a=0.1, sigma=0.01)
    times = np.array([0.0, 1.0, 2.0])
    adj = model.convexity_adjust(times, params)
    assert adj.shape == (3,)
    assert np.all(adj >= 0.0)
