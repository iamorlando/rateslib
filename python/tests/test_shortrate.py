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
            valuation_date: 1.00,
            valuation_date + timedelta(days=30): 0.995,
            valuation_date + timedelta(days=60): 0.99,
            valuation_date + timedelta(days=120): 0.98,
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


class TestVasicekSimulation:
    def test_vasicek_simulation_shape_and_dual(self, curve) -> None:
        model = VasicekModel()
        params = VasicekParams(a=Dual(0.1, ["a"], []), sigma=0.01)

        curve_dates = np.array(curve.nodes.keys, dtype=object)
        obs_dates = np.array(
            [
                valuation_date + timedelta(days=60),
                valuation_date + timedelta(days=120),
            ],
            dtype=object,
        )

        # union of obs + curve has 4 dates; normals must match that grid length
        normals = np.zeros((2, len(curve_dates)))

        df_paths = model.simulate(
            valuation_date=valuation_date,
            obs_dates=obs_dates,
            curve_dates=curve_dates,
            base_curve=curve,
            params=params,
            normals=normals,
        )

        assert df_paths.shape == (2, len(obs_dates))
        first_obs = df_paths[0, 0]
        # first entry is (obs_date, 1.0)
        assert first_obs[0][0] == obs_dates[0]
        assert float(first_obs[0][1]) == 1.0
        assert len(first_obs) == 3
        assert all(d >= obs_dates[0] for d, _ in first_obs)
        # subsequent entries are curve nodes on/after the obs date with Dual outputs
        assert all(isinstance(df_val[1], Dual) or isinstance(df_val[1], float) for df_val in first_obs)


def test_hw_convexity_adjust() -> None:
    model = HullWhite1FModel()
    params = HullWhite1FParams(a=0.1, sigma=0.01)
    times = np.array([0.0, 1.0, 2.0])
    adj = model.convexity_adjust(times, params)
    assert adj.shape == (3,)
    assert np.all(adj >= 0.0)
