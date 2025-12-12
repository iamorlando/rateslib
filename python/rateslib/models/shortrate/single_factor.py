from __future__ import annotations

from dataclasses import dataclass
from math import erf, pi, sqrt
from typing import Iterable, Sequence, Union

import numpy as np

from rateslib.curves import Curve
from rateslib.dual import Dual, Dual2, Variable
from rateslib.dual.utils import dual_exp, dual_log, dual_norm_cdf, dual_norm_pdf
from rateslib.scheduling import dcf

DualTypes = Union[float, Dual, Dual2, Variable]

# ---------- small helpers ----------


def _norm_cdf(x: DualTypes) -> DualTypes:
    return dual_norm_cdf(x)


def _norm_pdf(x: DualTypes) -> DualTypes:
    return dual_norm_pdf(x)


def bachelier_call(F: DualTypes, K: DualTypes, sigma: DualTypes, tau: float) -> DualTypes:
    """
    Normal/Bachelier call on a forward.

    F, K: forward and strike
    sigma: normal vol (per sqrt-year)
    tau: time to expiry (years)
    """
    if tau <= 0.0 or sigma <= 0.0:
        return max(F - K, 0.0)
    vol_sqrt_t = sigma * sqrt(tau)
    d = (F - K) / vol_sqrt_t
    return (F - K) * _norm_cdf(d) + vol_sqrt_t * _norm_pdf(d)


def black_call(F: DualTypes, K: DualTypes, sigma: DualTypes, tau: float) -> DualTypes:
    """
    Lognormal (Black) call on a forward.
    """
    if tau <= 0.0 or sigma <= 0.0:
        return max(F - K, 0.0)
    if F <= 0.0 or K <= 0.0:
        # if something pathological happens, fallback to intrinsic
        return max(F - K, 0.0)

    vol_sqrt_t = sigma * sqrt(tau)
    d1 = (dual_log(F / K) + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return F * _norm_cdf(d1) - K * _norm_cdf(d2)


# ---------- model params + terms ----------


@dataclass
class BlackKarasinskiParams:
    a: DualTypes  # mean reversion
    sigma: DualTypes  # vol of log rate (or OU state)


@dataclass
class HullWhite1FParams:
    a: DualTypes  # mean reversion
    sigma: DualTypes  # short-rate volatility


@dataclass
class VasicekParams:
    a: DualTypes  # mean reversion
    sigma: DualTypes  # short-rate volatility


@dataclass
class CapletTerms:
    """
    TODO PLACE HOLDER, TO BE REPLACED WITH PROPPER CAPLET INSTRUMENT
    Simple caplet spec: one accrual period [start, end].

    - start: reset date
    - end: payment date
    - accrual: year fraction of [start, end] (if <=0 we compute from dates)
    - strike: strike rate
    - notional: notional
    """

    start: object
    end: object
    accrual: float
    strike: DualTypes
    notional: DualTypes = 1.0


# ---------- base OU model ----------


class OneFactorOUModel:
    """
    Base for 1-factor OU-driven short-rate models.

    Subclasses must implement:
      - build_phi_curve(...)
      - short_rate_from_state(x_slice, phi_slice) -> r_slice
      - price_caplet(valuation_date, base_curve, params, terms) -> float
    """

    @staticmethod
    def dates_to_times(dates, valuation_date):
        """Year-fractions from valuation_date with Act365f."""
        return np.asarray([dcf(valuation_date, d, "Act365f") for d in dates], dtype=float)

    # ---- curve helpers shared by all models ----

    def _build_forward_on_curve(
        self,
        curve_dates,
        base_curve: Curve,
        valuation_date,
    ):
        """
        Generic: build times and instantaneous forward f(0, t) from P(0, T).
        Shared by models that work with f(0,t) directly.
        """
        curve_dates = np.array(curve_dates, dtype=object)

        # τ_i from valuation_date to each curve node
        times_curve = self.dates_to_times(curve_dates, valuation_date)

        # P(0, T_i) from the base curve, preserve AD
        P0 = [base_curve[d] for d in curve_dates]
        logP = [dual_log(p) for p in P0]

        f0: list[DualTypes] = []
        dt_ = np.diff(times_curve)
        for i in range(len(dt_)):
            f0.append(-(logP[i + 1] - logP[i]) / dt_[i])
        # flat extrapolation
        f0.append(f0[-1])

        return times_curve, np.array(f0, dtype=object)

    def build_phi_curve(
        self,
        curve_dates,
        base_curve: Curve,
        valuation_date,
        params,
    ):
        """
        To be implemented by subclasses (affine vs lognormal).
        Must return (times_curve, phi_curve).
        """
        raise NotImplementedError

    def short_rate_from_state(self, x_k: np.ndarray, phi_k: float) -> np.ndarray:
        raise NotImplementedError

    # ---- common caplet plumbing (dates, forwards, etc.) ----

    def _caplet_forward_bits(
        self,
        valuation_date,
        base_curve: Curve,
        terms: CapletTerms,
    ):
        """
        Compute common ingredients for a caplet:
          T0, T1, alpha, P0T0, P0T1, F, K, N
        No model parameters involved.
        """
        start = terms.start
        end = terms.end
        K = terms.strike
        N = terms.notional

        # year fractions
        T0 = dcf(valuation_date, start, "Act365f")
        T1 = dcf(valuation_date, end, "Act365f")

        # accrual factor
        alpha = terms.accrual
        if alpha <= 0.0:
            alpha = dcf(start, end, "Act365f")

        # discount factors and forward
        P0T0 = base_curve[start].real
        P0T1 = base_curve[end].real
        F = (P0T0 / P0T1 - 1.0) / alpha

        return T0, T1, alpha, P0T0, P0T1, F, K, N

    def _ou_variance(self, T: float, params) -> float:
        """
        Variance of OU state x_T given parameters with (a, sigma).
        Used for all models since x is OU in all of them.
        """
        a = getattr(params, "a")
        sigma = getattr(params, "sigma")
        if a <= 0.0:
            raise ValueError("Mean reversion 'a' must be > 0.")
        return sigma**2 * (1.0 - dual_exp(-2.0 * a * T)) / (2.0 * a)

    def price_caplet(
        self,
        valuation_date,
        base_curve: Curve,
        params,
        terms: CapletTerms,
    ) -> float:
        """
        Closed-form caplet price for this model.
        To be implemented by subclasses.
        """
        raise NotImplementedError

    # ---- simulation (unchanged behavior) ----

    # ---- simulation (new behavior: returns [path, obs, curve]) ----

    def simulate(
        self,
        valuation_date,
        obs_dates,  # NEW: observation dates
        curve_dates,  # curve nodes / maturities
        base_curve: Curve,
        params,
        normals: np.ndarray,  # shape (n_paths, N_grid) where N_grid = len(grid_dates)
        return_underlying_points: bool = False,
    ) -> np.ndarray:
        """
        Shared OU engine.

        Inputs:
          - valuation_date
          - obs_dates: simulation timesteps (exercise / observation dates)
          - curve_dates: curve nodes / maturities

        Returns:
          ndarray of shape (n_paths, n_obs, variable_len) with Curve objects by default,
          or `(date, df)` tuples if `return_underlying_points` is True. For each
          observation the first entry is `(obs_date, 1.0)` followed by curve dates on or
          after the observation date.
        """
        from rateslib import rs

        a = getattr(params, "a")
        sigma = getattr(params, "sigma")
        if a <= 0.0:
            raise ValueError("Mean reversion 'a' must be > 0.")

        # ---- clean and sort dates ----
        obs_dates = sorted(d for d in obs_dates if d > valuation_date)
        curve_dates = sorted(set(curve_dates))

        obs_dates = np.array(obs_dates, dtype=object)
        curve_dates = np.array(curve_dates, dtype=object)

        # internal calendar for OU + DF(0->t): union grid
        grid_dates = sorted(set(obs_dates) | set(curve_dates))
        grid_dates = np.array(grid_dates, dtype=object)
        N_grid = len(grid_dates)
        if N_grid == 0:
            raise ValueError("No grid dates after cleaning obs_dates / curve_dates.")

        # map date -> index on grid
        date_to_idx = {d: i for i, d in enumerate(grid_dates)}

        # time grid from valuation date
        times_grid = self.dates_to_times(grid_dates, valuation_date)

        # φ on curve, then interpolate to grid_dates
        times_curve, phi_curve = self.build_phi_curve(
            curve_dates=curve_dates,
            base_curve=base_curve,
            valuation_date=valuation_date,
            params=params,
        )
        phi_grid = self._interp_dual(times_grid, times_curve, phi_curve)

        # ---- normals ----
        Z = np.asarray(normals, float)
        n_paths = Z.shape[0]
        if Z.shape != (n_paths, N_grid):
            raise ValueError(f"normals must have shape (n_paths, {N_grid}), got {Z.shape}")

        # ---- call Rust: DF(obs -> curve>=obs) already filtered ----
        obs_idx = [date_to_idx[d] for d in obs_dates]
        curve_idx = [date_to_idx[d] for d in curve_dates]
        df_paths = rs.ou_simulate(
            times_grid.tolist(),
            phi_grid.tolist(),
            grid_dates.tolist(),
            obs_idx,
            curve_idx,
            a,
            sigma,
            Z,
            None,
            return_underlying_points,
        )
        return np.array(df_paths, dtype=object)

    @staticmethod
    def _interp_dual(
        x: Sequence[float], xp: Sequence[float], fp: Sequence[DualTypes]
    ) -> np.ndarray:
        """
        Simple linear interpolation that preserves Dual/Dual2/Variable types.
        """
        x = np.asarray(x, float)
        xp = np.asarray(xp, float)
        fp = np.asarray(fp, dtype=object)
        out = np.empty_like(x, dtype=object)
        for idx, val in enumerate(x):
            if val <= xp[0]:
                out[idx] = fp[0]
            elif val >= xp[-1]:
                out[idx] = fp[-1]
            else:
                j = np.searchsorted(xp, val) - 1
                x0, x1 = xp[j], xp[j + 1]
                y0, y1 = fp[j], fp[j + 1]
                w = (val - x0) / (x1 - x0)
                out[idx] = y0 + (y1 - y0) * w
        return out


# ---------- affine short-rate branch: r_t = x_t + φ(t) ----------


class AffineShortRateModel(OneFactorOUModel):
    """
    Branch for models with additive short rate: r_t = x_t + φ(t).
    """

    def convexity_adjust(self, times_curve: np.ndarray, params) -> np.ndarray:
        raise NotImplementedError

    def build_phi_curve(
        self,
        curve_dates,
        base_curve: Curve,
        valuation_date,  # TODO Redundant, remove and use first element of base_curve.nodes.keys
        params,
    ):
        """
        Build φ(t) on curve nodes via f(0,t) + model-specific convexity term.
        """
        times_curve, f0 = self._build_forward_on_curve(
            curve_dates=curve_dates,
            base_curve=base_curve,
            valuation_date=valuation_date,
        )

        adj = self.convexity_adjust(times_curve, params)
        phi_curve = f0 + adj
        return times_curve, phi_curve

    def short_rate_from_state(self, x_k: np.ndarray, phi_k: float) -> np.ndarray:
        # additive short rate
        return x_k + phi_k

    def price_caplet(
        self,
        valuation_date,
        base_curve: Curve,
        params,
        terms: CapletTerms,
    ) -> float:
        """
        Affine models (Vasicek, HW1F) caplet via Bachelier, using OU variance.
        """
        # shared plumbing
        T0, T1, alpha, P0T0, P0T1, F, K, N = self._caplet_forward_bits(
            valuation_date, base_curve, terms
        )

        # OU variance at reset
        var_x_T0 = self._ou_variance(T0, params)

        # treat forward ~ short rate at reset:
        # Var[r(T0)] ≈ Var[x(T0)] so sigma_N^2 * T0 = var_x_T0
        sigma_N = np.sqrt(var_x_T0 / max(T0, 1e-12))

        # Bachelier call on forward
        call_F = bachelier_call(F, K, sigma_N, T0)

        # discount and scale
        price = P0T1 * alpha * N * call_F
        return float(price)


# ---------- exponential short-rate branch: r_t = exp(x_t + φ(t)) ----------


class ExponentialShortRateModel(OneFactorOUModel):
    """
    Branch for models with lognormal short rate: r_t = exp(x_t + φ(t)).
    """

    def short_rate_from_state(self, x_k: np.ndarray, phi_k: float) -> np.ndarray:
        return dual_exp(x_k + phi_k)

    # build_phi_curve left abstract (BK implements it)


# ---------- Vasicek ----------


class VasicekModel(AffineShortRateModel):
    def convexity_adjust(self, times_curve: np.ndarray, params: VasicekParams) -> np.ndarray:
        a = params.a
        sigma = params.sigma
        # same functional form as HW1F; Vasicek is time-homogeneous case
        exp_term = np.array([dual_exp(-a * t) for t in times_curve], dtype=object)
        return 0.5 * (sigma / a) ** 2 * (1.0 - exp_term) ** 2


# ---------- Hull–White 1F ----------


class HullWhite1FModel(AffineShortRateModel):
    def convexity_adjust(self, times_curve: np.ndarray, params: HullWhite1FParams) -> np.ndarray:
        a = params.a
        sigma = params.sigma
        # same as your previous φ-formula’s extra term
        exp_term = np.array([dual_exp(-a * t) for t in times_curve], dtype=object)
        return 0.5 * (sigma / a) ** 2 * (1.0 - exp_term) ** 2


# ---------- Black–Karasinski ----------


class BlackKarasinskiModel(ExponentialShortRateModel):
    def build_phi_curve(
        self,
        curve_dates,
        base_curve: Curve,
        valuation_date,
        params: BlackKarasinskiParams,
    ):
        """
        BK: short rate is lognormal, r_t = exp(x_t + φ(t)).

        We choose φ(t) so that E[r_t] ~= f(0,t), where f(0,t) is the
        instantaneous forward from the initial curve.

        For x_t ~ N(0, v(t)) we have:
            E[r_t] = exp(φ(t) + 0.5 v(t))

        So set:
            φ(t) = log(f(0,t)) - 0.5 v(t)

        with v(t) the OU variance of x_t.
        """
        a = params.a
        sigma = params.sigma
        if a <= 0.0:
            raise ValueError("Mean reversion 'a' must be > 0.")

        # instantaneous forwards
        times_curve, f0 = self._build_forward_on_curve(
            curve_dates=curve_dates,
            base_curve=base_curve,
            valuation_date=valuation_date,
        )

        # OU variance of x_t at each time
        exp_term = np.array([dual_exp(-2.0 * a * t) for t in times_curve], dtype=object)
        v = sigma**2 * (1.0 - exp_term) / (2.0 * a)

        # clamp forwards to avoid log of non-positive
        f_clamped = np.array([val if val > 1e-12 else 1e-12 for val in f0], dtype=object)

        phi_curve = np.array(
            [dual_log(val) - 0.5 * v_i for val, v_i in zip(f_clamped, v)], dtype=object
        )
        return times_curve, phi_curve

    def price_caplet(
        self,
        valuation_date,
        base_curve: Curve,
        params: BlackKarasinskiParams,
        terms: CapletTerms,
    ) -> float:
        """
        BK caplet using a Black/lognormal approximation, driven by OU variance of log rate.
        """
        # shared plumbing
        T0, T1, alpha, P0T0, P0T1, F, K, N = self._caplet_forward_bits(
            valuation_date, base_curve, terms
        )

        # variance of log short rate at T0 (x_T0)
        var_x_T0 = self._ou_variance(T0, params)

        # Var[ln r(T0)] ~ var_x_T0 ≈ sigma_LN^2 * T0  => sigma_LN = sqrt(var_x_T0 / T0)
        sigma_LN = np.sqrt(var_x_T0 / max(T0, 1e-12))

        # Black call on forward
        call_F = black_call(F, K, sigma_LN, T0)

        # discount to t=0 and scale
        price = P0T1 * alpha * N * call_F
        return float(price)
