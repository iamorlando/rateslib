use crate::dual::MathFuncs;
use crate::dual::Number;
use ndarray::Array2;
use num_traits::Pow;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Simulate discount factors for a one-factor OU short-rate model with AD support.
///
/// Returns, for each path and observation, a vector of `(date, df)` pairs starting
/// with the observation date/DF=1.0 followed by curve dates on or after the observation.
#[pyfunction]
pub fn ou_simulate(
    py: Python<'_>,
    times_grid: Vec<f64>,
    phi_grid: Vec<Number>,
    grid_dates: Vec<PyObject>,
    obs_idx: Vec<usize>,
    curve_idx: Vec<usize>,
    a: Number,
    sigma: Number,
    normals: PyReadonlyArray2<'_, f64>,
) -> PyResult<Vec<Vec<Vec<(PyObject, Number)>>>> {
    let times = times_grid;
    let n_grid = times.len();
    if n_grid == 0 {
        return Err(PyValueError::new_err("times_grid cannot be empty."));
    }
    if phi_grid.len() != n_grid {
        return Err(PyValueError::new_err(
            "phi_grid length must match times_grid length.",
        ));
    }

    let arr: Array2<f64> = normals.as_array().to_owned();
    let shape = arr.raw_dim();
    let n_paths = shape[0];
    if shape[1] != n_grid {
        return Err(PyValueError::new_err(format!(
            "normals second dimension must be {}, got {}",
            n_grid, shape[1]
        )));
    }

    // dt grid
    let mut dt = vec![0.0_f64; n_grid];
    dt[0] = times[0];
    for k in 1..n_grid {
        dt[k] = times[k] - times[k - 1];
    }

    // Build DF(0 -> t_k) for all paths and k
    let mut df0_paths: Vec<Vec<Number>> = vec![vec![Number::F64(0.0); n_grid]; n_paths];
    let two = Number::from(2.0);

    for path in 0..n_paths {
        // first step
        let dt0 = dt[0];
        let exp_a0 = (-&a * dt0).exp();
        let var_x0 =
            &sigma * &sigma * (Number::from(1.0) - exp_a0.pow(2.0)) / (&a * two.clone());
        let std_x0 = var_x0.pow(0.5);

        let z0 = arr[[path, 0]];
        let x0 = &std_x0 * z0;
        let r0 = x0.clone() + phi_grid[0].clone();

        let df0_0 = (-r0.clone() * dt0).exp();
        df0_paths[path][0] = df0_0;

        let mut x_prev = x0;
        let mut r_prev = r0;

        for k in 1..n_grid {
            let dt_k = dt[k];
            let exp_ak = (-&a * dt_k).exp();
            let var_x = &sigma * &sigma * (Number::from(1.0) - exp_ak.clone().pow(2.0))
                / (&a * two.clone());
            let std_x = var_x.pow(0.5);

            let z_k = arr[[path, k]];
            let x_k = x_prev * exp_ak + std_x * z_k;
            let r_k = x_k.clone() + phi_grid[k].clone();

            let df_prev = df0_paths[path][k - 1].clone();
            let df_k = df_prev * (-r_prev.clone() * dt_k).exp();
            df0_paths[path][k] = df_k;

            x_prev = x_k;
            r_prev = r_k;
        }
    }

    // Project onto observations and curve indices
    let mut out: Vec<Vec<Vec<(PyObject, Number)>>> = Vec::with_capacity(n_paths);
    for path in 0..n_paths {
        let mut obs_vec: Vec<Vec<(PyObject, Number)>> = Vec::with_capacity(obs_idx.len());
        for &i_obs in obs_idx.iter() {
            let df0_obs = df0_paths[path][i_obs].clone();
            let t_obs = times[i_obs];

            let mut curve_vals: Vec<(PyObject, Number)> = Vec::new();
            // obs date with DF=1.0
            curve_vals.push((grid_dates[i_obs].clone_ref(py), Number::from(1.0)));

            for &j_curve in curve_idx.iter() {
                if times[j_curve] < t_obs {
                    continue;
                }
                let df0_curve = df0_paths[path][j_curve].clone();
                let df_obs_curve = df0_curve / df0_obs.clone();
                curve_vals.push((grid_dates[j_curve].clone_ref(py), df_obs_curve));
            }

            obs_vec.push(curve_vals);
        }
        out.push(obs_vec);
    }

    Ok(out)
}
