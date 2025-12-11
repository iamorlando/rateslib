//! Sequence generator abstractions.

pub(crate) mod generators_py;
pub mod pseudo;
pub mod sobol;

use crate::generators::pseudo::PseudoGenerator;
use crate::generators::sobol::SobolGenerator;
use ndarray::{Array2, Array3, Axis};
use pyo3::exceptions::PyValueError;
use pyo3::PyErr;
use statrs::distribution::{ContinuousCDF, Normal};

/// A common interface for generators.
pub trait Generator {
    /// Generate the underlying raw sequence as a 2-d array shaped `(iterations, dimensions)`.
    fn generate_raw(&self, iterations: usize, dimensions: usize) -> Result<Array2<f64>, PyErr>;

    /// Generate the normalized sequence as a 2-d array shaped `(iterations, dimensions)`.
    ///
    /// By default this applies the inverse standard normal CDF to the raw uniform draws.
    fn generate_normal(&self, iterations: usize, dimensions: usize) -> Result<Array2<f64>, PyErr> {
        normalize(self.generate_raw(iterations, dimensions)?)
    }

    /// Generate correlated normal variables shaped `(iterations, base_dimensionality, factors)`.
    fn generate(
        &self,
        iterations: usize,
        base_dimensionality: usize,
        corr: &Array2<f64>,
    ) -> Result<Array3<f64>, PyErr> {
        correlate(
            self.generate_normal(iterations, base_dimensionality * corr.nrows())?,
            base_dimensionality,
            corr,
        )
    }
}

#[derive(Clone)]
pub(crate) enum GeneratorKind {
    Sobol(SobolGenerator),
    Pseudo(PseudoGenerator),
}

impl GeneratorKind {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            GeneratorKind::Sobol(_) => "sobol",
            GeneratorKind::Pseudo(_) => "pseudo",
        }
    }
}

impl Generator for GeneratorKind {
    fn generate_raw(&self, iterations: usize, dimensions: usize) -> Result<Array2<f64>, PyErr> {
        match self {
            GeneratorKind::Sobol(generator) => generator.generate_raw(iterations, dimensions),
            GeneratorKind::Pseudo(generator) => generator.generate_raw(iterations, dimensions),
        }
    }
}

pub(crate) fn normalize(mut raw: Array2<f64>) -> Result<Array2<f64>, PyErr> {
    let normal = Normal::new(0.0, 1.0).map_err(|err| PyValueError::new_err(err.to_string()))?;
    // Clamp away from 0/1 to avoid infinities when applying inverse CDF.
    let eps = 1e-15_f64;
    for v in raw.iter_mut() {
        let clipped = v.clamp(eps, 1.0 - eps);
        *v = normal.inverse_cdf(clipped);
    }
    Ok(raw)
}

pub(crate) fn correlate(
    normals: Array2<f64>,
    base_dimensionality: usize,
    corr: &Array2<f64>,
) -> Result<Array3<f64>, PyErr> {
    let factors = corr.nrows();
    if factors == 0 || corr.ncols() != factors {
        return Err(PyValueError::new_err(
            "Correlation matrix must be square and non-empty.",
        ));
    }
    if normals.ncols() != base_dimensionality * factors {
        return Err(PyValueError::new_err(
            "Input normals shape does not match base_dimensionality * factors.",
        ));
    }

    let l = cholesky_lower(corr)?;
    let rows = normals.nrows();
    let mut reshaped = normals
        .into_shape_with_order((rows, base_dimensionality, factors))
        .map_err(|err| PyValueError::new_err(err.to_string()))?;

    for mut path in reshaped.axis_iter_mut(Axis(0)) {
        for mut step in path.axis_iter_mut(Axis(0)) {
            let src = step.to_owned();
            // target = src * L (lower Cholesky) to impose correlations
            let transformed = src.dot(&l);
            step.assign(&transformed);
        }
    }

    Ok(reshaped)
}

fn cholesky_lower(a: &Array2<f64>) -> Result<Array2<f64>, PyErr> {
    let n = a.nrows();
    let mut l = Array2::<f64>::zeros((n, n));

    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[[i, j]];
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                if sum <= 0.0 {
                    return Err(PyValueError::new_err(
                        "Correlation matrix is not positive definite.",
                    ));
                }
                l[[i, j]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }

    Ok(l)
}
