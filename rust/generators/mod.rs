//! Sequence generator abstractions.

pub(crate) mod generators_py;
pub mod pseudo;
pub mod sobol;

use crate::generators::pseudo::PseudoGenerator;
use crate::generators::sobol::SobolGenerator;
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::PyErr;
use statrs::distribution::{ContinuousCDF, Normal};

/// A common interface for generators.
pub trait Generator {
    /// Number of dimensions generated per iteration.
    fn dimensions(&self) -> usize;
    /// Number of iterations to produce.
    fn iterations(&self) -> usize;
    /// Generate the underlying raw sequence as a 2-d array shaped `(iterations, dimensions)`.
    fn generate_raw(&self) -> Result<Array2<f64>, PyErr>;

    /// Generate the normalized sequence as a 2-d array shaped `(iterations, dimensions)`.
    ///
    /// By default this applies the inverse standard normal CDF to the raw uniform draws.
    fn generate(&self) -> Result<Array2<f64>, PyErr> {
        normalize(self.generate_raw()?)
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
    fn dimensions(&self) -> usize {
        match self {
            GeneratorKind::Sobol(generator) => generator.dimensions(),
            GeneratorKind::Pseudo(generator) => generator.dimensions(),
        }
    }

    fn iterations(&self) -> usize {
        match self {
            GeneratorKind::Sobol(generator) => generator.iterations(),
            GeneratorKind::Pseudo(generator) => generator.iterations(),
        }
    }

    fn generate_raw(&self) -> Result<Array2<f64>, PyErr> {
        match self {
            GeneratorKind::Sobol(generator) => generator.generate_raw(),
            GeneratorKind::Pseudo(generator) => generator.generate_raw(),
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
