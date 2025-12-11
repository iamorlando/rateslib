use crate::generators::pseudo::PseudoGenerator;
use crate::generators::sobol::SobolGenerator;
use crate::generators::{Generator as GeneratorTrait, GeneratorKind};
use ndarray::Array2;
use numpy::{PyArray2, PyArray3, PyReadonlyArray2};
use pyo3::prelude::*;

#[pyclass(subclass, module = "rateslib.rs")]
#[derive(Clone)]
pub(crate) struct Generator {
    pub(crate) inner: GeneratorKind,
}

#[pymethods]
impl Generator {
    /// Number of dimensions generated per iteration.
    /// The underlying generator family.
    #[getter]
    pub fn kind(&self) -> String {
        self.inner.name().to_string()
    }

    /// Generate the normalized sequence as a NumPy array shaped `(iterations, dimensions)`.
    pub fn generate_normal<'py>(
        &self,
        py: Python<'py>,
        iterations: usize,
        dimensions: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let array = self.inner.generate_normal(iterations, dimensions)?;
        Ok(PyArray2::from_owned_array(py, array))
    }

    /// Generate the raw (uniform) sequence as a NumPy array shaped `(iterations, dimensions)`.
    #[pyo3(name = "generate_raw")]
    pub fn generate_raw_py<'py>(
        &self,
        py: Python<'py>,
        iterations: usize,
        dimensions: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let array = self.inner.generate_raw(iterations, dimensions)?;
        Ok(PyArray2::from_owned_array(py, array))
    }

    /// Generate correlated normal variables shaped `(iterations, base_dimensionality, factors)`.
    #[pyo3(signature = (iterations, base_dimensionality, corr=None))]
    pub fn generate<'py>(
        &self,
        py: Python<'py>,
        iterations: usize,
        base_dimensionality: usize,
        corr: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let corr_array = corr
            .map(|c| c.as_array().to_owned())
            .unwrap_or_else(|| Array2::<f64>::eye(1));
        let array = self
            .inner
            .generate(iterations, base_dimensionality, &corr_array)?;
        Ok(PyArray3::from_owned_array(py, array))
    }

    /// Convenience: generate correlated normals and return shaped `(iterations, base_dimensionality, factors)`.
    #[pyo3(name = "generate_corr", signature = (iterations, base_dimensionality, corr=None))]
    pub fn generate_corr<'py>(
        &self,
        py: Python<'py>,
        iterations: usize,
        base_dimensionality: usize,
        corr: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let corr_array = corr
            .map(|c| c.as_array().to_owned())
            .unwrap_or_else(|| Array2::<f64>::eye(1));
        let array = self
            .inner
            .generate(iterations, base_dimensionality, &corr_array)?;
        Ok(PyArray3::from_owned_array(py, array))
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "<Generator kind={}>",
            self.inner.name(),
        ))
    }
}

#[pyclass(extends = Generator, module = "rateslib.rs", name = "SobolGenerator")]
pub(crate) struct SobolGeneratorPy;

#[pymethods]
impl SobolGeneratorPy {
    #[new]
    fn new() -> PyResult<(Self, Generator)> {
        let inner = GeneratorKind::Sobol(SobolGenerator);
        Ok((SobolGeneratorPy, Generator { inner }))
    }
}

#[pyclass(extends = Generator, module = "rateslib.rs", name = "PseudoGenerator")]
pub(crate) struct PseudoGeneratorPy;

#[pymethods]
impl PseudoGeneratorPy {
    #[new]
    #[pyo3(signature = (seed=None))]
    fn new(seed: Option<u64>) -> PyResult<(Self, Generator)> {
        let generator = match seed {
            Some(seed) => PseudoGenerator::with_seed(seed)?,
            None => PseudoGenerator::new()?,
        };
        Ok((
            PseudoGeneratorPy,
            Generator {
                inner: GeneratorKind::Pseudo(generator),
            },
        ))
    }
}
