use crate::generators::pseudo::PseudoGenerator;
use crate::generators::sobol::SobolGenerator;
use crate::generators::{Generator as GeneratorTrait, GeneratorKind};
use numpy::PyArray2;
use pyo3::prelude::*;

#[pyclass(subclass, module = "rateslib.rs")]
#[derive(Clone)]
pub(crate) struct Generator {
    pub(crate) inner: GeneratorKind,
}

#[pymethods]
impl Generator {
    /// Number of dimensions generated per iteration.
    #[getter]
    pub fn dimensions(&self) -> usize {
        self.inner.dimensions()
    }

    /// Number of iterations to generate.
    #[getter]
    pub fn iterations(&self) -> usize {
        self.inner.iterations()
    }

    /// The underlying generator family.
    #[getter]
    pub fn kind(&self) -> String {
        self.inner.name().to_string()
    }

    /// Generate the full sequence as a NumPy array shaped `(iterations, dimensions)`.
    pub fn generate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let array = self.inner.generate()?;
        Ok(PyArray2::from_owned_array(py, array))
    }

    /// Generate the raw (uniform) sequence as a NumPy array shaped `(iterations, dimensions)`.
    #[pyo3(name = "generate_raw")]
    pub fn generate_raw_py<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let array = self.inner.generate_raw()?;
        Ok(PyArray2::from_owned_array(py, array))
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "<Generator kind={}, dimensions={}, iterations={}>",
            self.inner.name(),
            self.inner.dimensions(),
            self.inner.iterations(),
        ))
    }
}

#[pyclass(extends = Generator, module = "rateslib.rs", name = "SobolGenerator")]
pub(crate) struct SobolGeneratorPy;

#[pymethods]
impl SobolGeneratorPy {
    #[new]
    #[pyo3(signature = (dimensions, iterations))]
    fn new(dimensions: usize, iterations: usize) -> PyResult<(Self, Generator)> {
        let inner = GeneratorKind::Sobol(SobolGenerator::new(dimensions, iterations)?);
        Ok((SobolGeneratorPy, Generator { inner }))
    }
}

#[pyclass(extends = Generator, module = "rateslib.rs", name = "PseudoGenerator")]
pub(crate) struct PseudoGeneratorPy;

#[pymethods]
impl PseudoGeneratorPy {
    #[new]
    #[pyo3(signature = (dimensions, iterations, seed=None))]
    fn new(
        dimensions: usize,
        iterations: usize,
        seed: Option<u64>,
    ) -> PyResult<(Self, Generator)> {
        let generator = match seed {
            Some(seed) => PseudoGenerator::with_seed(dimensions, iterations, seed)?,
            None => PseudoGenerator::new(dimensions, iterations)?,
        };
        Ok((
            PseudoGeneratorPy,
            Generator {
                inner: GeneratorKind::Pseudo(generator),
            },
        ))
    }
}
