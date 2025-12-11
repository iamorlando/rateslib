use crate::generators::Generator;
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::PyErr;
use rand::distributions::{Distribution, Uniform};
use rand::rngs::StdRng;
use rand::SeedableRng;

const DEFAULT_SEED: u64 = 42;

/// Pseudo-random generator producing values in ``[0, 1)`` using a deterministic seed.
#[derive(Clone, Debug, PartialEq)]
pub struct PseudoGenerator {
    dimensions: usize,
    iterations: usize,
    seed: u64,
}

impl PseudoGenerator {
    pub fn new(dimensions: usize, iterations: usize) -> Result<Self, PyErr> {
        Self::with_seed(dimensions, iterations, DEFAULT_SEED)
    }

    pub fn with_seed(dimensions: usize, iterations: usize, seed: u64) -> Result<Self, PyErr> {
        if dimensions == 0 {
            return Err(PyValueError::new_err(
                "`dimensions` must be at least 1 for a generator.",
            ));
        }
        if iterations == 0 {
            return Err(PyValueError::new_err(
                "`iterations` must be at least 1 for a generator.",
            ));
        }
        Ok(Self {
            dimensions,
            iterations,
            seed,
        })
    }
}

impl Generator for PseudoGenerator {
    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn iterations(&self) -> usize {
        self.iterations
    }

    fn generate_raw(&self) -> Result<Array2<f64>, PyErr> {
        let mut rng = StdRng::seed_from_u64(self.seed);
        let uniform = Uniform::new(0.0, 1.0);
        let mut data: Vec<f64> = Vec::with_capacity(self.dimensions * self.iterations);

        for _ in 0..self.iterations {
            data.extend((0..self.dimensions).map(|_| uniform.sample(&mut rng)));
        }

        Array2::from_shape_vec((self.iterations, self.dimensions), data)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs() {
        assert!(PseudoGenerator::new(0, 1).is_err());
        assert!(PseudoGenerator::new(1, 0).is_err());
    }

    #[test]
    fn generates_expected_shape_and_range() {
        let generator = PseudoGenerator::with_seed(3, 4, 7).unwrap();
        let result = generator.generate_raw().unwrap();
        assert_eq!(result.shape(), &[4, 3]);
        assert!(result.iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn deterministic_from_seed() {
        let g1 = PseudoGenerator::with_seed(2, 3, 99).unwrap();
        let g2 = PseudoGenerator::with_seed(2, 3, 99).unwrap();
        assert_eq!(
            g1.generate_raw().unwrap().as_slice().unwrap(),
            g2.generate_raw().unwrap().as_slice().unwrap()
        );
    }
}
