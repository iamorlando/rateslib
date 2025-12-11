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
    seed: u64,
}

impl PseudoGenerator {
    pub fn new() -> Result<Self, PyErr> {
        Self::with_seed(DEFAULT_SEED)
    }

    pub fn with_seed(seed: u64) -> Result<Self, PyErr> {
        Ok(Self { seed })
    }
}

impl Generator for PseudoGenerator {
    fn generate_raw(&self, iterations: usize, dimensions: usize) -> Result<Array2<f64>, PyErr> {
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
        let mut rng = StdRng::seed_from_u64(self.seed);
        let uniform = Uniform::new(0.0, 1.0);
        let mut data: Vec<f64> = Vec::with_capacity(dimensions * iterations);

        for _ in 0..iterations {
            data.extend((0..dimensions).map(|_| uniform.sample(&mut rng)));
        }

        Array2::from_shape_vec((iterations, dimensions), data)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs() {
        let generator = PseudoGenerator::new().unwrap();
        assert!(generator.generate_raw(1, 0).is_err());
        assert!(generator.generate_raw(0, 1).is_err());
    }

    #[test]
    fn generates_expected_shape_and_range() {
        let generator = PseudoGenerator::with_seed(7).unwrap();
        let result = generator.generate_raw(4, 3).unwrap();
        assert_eq!(result.shape(), &[4, 3]);
        assert!(result.iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn deterministic_from_seed() {
        let g1 = PseudoGenerator::with_seed(99).unwrap();
        let g2 = PseudoGenerator::with_seed(99).unwrap();
        assert_eq!(
            g1.generate_raw(3, 2).unwrap().as_slice().unwrap(),
            g2.generate_raw(3, 2).unwrap().as_slice().unwrap()
        );
    }
}
