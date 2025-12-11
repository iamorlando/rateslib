use crate::generators::Generator;
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::PyErr;
use sobol::params::JoeKuoD6;
use sobol::Sobol;

/// Sobol quasi-random sequence generator.
#[derive(Clone, Debug, PartialEq)]
pub struct SobolGenerator;

impl Generator for SobolGenerator {
    fn generate_raw(&self, iterations: usize, dimensions: usize) -> Result<Array2<f64>, PyErr> {
        if dimensions == 0 {
            return Err(PyValueError::new_err(
                "`dimensions` must be at least 1 for a Sobol generator.",
            ));
        }
        if iterations == 0 {
            return Err(PyValueError::new_err(
                "`iterations` must be at least 1 for a Sobol generator.",
            ));
        }
        let params = JoeKuoD6::extended();
        let seq = Sobol::<f64>::new(dimensions, &params);
        // Skip the initial all-zero row to avoid infinities after inverse CDF.
        let data: Vec<f64> = seq
            .skip(1)
            .take(iterations)
            .flat_map(|row| row.into_iter())
            .collect();

        Array2::from_shape_vec((iterations, dimensions), data)
            .map_err(|err| PyValueError::new_err(err.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_inputs() {
        let generator = SobolGenerator;
        assert!(generator.generate_raw(1, 0).is_err());
        assert!(generator.generate_raw(0, 2).is_err());
    }

    #[test]
    fn generates_expected_shape_and_values() {
        let generator = SobolGenerator;
        let raw = generator.generate_raw(4, 2).unwrap();
        assert_eq!(raw.shape(), &[4, 2]);

        let params = JoeKuoD6::extended();
        let reference = Sobol::<f64>::new(2, &params);
        let expected: Vec<f64> = reference
            .skip(1)
            .take(4)
            .flat_map(|row| row.into_iter())
            .collect();
        assert_eq!(raw.as_slice().unwrap(), expected.as_slice());
    }
}
