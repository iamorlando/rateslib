use rateslib::generators::sobol::SobolGenerator;
use rateslib::generators::pseudo::PseudoGenerator;
use rateslib::generators::normalize;
use sobol::params::JoeKuoD6;
use sobol::Sobol;

#[test]
fn sobol_sequence_matches_reference() {
    let generator = SobolGenerator::new(3, 6).unwrap();
    let output = generator.generate_raw().unwrap();
    assert_eq!(output.shape(), &[6, 3]);

    let params = JoeKuoD6::extended();
    let reference = Sobol::<f64>::new(3, &params);
    let expected: Vec<f64> = reference
        .skip(1)
        .take(6)
        .flat_map(|row| row.into_iter())
        .collect();
    assert_eq!(output.as_slice().unwrap(), expected.as_slice());
}

#[test]
fn sobol_errors_on_zero_iterations() {
    assert!(SobolGenerator::new(3, 0).is_err());
}

#[test]
fn sobol_errors_on_zero_dimensions() {
    assert!(SobolGenerator::new(0, 3).is_err());
}

#[test]
fn sobol_generate_is_normalized_raw() {
    let generator = SobolGenerator::new(2, 3).unwrap();
    let raw = generator.generate_raw().unwrap();
    let normalized = generator.generate().unwrap();
    let expected = normalize(raw).unwrap();
    assert_eq!(normalized.as_slice().unwrap(), expected.as_slice().unwrap());
}

#[test]
fn pseudo_sequence_deterministic_with_seed() {
    let g1 = PseudoGenerator::with_seed(2, 3, 123).unwrap();
    let g2 = PseudoGenerator::with_seed(2, 3, 123).unwrap();
    assert_eq!(g1.generate_raw().unwrap().as_slice().unwrap(), g2.generate_raw().unwrap().as_slice().unwrap());
}

#[test]
fn pseudo_sequence_shapes_and_range() {
    let generator = PseudoGenerator::new(4, 2).unwrap();
    let result = generator.generate_raw().unwrap();
    assert_eq!(result.shape(), &[2, 4]);
    assert!(result.iter().all(|v| *v >= 0.0 && *v < 1.0));
}

#[test]
fn pseudo_generate_is_normalized_raw() {
    let generator = PseudoGenerator::with_seed(2, 3, 321).unwrap();
    let raw = generator.generate_raw().unwrap();
    let normalized = generator.generate().unwrap();
    let expected = normalize(raw).unwrap();
    assert_eq!(normalized.as_slice().unwrap(), expected.as_slice().unwrap());
}
