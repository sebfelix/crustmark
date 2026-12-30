/// Compare relative to the upstream result. A zero reference requires exact
/// equality, so tiny probabilities cannot disappear into an absolute tolerance.
#[track_caller]
pub fn assert_relative(actual: f64, expected: f64, tolerance: f64, label: &str) {
    assert!(
        actual.is_finite()
            && expected.is_finite()
            && (actual - expected).abs() <= expected.abs() * tolerance,
        "{label}: expected {expected:e}, got {actual:e} (relative tolerance {tolerance:e})"
    );
}
