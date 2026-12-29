/// Upper-tail probability for a unit-scale Gamma distribution.
///
/// The regularized upper incomplete gamma function handles both integer and
/// fractional shapes without accumulating one log term per scored token.
/// An empty evaluation (zero shape) carries no evidence of a watermark.
pub(crate) fn gamma_survival(score: f64, shape: f64) -> f64 {
    if shape == 0.0 || score <= 0.0 {
        return 1.0;
    }
    spec_math::cephes64::igamc(shape, score)
}

pub(crate) fn binomial_survival(successes: usize, trials: usize) -> f64 {
    if successes == 0 {
        return 1.0;
    }
    spec_math::cephes64::bdtrc((successes - 1) as f64, trials as isize, 0.5)
}

/// Returns the one-sided upper-tail probability `P(Z >= z_score)` for a
/// standard normal random variable `Z`.
///
/// Larger z-scores give smaller p-values. To convert a strict z-score
/// threshold, use the unrounded result as the cutoff for a strict `<` test.
///
/// Negative infinity maps to `1.0`, positive infinity to `0.0`, and NaN to NaN.
/// Extreme finite scores can also round to `0.0` or `1.0`.
///
/// # Examples
///
/// ```
/// use crustmark::p_value_from_z_score;
///
/// let threshold = p_value_from_z_score(3.0);
/// assert!((threshold - 0.0013498980316300957).abs() < 1e-15);
/// assert!(p_value_from_z_score(3.5) < threshold);
/// ```
pub fn p_value_from_z_score(z_score: f64) -> f64 {
    0.5 * spec_math::cephes64::erfc(z_score * std::f64::consts::FRAC_1_SQRT_2)
}

#[cfg(test)]
#[path = "../tests/data/statistics.rs"]
mod references;

#[cfg(test)]
mod tests {
    use super::*;

    #[track_caller]
    fn assert_tail(actual: f64, expected: f64, tolerance: f64) {
        // Relative error keeps tiny tails meaningful and checks underflow to zero exactly.
        assert!(
            (0.0..=1.0).contains(&actual) && (actual - expected).abs() <= tolerance * expected,
            "expected {expected:e}, got {actual:e}"
        );
    }

    #[test]
    fn gamma_matches_high_precision_references() {
        for &(shape, score, expected) in references::GAMMA {
            assert_tail(gamma_survival(score, shape), expected, 1e-12);
        }
    }

    #[test]
    fn binomial_matches_exact_counts() {
        for &(trials, successes, expected) in references::BINOMIAL {
            assert_tail(binomial_survival(successes, trials), expected, 1e-11);
        }
    }

    #[test]
    fn z_score_matches_standard_normal_upper_tail() {
        for &(z, expected) in references::NORMAL {
            assert_tail(p_value_from_z_score(z), expected, 1e-12);
        }
    }

    #[test]
    fn z_score_handles_zero_and_non_finite_values() {
        assert_eq!(p_value_from_z_score(0.0), 0.5);
        assert_eq!(p_value_from_z_score(f64::NEG_INFINITY), 1.0);
        assert_eq!(p_value_from_z_score(f64::INFINITY), 0.0);
        assert!(p_value_from_z_score(f64::NAN).is_nan());
    }

    #[test]
    fn binomial_survival_includes_observed_successes() {
        assert_eq!(binomial_survival(0, 0), 1.0);
        assert_eq!(binomial_survival(0, 12), 1.0);
        // Of 4096 equally likely outcomes, 2510 have at least six successes.
        for (successes, outcomes) in [(1, 4095.0), (6, 2510.0), (12, 1.0)] {
            let expected = outcomes / 4096.0;
            assert!((binomial_survival(successes, 12) - expected).abs() < 1e-14);
        }
    }

    #[test]
    fn gamma_returns_one_for_empty_or_nonpositive_inputs() {
        for (score, shape) in [(3.555, 0.0), (-0.1, 5.0), (0.0, 5.0)] {
            assert_eq!(gamma_survival(score, shape), 1.0);
        }
    }
}
