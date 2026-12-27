/// Upper-tail probability for a Gamma distribution with an integer shape and unit scale.
pub(crate) fn gamma_survival_integer_shape(score: f64, shape: usize) -> f64 {
    if shape == 0 || score <= 0.0 {
        return 1.0;
    }
    let log_score = score.ln();
    let mut log_term: f64 = 0.0;
    let mut max_log_term: f64 = 0.0;
    let mut log_terms = Vec::with_capacity(shape);
    log_terms.push(log_term);
    for index in 1..shape {
        log_term += log_score - (index as f64).ln();
        log_terms.push(log_term);
        max_log_term = max_log_term.max(log_term);
    }
    let inner_sum: f64 = log_terms
        .iter()
        .map(|&term| (term - max_log_term).exp())
        .sum();
    let log_sum = max_log_term + inner_sum.ln();
    1_f64.min((0_f64.min(-score + log_sum)).exp())
}

pub(crate) fn gamma_survival(score: f64, shape: f64) -> f64 {
    if shape == 0.0 || score <= 0.0 {
        return 1.0;
    };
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
mod tests {
    use super::*;

    #[test]
    fn z_score_matches_standard_normal_upper_tail() {
        // Relative tolerance keeps the far-tail case sensitive to cancellation.
        for (z, expected) in [
            (-1.0, 0.8413447460685429),
            (1.0, 0.15865525393145707),
            (3.0, 0.0013498980316300957),
            (10.0, 7.61985302416047e-24),
        ] {
            let actual = p_value_from_z_score(z);
            assert!(
                (actual - expected).abs() <= 1e-12 * expected,
                "z={z}: {actual}"
            );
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
    fn test_gamma_survival_integer_shape() {
        assert_eq!(gamma_survival_integer_shape(3.555, 0), 1.0);
        assert_eq!(gamma_survival_integer_shape(-0.1, 5), 1.0);
        let p_value = gamma_survival_integer_shape(3.6035536941461612, 5);
        assert!((p_value - 0.7057587701966649).abs() < 1e-14);
    }
}
