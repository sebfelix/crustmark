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

/// Upper-tail probability P(X >= successes) for X ~ Binomial(trials, 1/2).
pub(crate) fn binomial_survival(successes: usize, trials: usize) -> f64 {
    if successes == 0 {
        return 1.0;
    }
    if successes > trials {
        return 0.0;
    }
    spec_math::cephes64::bdtrc((successes - 1) as f64, trials as isize, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn binomial_survival_handles_boundaries() {
        assert_eq!(binomial_survival(0, 0), 1.0);
        assert_eq!(binomial_survival(6, 5), 0.0);
        assert_eq!(binomial_survival(0, 5), 1.0);
        assert!((binomial_survival(3, 3) - 0.125).abs() < 1e-14);
        assert!((binomial_survival(2, 3) - 0.5).abs() < 1e-14);
        // Exact tail for 17 or more successes in 32 fair trials.
        assert!((binomial_survival(17, 32) - 0.4300250329542905).abs() < 1e-14);
    }
}
