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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gamma_survival_integer_shape() {
        assert_eq!(gamma_survival_integer_shape(3.555, 0), 1.0);
        assert_eq!(gamma_survival_integer_shape(-0.1, 5), 1.0);
        let p_value = gamma_survival_integer_shape(3.6035536941461612, 5);
        assert!((p_value - 0.7057587701966649).abs() < 1e-14);
    }
}
