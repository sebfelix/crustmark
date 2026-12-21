use crate::{Profile, ResolveError, SchemeId, philox::philox_word, resolve};

/// Statistics and decision returned by a watermark detector.
pub struct Detection {
    /// Number of tokens included in the score after context deduplication.
    pub num_scored_tokens: usize,
    /// Sum of the per-token Gumbel scores.
    pub score: f64,
    /// Upper-tail probability of this score under the unwatermarked model.
    pub p_value: f64,
    /// Whether `p_value` is at or below the configured threshold.
    pub is_watermarked: bool,
}

/// Invalid detector settings.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConfigError {
    /// Context width was zero.
    #[error("Context width must not be 0.")]
    InvalidContextWidth,
    /// Threshold was outside the open interval (0, 1).
    #[error("Threshold must be strictly in (0,1).")]
    InvalidThreshold,
}

/// Failure to resolve or validate a detector profile.
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum BuildError {
    /// The profile has no supported scheme.
    #[error(transparent)]
    Resolve(#[from] ResolveError),
    /// The profile contains invalid detector settings.
    #[error(transparent)]
    Config(#[from] ConfigError),
}

enum DetectorKind {
    Gumbel { key: u64 },
}

impl DetectorKind {
    fn score_token(&self, context: &[i64], token_id: u32) -> f64 {
        match self {
            Self::Gumbel { key } => {
                let philox_word = philox_word(*key, context, token_id);
                let mantissa = philox_word >> 8;
                // 2^24 + 1 = 16_777_217
                let philox_uniform: f32 = ((mantissa + 1) as f64 / 16_777_217.0) as f32;
                -f64::from(-philox_uniform).ln_1p()
            }
        }
    }
}

/// A detector for token IDs using the scheme selected by a [`Profile`].
pub struct WatermarkDetector {
    kind: DetectorKind,
    deduplicate_contexts: bool,
    threshold: f64,
    context_width: usize,
}

impl WatermarkDetector {
    fn new(
        kind: DetectorKind,
        deduplicate_contexts: bool,
        threshold: f64,
        context_width: usize,
    ) -> Result<Self, ConfigError> {
        if context_width == 0 {
            return Err(ConfigError::InvalidContextWidth);
        }
        if threshold <= 0.0 || threshold >= 1.0 || threshold.is_nan() {
            return Err(ConfigError::InvalidThreshold);
        }
        Ok(Self {
            kind,
            deduplicate_contexts,
            threshold,
            context_width,
        })
    }

    /// Build a detector from a supported profile with valid settings.
    ///
    /// Returns an error if the scheme is unsupported, the context width is zero,
    /// or the threshold is not strictly between zero and one.
    pub fn from_profile(profile: &Profile) -> Result<Self, BuildError> {
        match resolve(profile).map_err(BuildError::Resolve)? {
            SchemeId::VllmGumbelPhiloxV1 => Self::new(
                DetectorKind::Gumbel { key: profile.key },
                profile.deduplicate_contexts,
                profile.threshold,
                profile.context_width,
            )
            .map_err(BuildError::Config),
        }
    }

    fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<(usize, Vec<i64>, u32)> {
        let mut prefix: Vec<i64> = vec![-1_i64; self.context_width];
        let mut seen_contexts: std::collections::HashSet<Vec<i64>> =
            std::collections::HashSet::<Vec<i64>>::new();
        let mut selected = Vec::new();

        for (position, &token_id) in token_ids.iter().enumerate() {
            let context: Vec<i64> = prefix[prefix.len() - self.context_width..].to_vec();

            if !self.deduplicate_contexts || seen_contexts.insert(context.clone()) {
                selected.push((position, context, token_id));
            }

            prefix.push(i64::from(token_id));
        }

        selected
    }

    fn collect_scores(&self, token_ids: &[u32]) -> (usize, f64) {
        let inputs: Vec<(usize, Vec<i64>, u32)> = self.prepare_inputs(token_ids);
        let mut total_score = 0.0;
        let len = inputs.len();
        for (_, context, token_id) in inputs {
            let score = self.kind.score_token(&context, token_id);
            total_score += score;
        }
        (len, total_score)
    }

    fn gamma_survival_integer_shape(score: f64, shape: usize) -> f64 {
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

    /// Score token IDs and compare their p-value with the profile threshold.
    ///
    /// An empty input has a p-value of 1 and is not watermarked.
    pub fn detect(&self, token_ids: &[u32]) -> Detection {
        let (num_scored_tokens, score) = self.collect_scores(token_ids);
        let p_value = Self::gamma_survival_integer_shape(score, num_scored_tokens);
        Detection {
            num_scored_tokens,
            score,
            p_value,
            is_watermarked: p_value <= self.threshold,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_gumbel_detector(
        deduplicate_contexts: bool,
        threshold: f64,
        context_width: usize,
    ) -> Result<WatermarkDetector, ConfigError> {
        WatermarkDetector::new(
            DetectorKind::Gumbel { key: 42 },
            deduplicate_contexts,
            threshold,
            context_width,
        )
    }

    #[test]
    fn repeated_context_is_scored_once() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let selected = detector.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 5);
        assert_eq!(selected[0], (0, vec![-1, -1], 7));
        assert_eq!(selected[1], (1, vec![-1, 7], 11));
        assert_eq!(selected[2], (2, vec![7, 11], 13));
        assert_eq!(selected[3], (3, vec![11, 13], 7));
        assert_eq!(selected[4], (4, vec![13, 7], 11));
    }

    #[test]
    fn repeated_context_is_scored_multiple_times() {
        let detector = create_gumbel_detector(false, 0.01, 2).unwrap();
        let selected = detector.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 6);
    }

    #[test]
    fn test_invalid_context_width() {
        assert!(matches!(
            create_gumbel_detector(true, 0.01, 0),
            Err(ConfigError::InvalidContextWidth)
        ));
    }

    #[test]
    fn test_invalid_threshold() {
        assert!(matches!(
            create_gumbel_detector(true, 0.0, 2),
            Err(ConfigError::InvalidThreshold)
        ));
        assert!(matches!(
            create_gumbel_detector(true, 1.0, 2),
            Err(ConfigError::InvalidThreshold)
        ));
        assert!(matches!(
            create_gumbel_detector(true, f64::NAN, 2),
            Err(ConfigError::InvalidThreshold)
        ));
    }

    #[test]
    fn test_score_token() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let score = detector.kind.score_token(&[7, 11], 13);
        assert_eq!(score, 2.1376499409991303);
    }

    #[test]
    fn test_collect_scores() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let output = detector.collect_scores(&[7, 11, 13, 7, 11, 17]);
        assert_eq!(output, (5, 3.6035536941461612));

        let empty_output = detector.collect_scores(&[]);
        assert_eq!(empty_output, (0, 0.0));
    }

    #[test]
    fn test_gamma_survival_integer_shape() {
        assert_eq!(
            WatermarkDetector::gamma_survival_integer_shape(3.555, 0),
            1.0
        );
        assert_eq!(
            WatermarkDetector::gamma_survival_integer_shape(-0.1, 5),
            1.0
        );
        let p_value = WatermarkDetector::gamma_survival_integer_shape(3.6035536941461612, 5);
        assert!((p_value - 0.7057587701966649).abs() < 1e-14);
    }

    #[test]
    fn test_detect() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let detection = detector.detect(&[7, 11, 13, 7, 11, 17]);
        assert_eq!(detection.num_scored_tokens, 5);
        assert_eq!(detection.score, 3.6035536941461612);
        assert_eq!(detection.p_value, 0.7057587701966649);
        assert!(!detection.is_watermarked);

        let empty_detection = detector.detect(&[]);
        assert_eq!(empty_detection.num_scored_tokens, 0);
        assert_eq!(empty_detection.score, 0.0);
        assert_eq!(empty_detection.p_value, 1.0);
        assert!(!empty_detection.is_watermarked);

        let detector_2 = create_gumbel_detector(true, 0.7057587701966649, 2).unwrap();
        let detection_2 = detector_2.detect(&[7, 11, 13, 7, 11, 17]);
        assert!(detection_2.is_watermarked);
    }
}
