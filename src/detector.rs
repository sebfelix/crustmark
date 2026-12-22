use crate::key_derivation::{
    DUAL_KEY_GUMBEL_DOMAIN_A, DUAL_KEY_GUMBEL_DOMAIN_B, derive_domain_key,
};
use crate::statistics::{gamma_survival, gamma_survival_integer_shape};
use crate::{Profile, ResolveError, SchemeId, philox::philox_word};
use crate::{VllmAlgorithm, VllmProfile};

/// Statistics and decision returned by a watermark detector.
pub struct Detection {
    /// Number of tokens included in the score after context deduplication.
    pub num_scored_tokens: usize,
    /// Sum of the per-token scores. Dual-key Gumbel-max weights each
    /// token's two scores by `1 - alpha` and `alpha` before summing.
    pub score: f64,
    /// Upper-tail probability of this score under the unwatermarked model.
    /// For dual-key Gumbel with unequal, nonzero weights, vLLM approximates
    /// the score distribution with a Gamma distribution of the same mean
    /// and variance. Crustmark uses the same approximation.
    pub p_value: f64,
    /// Whether `p_value` is at or below the configured threshold.
    pub is_watermarked: bool,
}

/// Invalid detector settings.
#[non_exhaustive]
#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConfigError {
    /// Context width was zero.
    #[error("Context width must not be 0.")]
    InvalidContextWidth,
    /// Threshold was outside the open interval (0, 1).
    #[error("Threshold must be strictly in (0,1).")]
    InvalidThreshold,
    /// `alpha` was NaN or outside `0.0..=1.0`.
    #[error("Alpha must be in [0,1].")]
    InvalidAlpha,
}

/// Failure to resolve or validate a detector profile.
#[non_exhaustive]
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
    DualKeyGumbel { key_a: u64, key_b: u64, alpha: f64 },
}

impl DetectorKind {
    fn gumbel_score(key: u64, context: &[i64], token_id: u32) -> f64 {
        let philox_word = philox_word(key, context, token_id);
        let mantissa = philox_word >> 8;
        // 2^24 + 1 = 16_777_217
        let philox_uniform: f32 = ((mantissa + 1) as f64 / 16_777_217.0) as f32;
        -f64::from(-philox_uniform).ln_1p()
    }

    fn score_token(&self, context: &[i64], token_id: u32) -> f64 {
        match self {
            Self::Gumbel { key } => Self::gumbel_score(*key, context, token_id),
            Self::DualKeyGumbel {
                key_a,
                key_b,
                alpha,
            } => {
                let s_a = Self::gumbel_score(*key_a, context, token_id);
                let s_b = Self::gumbel_score(*key_b, context, token_id);
                (1.0 - alpha) * s_a + alpha * s_b
            }
        }
    }

    fn p_value(&self, score: f64, num_scored_tokens: usize) -> f64 {
        match self {
            Self::Gumbel { .. } => gamma_survival_integer_shape(score, num_scored_tokens),
            Self::DualKeyGumbel { alpha, .. } => {
                let variance = (1.0 - alpha).powi(2) + alpha.powi(2);
                let scaled_score = score / variance;
                let shape = num_scored_tokens as f64 / variance;
                if matches!(*alpha, 0.0 | 0.5 | 1.0) {
                    gamma_survival_integer_shape(scaled_score, shape.round() as usize)
                } else {
                    gamma_survival(scaled_score, shape)
                }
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
        if let DetectorKind::DualKeyGumbel { alpha, .. } = kind
            && !(0.0..=1.0).contains(&alpha)
        {
            return Err(ConfigError::InvalidAlpha);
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
    /// # Errors
    ///
    /// Returns [`BuildError::Resolve`] for an unsupported scheme or
    /// [`BuildError::Config`] for invalid settings. The context width must
    /// be positive and the threshold strictly between zero and one.
    /// Dual-key Gumbel-max accepts `alpha` in `0.0..=1.0`, including both endpoints.
    pub fn from_profile(profile: &Profile) -> Result<Self, BuildError> {
        match profile {
            Profile::Vllm(profile) => Self::from_vllm_profile(profile),
        }
    }

    fn from_vllm_profile(profile: &VllmProfile) -> Result<Self, BuildError> {
        let kind = match profile.resolve()? {
            SchemeId::VllmGumbelPhiloxV1 => DetectorKind::Gumbel { key: profile.key },
            SchemeId::VllmDualKeyGumbelPhiloxV1 => {
                let VllmAlgorithm::DualKeyGumbel { alpha } = profile.algorithm else {
                    return Err(ResolveError::UnsupportedProfile.into());
                };
                DetectorKind::DualKeyGumbel {
                    key_a: derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_A, profile.key),
                    key_b: derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_B, profile.key),
                    alpha,
                }
            }
        };
        Self::new(
            kind,
            profile.deduplicate_contexts,
            profile.threshold,
            profile.context_width,
        )
        .map_err(BuildError::Config)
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

    /// Score token IDs and compare their p-value with the profile threshold.
    ///
    /// An empty input has a p-value of 1 and is not watermarked.
    pub fn detect(&self, token_ids: &[u32]) -> Detection {
        let (num_scored_tokens, score) = self.collect_scores(token_ids);
        let p_value = self.kind.p_value(score, num_scored_tokens);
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
    use crate::{VllmPrf, VllmProfile, VllmRelease};

    fn dual_key_profile(alpha: f64) -> VllmProfile {
        VllmProfile {
            release: VllmRelease::V0_35_0,
            algorithm: VllmAlgorithm::DualKeyGumbel { alpha },
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 2,
            deduplicate_contexts: true,
            threshold: 0.01,
        }
    }

    #[test]
    fn dual_key_matches_vllm_basic_across_alpha_values() {
        // basic_alpha_* in tests/fixtures/vllm/0.35.0/dual_key_gumbel.json
        for (alpha, score, p_value) in [
            (0.0, 4.789051663244175, 0.47825347906764226),
            (0.1, 4.675252649246964, 0.5110813219010863),
            (0.2, 4.561453635249754, 0.5481369686390525),
            (0.5, 4.220056593258123, 0.6607368130021263),
            (0.8, 3.8786595512664923, 0.703649640535757),
            (1.0, 3.6510615232720713, 0.6966479006609824),
        ] {
            let detector =
                WatermarkDetector::from_profile(&Profile::Vllm(dual_key_profile(alpha))).unwrap();
            let result = detector.detect(&[7, 11, 13, 7, 11, 17]);
            assert_eq!(result.num_scored_tokens, 5, "alpha={alpha}");
            assert!(
                (result.score - score).abs() <= 1e-12 * score,
                "alpha={alpha}"
            );
            assert!(
                (result.p_value - p_value).abs() <= 1e-12 * p_value,
                "alpha={alpha}"
            );
            assert!(!result.is_watermarked, "alpha={alpha}");
        }
    }

    #[test]
    fn dual_key_scales_score_for_fractional_gamma_shape() {
        // vLLM 0.35.0 long_repeated_all_scored_alpha_0.8. Omitting the score
        // scaling changes the decision at the 0.01 threshold.
        let profile = Profile::Vllm(VllmProfile {
            context_width: 4,
            deduplicate_contexts: false,
            ..dual_key_profile(0.8)
        });
        let detector = WatermarkDetector::from_profile(&profile).unwrap();
        let result = detector.detect(&[7, 11, 13, 17, 19, 23, 29, 31].repeat(10));
        let score = 112.06080745374041;
        let p_value = 4.757160423021923e-5;
        assert_eq!(result.num_scored_tokens, 80);
        assert!((result.score - score).abs() <= 1e-12 * score);
        assert!((result.p_value - p_value).abs() <= 1e-12 * p_value);
        assert!(result.is_watermarked);
    }

    #[test]
    fn dual_key_rejects_invalid_alpha() {
        for alpha in [-0.1, 1.1, f64::NAN, f64::NEG_INFINITY, f64::INFINITY] {
            assert!(
                matches!(
                    WatermarkDetector::from_profile(&Profile::Vllm(dual_key_profile(alpha))),
                    Err(BuildError::Config(ConfigError::InvalidAlpha))
                ),
                "alpha={alpha}"
            );
        }
    }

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
