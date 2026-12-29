mod sglang;
mod tensorrt_llm;
mod transformers;
mod vllm;

use crate::ConfigError;
use crate::statistics::gamma_survival;
use crate::{Profile, ResolveError};
use sglang::SglangDetector;
use tensorrt_llm::TensorRtLlmDetector;
use transformers::TransformersDetector;
use vllm::VllmDetector;

/// Statistics and decision returned by a watermark detector.
///
/// Equality compares all fields, including algorithm-specific details.
/// Floating-point fields use exact equality. When comparing results from
/// different implementations, allow for rounding in scores and p-values.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// Number of tokens scored after applying context and deduplication rules.
    pub num_scored_tokens: usize,
    /// Transformers Red-Green reports the z-score of the green token count.
    /// See [`DetectionDetails::RedGreen`] for the count and fraction.
    /// Gumbel sums per-token scores. SynthID counts the ones across all
    /// keys at scored positions. vLLM dual-key Gumbel-max weights each
    /// token's two scores by `1 - alpha` and `alpha` before summing.
    /// TensorRT-LLM dual-key Gumbel returns the primary sum or the mean
    /// of both sums, according to which test gives the smaller p-value.
    pub score: f64,
    /// Upper-tail probability of this score under the unwatermarked model.
    /// Transformers uses the standard normal upper tail for its z-score.
    /// If no tokens are scored, the p-value is 1.
    /// For dual-key Gumbel with unequal, nonzero weights, vLLM approximates
    /// the score distribution with a Gamma distribution of the same mean
    /// and variance. Crustmark uses the same approximation.
    /// TensorRT-LLM dual-key Gumbel applies a Bonferroni correction for two tests.
    /// For SynthID, Crustmark uses a one-sided binomial test assuming
    /// independent fair bits. Only the first eligible occurrence of each
    /// n-gram contributes to the score and trial count.
    pub p_value: f64,
    /// TensorRT-LLM and Transformers require a p-value strictly below the threshold.
    /// vLLM and SGLang also accept equality.
    pub is_watermarked: bool,
    /// Additional statistics reported by the algorithm, if available.
    pub details: Option<DetectionDetails>,
}

impl Detection {
    /// Combines the evaluated statistics with the provider's threshold decision.
    fn new(evaluation: Evaluation, is_watermarked: bool) -> Self {
        Self {
            num_scored_tokens: evaluation.num_scored_tokens,
            score: evaluation.score,
            p_value: evaluation.p_value,
            is_watermarked,
            details: evaluation.details,
        }
    }
}

/// Algorithm-specific statistics returned in [`Detection::details`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub enum DetectionDetails {
    /// Greenlist membership statistics for Red-Green watermarking.
    #[non_exhaustive]
    RedGreen {
        /// Number of scored tokens that belonged to the greenlist at their position.
        num_green_tokens: usize,
        /// Fraction of scored tokens that were green, or `None` if no tokens were scored.
        green_fraction: Option<f64>,
    },
}

/// Statistics computed by a detector before applying the decision threshold.
struct Evaluation {
    num_scored_tokens: usize,
    score: f64,
    p_value: f64,
    details: Option<DetectionDetails>,
}

impl Evaluation {
    /// Creates an evaluation for algorithms without additional statistics.
    fn new(num_scored_tokens: usize, score: f64, p_value: f64) -> Self {
        Self {
            num_scored_tokens,
            score,
            p_value,
            details: None,
        }
    }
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
    Vllm(VllmDetector),
    Sglang(SglangDetector),
    TensorRtLlm(TensorRtLlmDetector),
    Transformers(TransformersDetector),
}

/// Computes the upper-tail probability for a sum of unit-rate exponential scores.
fn gumbel_result((count, score): (usize, f64)) -> Evaluation {
    Evaluation::new(count, score, gamma_survival(score, count as f64))
}

fn accumulate_scores<C, T, F>(
    inputs: impl Iterator<Item = (usize, C, T)>,
    score_token: F,
) -> (usize, f64)
where
    F: Fn(C, T) -> f64,
{
    inputs.fold((0, 0.0), |(count, total_score), (_, context, token_id)| {
        let score = score_token(context, token_id);
        (count + 1, total_score + score)
    })
}

/// A detector for token IDs using the scheme selected by a [`Profile`].
pub struct WatermarkDetector {
    kind: DetectorKind,
    threshold: f64,
}

impl WatermarkDetector {
    /// Build a detector from a supported profile with valid settings.
    ///
    /// Validation checks compatibility first, then algorithm settings and
    /// finally the decision threshold.
    ///
    /// # Errors
    ///
    /// Returns [`BuildError::Resolve`] for an unsupported scheme or
    /// [`BuildError::Config`] for invalid settings. The context width must
    /// be positive and the threshold strictly between zero and one.
    /// SGLang Gumbel requires `context_window` in `1..=64` and `max_contexts` in `1..=4096`.
    /// SGLang SynthID requires 1 to 64 distinct keys, `ngram_len` in `2..=17`
    /// and `context_history_size` in `1..=2048`.
    /// SGLang dual-key detection requires `mixing_probability` strictly between zero and one.
    /// Crustmark supports vLLM `context_width` values in `1..=256`.
    /// vLLM dual-key Gumbel-max accepts `alpha` in `0.0..=1.0`, including both endpoints.
    /// TensorRT-LLM requires `context_width` in `1..=64` and a positive or unlimited history.
    /// Transformers requires `0 < vocab_size < u32::MAX / 20`, a `greenlist_ratio`
    /// strictly between zero and one, and `context_width < usize::MAX`.
    /// Use [`crate::p_value_from_z_score`] to convert a Transformers z-threshold.
    pub fn from_profile(profile: &Profile) -> Result<Self, BuildError> {
        let (kind, threshold) = match profile {
            Profile::Vllm(profile) => (
                DetectorKind::Vllm(VllmDetector::from_profile(profile)?),
                profile.threshold,
            ),

            Profile::Sglang(profile) => (
                DetectorKind::Sglang(SglangDetector::from_profile(profile)?),
                profile.threshold,
            ),

            Profile::TensorRtLlm(profile) => (
                DetectorKind::TensorRtLlm(TensorRtLlmDetector::from_profile(profile)?),
                profile.threshold,
            ),

            Profile::Transformers(profile) => (
                DetectorKind::Transformers(TransformersDetector::from_profile(profile)?),
                profile.threshold,
            ),
        };

        Ok(Self { kind, threshold })
    }

    /// Scores completion tokens using the configured provider's prompt and context rules.
    fn evaluate(&self, token_ids: &[u32], prompt_token_ids: Option<&[u32]>) -> Evaluation {
        match &self.kind {
            DetectorKind::Vllm(detector) => detector.evaluate(token_ids, prompt_token_ids),
            DetectorKind::Sglang(detector) => detector.evaluate(token_ids, prompt_token_ids),
            DetectorKind::TensorRtLlm(detector) => detector.evaluate(token_ids, prompt_token_ids),
            DetectorKind::Transformers(detector) => detector.evaluate(token_ids, prompt_token_ids),
        }
    }

    /// Score completion tokens without a prompt.
    ///
    /// TensorRT-LLM and SGLang Gumbel start scoring after the first full
    /// context window. For TensorRT-LLM an unknown prompt differs from an
    /// explicitly empty one. vLLM pads missing context with `-1` and can
    /// score the first token.
    ///
    /// Transformers skips one matching leading BOS token. Both seeding schemes
    /// require more than `context_width` remaining tokens. Otherwise the score
    /// is zero, the p-value is 1 and the green fraction is undefined.
    ///
    /// An empty input has a p-value of 1 and is not watermarked.
    pub fn detect(&self, token_ids: &[u32]) -> Detection {
        self.detect_inner(token_ids, None)
    }

    /// Score completion tokens using the original prompt as initial context.
    ///
    /// Pass the completion and prompt separately. Prompt tokens are never scored.
    /// TensorRT-LLM pads short or explicitly empty prompts with `u32::MAX`.
    /// Its `all` mode also searches the prompt and skips the first `context_width`
    /// completion positions. Use [`Self::detect`] if the prompt is unknown.
    ///
    /// SGLang Gumbel keeps up to `context_window` tokens from the end of the prompt.
    /// Even a single prompt token lets it score the first completion token.
    /// With an empty prompt, scoring starts after a full context window.
    /// Both SGLang Gumbel variants score each distinct context once, up to `max_contexts`.
    ///
    /// Transformers, SGLang SynthID and both vLLM schemes ignore the prompt
    /// and return the same result as [`Self::detect`]. If no tokens are scored,
    /// the p-value is 1.
    ///
    /// # Examples
    ///
    /// ```
    /// use crustmark::{
    ///     Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
    /// };
    ///
    /// let detector = WatermarkDetector::from_profile(&Profile::Sglang(SglangProfile {
    ///     release: SglangRelease::V1_0_1,
    ///     algorithm: SglangAlgorithm::Gumbel {
    ///         prf: SglangPrf::MurmurHash3,
    ///         key: 42,
    ///         context_window: 2,
    ///         max_contexts: 4096,
    ///     },
    ///     threshold: 0.01,
    /// })).unwrap();
    ///
    /// let completion = [7, 11, 13, 7, 11, 17];
    /// assert_eq!(detector.detect(&completion).num_scored_tokens, 3);
    /// let result = detector.detect_with_prompt(&completion, &[8]);
    /// assert_eq!(result.num_scored_tokens, 5);
    /// ```
    pub fn detect_with_prompt(&self, token_ids: &[u32], prompt_token_ids: &[u32]) -> Detection {
        self.detect_inner(token_ids, Some(prompt_token_ids))
    }

    /// Applies the provider's threshold comparison to the evaluated p-value.
    fn detect_inner(&self, token_ids: &[u32], prompt_token_ids: Option<&[u32]>) -> Detection {
        let eval = self.evaluate(token_ids, prompt_token_ids);
        let is_watermarked = match self.kind {
            DetectorKind::Vllm(_) | DetectorKind::Sglang(_) => eval.p_value <= self.threshold,
            DetectorKind::TensorRtLlm(_) | DetectorKind::Transformers(_) => {
                eval.p_value < self.threshold
            }
        };
        Detection::new(eval, is_watermarked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConfigParameter, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease};

    fn dual_key_profile(
        alpha: f64,
        context_width: usize,
        deduplicate_contexts: bool,
    ) -> VllmProfile {
        VllmProfile {
            release: VllmRelease::V0_35_0,
            algorithm: VllmAlgorithm::DualKeyGumbel {
                prf: VllmPrf::Philox,
                key: 42,
                alpha,
                context_width,
                deduplicate_contexts,
            },
            threshold: 0.01,
        }
    }

    #[test]
    fn dual_key_matches_vllm_basic_across_alpha_values() {
        // basic_alpha_* in tests/fixtures/tokens/vllm/0.35.0/dual_key_gumbel.json
        for (alpha, score, p_value) in [
            (0.0, 4.789051663244175, 0.47825347906764226),
            (0.1, 4.675252649246964, 0.5110813219010863),
            (0.2, 4.561453635249754, 0.5481369686390525),
            (0.5, 4.220056593258123, 0.6607368130021263),
            (0.8, 3.8786595512664923, 0.703649640535757),
            (1.0, 3.6510615232720713, 0.6966479006609824),
        ] {
            let detector =
                WatermarkDetector::from_profile(&Profile::Vllm(dual_key_profile(alpha, 2, true)))
                    .unwrap();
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
        let profile = Profile::Vllm(dual_key_profile(0.8, 4, false));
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
                    WatermarkDetector::from_profile(&Profile::Vllm(dual_key_profile(
                        alpha, 2, true
                    ))),
                    Err(BuildError::Config(ConfigError::InvalidProbability {
                        parameter: ConfigParameter::Alpha
                    }))
                ),
                "alpha={alpha}"
            );
        }
    }

    fn create_gumbel_detector(
        deduplicate_contexts: bool,
        threshold: f64,
        context_width: usize,
    ) -> Result<WatermarkDetector, BuildError> {
        WatermarkDetector::from_profile(&Profile::Vllm(VllmProfile {
            release: VllmRelease::V0_35_0,
            algorithm: VllmAlgorithm::Gumbel {
                prf: VllmPrf::Philox,
                key: 42,
                context_width,
                deduplicate_contexts,
            },
            threshold,
        }))
    }

    #[test]
    fn vllm_checks_context_width_before_threshold() {
        for width in [0, 257, usize::MAX] {
            for threshold in [0.01, 0.0] {
                let mut dual = dual_key_profile(0.5, width, true);
                dual.threshold = threshold;
                for result in [
                    create_gumbel_detector(true, threshold, width),
                    WatermarkDetector::from_profile(&Profile::Vllm(dual)),
                ] {
                    assert_eq!(
                        result.err(),
                        Some(BuildError::Config(ConfigError::OutOfRange {
                            parameter: ConfigParameter::ContextWidth,
                            min: 1,
                            max: 256,
                        })),
                        "width={width}, threshold={threshold}"
                    );
                }
            }
        }
    }

    #[test]
    fn both_vllm_schemes_score_at_the_context_width_limits() {
        for width in [1, 256] {
            let dual = Profile::Vllm(dual_key_profile(0.5, width, true));
            for detector in [
                create_gumbel_detector(true, 0.01, width).unwrap(),
                WatermarkDetector::from_profile(&dual).unwrap(),
            ] {
                assert_eq!(detector.detect(&[]).num_scored_tokens, 0);
                assert_eq!(detector.detect(&[7, 11]).num_scored_tokens, 2);
            }
        }
    }

    #[test]
    fn test_invalid_threshold() {
        for threshold in [0.0, 1.0, f64::NAN] {
            assert!(matches!(
                create_gumbel_detector(true, threshold, 2),
                Err(BuildError::Config(ConfigError::InvalidOpenProbability {
                    parameter: ConfigParameter::Threshold
                }))
            ));
        }
    }

    #[test]
    fn test_evaluate() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let output = detector.evaluate(&[7, 11, 13, 7, 11, 17], None);
        assert_eq!(output.num_scored_tokens, 5);
        assert_eq!(output.score, 3.6035536941461612);
        assert!((output.p_value - 0.7057587701966649).abs() < 1e-14);
        assert!(output.details.is_none());

        let empty_output = detector.evaluate(&[], None);
        assert_eq!(empty_output.num_scored_tokens, 0);
        assert_eq!(empty_output.score, 0.0);
        assert_eq!(empty_output.p_value, 1.0);
        assert!(empty_output.details.is_none());
    }

    #[test]
    fn detection_preserves_algorithm_details() {
        let evaluation = Evaluation {
            num_scored_tokens: 4,
            score: 0.0,
            p_value: 0.5,
            details: Some(DetectionDetails::RedGreen {
                num_green_tokens: 1,
                green_fraction: Some(0.25),
            }),
        };
        let detection = Detection::new(evaluation, false);
        let mut copy = detection.clone();
        assert_eq!(copy, detection);
        assert_eq!(
            copy.details,
            Some(DetectionDetails::RedGreen {
                num_green_tokens: 1,
                green_fraction: Some(0.25),
            })
        );
        copy.details = None;
        assert_ne!(copy, detection);
    }

    #[test]
    fn test_detect() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let detection = detector.detect(&[7, 11, 13, 7, 11, 17]);
        assert_eq!(detection.num_scored_tokens, 5);
        assert_eq!(detection.score, 3.6035536941461612);
        assert!((detection.p_value - 0.7057587701966649).abs() < 1e-14);
        assert!(!detection.is_watermarked);

        let empty_detection = detector.detect(&[]);
        assert_eq!(empty_detection.num_scored_tokens, 0);
        assert_eq!(empty_detection.score, 0.0);
        assert_eq!(empty_detection.p_value, 1.0);
        assert!(!empty_detection.is_watermarked);

        let detector_2 = create_gumbel_detector(true, detection.p_value, 2).unwrap();
        let detection_2 = detector_2.detect(&[7, 11, 13, 7, 11, 17]);
        assert!(detection_2.is_watermarked);
        let mut expected = detection.clone();
        expected.is_watermarked = true;
        assert_eq!(detection_2, expected);
    }
}
