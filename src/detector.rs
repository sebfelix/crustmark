mod tensorrt_llm;
mod transformers;

use crate::SglangSchemeId::{DualKeyGumbelMurmurHash3V1, GumbelMurmurHash3V1, SynthIdV1};
use crate::VllmSchemeId::{DualKeyGumbelPhiloxV1, GumbelPhiloxV1};
use crate::context::{SglangGumbelContextPolicy, VllmContextPolicy};
use crate::key_derivation::{
    DUAL_KEY_GUMBEL_DOMAIN_A, DUAL_KEY_GUMBEL_DOMAIN_B, derive_domain_key,
};
use crate::prf::murmur3::{murmur3_words, position_coin, watermark_hash};
use crate::statistics::{binomial_survival, gamma_survival, gamma_survival_integer_shape};
use crate::synthid::{SglangSynthIdContextPolicy, compute_hash_iv};
use crate::{ConfigError, ConfigParameter};
use crate::{Profile, ResolveError, prf::vllm::philox_word};
use crate::{SglangAlgorithm, SglangProfile, VllmAlgorithm, VllmProfile};
use tensorrt_llm::TensorRtLlmDetector;
use transformers::TransformersDetector;

/// Statistics and decision returned by a watermark detector.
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
    Vllm(VllmDetectorKind),
    Sglang(SglangDetectorKind),
    TensorRtLlm(TensorRtLlmDetector),
    Transformers(TransformersDetector),
}

enum VllmDetectorKind {
    Gumbel {
        key: u64,
        context: VllmContextPolicy,
    },
    DualKeyGumbel {
        key_a: u64,
        key_b: u64,
        alpha: f64,
        context: VllmContextPolicy,
    },
}

enum SglangDetectorKind {
    Gumbel {
        key: u64,
        context: SglangGumbelContextPolicy,
    },
    DualKeyGumbel {
        key_a: u64,
        key_b: u64,
        mixing_probability: f64,
        context: SglangGumbelContextPolicy,
    },
    SynthId {
        keys: Vec<i64>,
        hash_iv: i64,
        context: SglangSynthIdContextPolicy,
    },
}

impl DetectorKind {
    fn validate(&self) -> Result<(), ConfigError> {
        match self {
            // TensorRT-LLM algorithms
            Self::TensorRtLlm(detector) => detector.context.validate()?,

            // vLLM algorithms
            Self::Vllm(VllmDetectorKind::Gumbel { context, .. }) => {
                context.validate()?;
            }
            Self::Vllm(VllmDetectorKind::DualKeyGumbel { alpha, context, .. }) => {
                context.validate()?;
                ConfigParameter::Alpha.validate_probability(*alpha)?;
            }
            // SGLang algorithms
            Self::Sglang(SglangDetectorKind::Gumbel { context, .. }) => {
                context.validate()?;
            }
            Self::Sglang(SglangDetectorKind::DualKeyGumbel {
                mixing_probability,
                context,
                ..
            }) => {
                context.validate()?;
                ConfigParameter::MixingProbability
                    .validate_open_probability(*mixing_probability)?;
            }
            Self::Sglang(SglangDetectorKind::SynthId { context, .. }) => context.validate()?,

            // Transformers validates its settings before narrowing the vocabulary size.
            Self::Transformers(_) => {}
        }
        Ok(())
    }

    fn vllm_gumbel_score(key: u64, context: &[i64], token_id: u32) -> f64 {
        let philox_word = philox_word(key, context, token_id);
        let mantissa = philox_word >> 8;
        // 2^24 + 1 = 16_777_217
        let philox_uniform: f32 = ((mantissa + 1) as f64 / 16_777_217.0) as f32;
        -f64::from(-philox_uniform).ln_1p()
    }

    fn sglang_gumbel_score(key: u64, context_hash: u32, token_id: u32) -> f64 {
        let hash = watermark_hash(key, context_hash, token_id);
        let uniform = (f64::from(hash) + 0.5) / 2_f64.powi(32);
        -(-uniform).ln_1p()
    }
}

fn vllm_dual_key_p_value(alpha: f64, score: f64, num_scored_tokens: usize) -> f64 {
    let variance = (1.0 - alpha).powi(2) + alpha.powi(2);
    let scaled_score = score / variance;
    let shape = num_scored_tokens as f64 / variance;
    if matches!(alpha, 0.0 | 0.5 | 1.0) {
        gamma_survival_integer_shape(scaled_score, shape.round() as usize)
    } else {
        gamma_survival(scaled_score, shape)
    }
}

/// Computes the upper-tail probability for a sum of unit-rate exponential scores.
fn gumbel_result((count, score): (usize, f64)) -> Evaluation {
    Evaluation::new(count, score, gamma_survival_integer_shape(score, count))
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
    fn new(kind: DetectorKind, threshold: f64) -> Result<Self, ConfigError> {
        kind.validate()?;

        ConfigParameter::Threshold.validate_open_probability(threshold)?;

        Ok(Self { kind, threshold })
    }

    /// Build a detector from a supported profile with valid settings.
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
    /// vLLM dual-key Gumbel-max accepts `alpha` in `0.0..=1.0`, including both endpoints.
    /// TensorRT-LLM requires `context_width` in `1..=64` and a positive or unlimited history.
    /// Transformers requires `0 < vocab_size < u32::MAX / 20`, a `greenlist_ratio`
    /// strictly between zero and one, and `context_width < usize::MAX`.
    /// Use [`crate::p_value_from_z_score`] to convert a Transformers z-threshold.
    pub fn from_profile(profile: &Profile) -> Result<Self, BuildError> {
        match profile {
            Profile::TensorRtLlm(profile) => Self::new(
                DetectorKind::TensorRtLlm(TensorRtLlmDetector::from_profile(profile)),
                profile.threshold,
            )
            .map_err(BuildError::Config),

            Profile::Vllm(profile) => Self::from_vllm_profile(profile),

            Profile::Sglang(profile) => Self::from_sglang_profile(profile),

            Profile::Transformers(profile) => Self::new(
                DetectorKind::Transformers(TransformersDetector::from_profile(profile)?),
                profile.threshold,
            )
            .map_err(BuildError::Config),
        }
    }

    fn from_vllm_profile(profile: &VllmProfile) -> Result<Self, BuildError> {
        let algorithm = match (profile.resolve()?, &profile.algorithm) {
            (
                GumbelPhiloxV1,
                VllmAlgorithm::Gumbel {
                    key,
                    context_width,
                    deduplicate_contexts,
                    ..
                },
            ) => VllmDetectorKind::Gumbel {
                key: *key,
                context: VllmContextPolicy {
                    context_width: *context_width,
                    deduplicate_contexts: *deduplicate_contexts,
                },
            },
            (
                DualKeyGumbelPhiloxV1,
                VllmAlgorithm::DualKeyGumbel {
                    key,
                    alpha,
                    context_width,
                    deduplicate_contexts,
                    ..
                },
            ) => VllmDetectorKind::DualKeyGumbel {
                key_a: derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_A, *key),
                key_b: derive_domain_key(DUAL_KEY_GUMBEL_DOMAIN_B, *key),
                alpha: *alpha,
                context: VllmContextPolicy {
                    context_width: *context_width,
                    deduplicate_contexts: *deduplicate_contexts,
                },
            },
            _ => return Err(ResolveError::UnsupportedProfile.into()),
        };

        let kind = DetectorKind::Vllm(algorithm);
        Self::new(kind, profile.threshold).map_err(BuildError::Config)
    }

    fn from_sglang_profile(profile: &SglangProfile) -> Result<Self, BuildError> {
        let algorithm = match (profile.resolve()?, &profile.algorithm) {
            (
                GumbelMurmurHash3V1,
                SglangAlgorithm::Gumbel {
                    key,
                    context_window,
                    max_contexts,
                    ..
                },
            ) => SglangDetectorKind::Gumbel {
                key: *key,
                context: SglangGumbelContextPolicy {
                    context_window: *context_window,
                    max_contexts: *max_contexts,
                },
            },
            (
                DualKeyGumbelMurmurHash3V1,
                SglangAlgorithm::DualKeyGumbel {
                    key_a,
                    key_b,
                    mixing_probability,
                    context_window,
                    max_contexts,
                    ..
                },
            ) => SglangDetectorKind::DualKeyGumbel {
                key_a: *key_a,
                key_b: *key_b,
                mixing_probability: *mixing_probability,
                context: SglangGumbelContextPolicy {
                    context_window: *context_window,
                    max_contexts: *max_contexts,
                },
            },
            (
                SynthIdV1,
                SglangAlgorithm::SynthId {
                    keys,
                    ngram_len,
                    context_history_size,
                    skip_first_ngram_calls,
                },
            ) => {
                let hash_iv = compute_hash_iv(keys)?;
                SglangDetectorKind::SynthId {
                    hash_iv,
                    keys: keys.clone(),
                    context: SglangSynthIdContextPolicy {
                        ngram_len: *ngram_len,
                        context_history_size: *context_history_size,
                        skip_first_ngram_calls: *skip_first_ngram_calls,
                    },
                }
            }
            _ => return Err(ResolveError::UnsupportedProfile.into()),
        };

        let kind = DetectorKind::Sglang(algorithm);
        Self::new(kind, profile.threshold).map_err(BuildError::Config)
    }

    /// Scores completion tokens using the configured provider's prompt and context rules.
    fn evaluate(&self, token_ids: &[u32], prompt_token_ids: Option<&[u32]>) -> Evaluation {
        match &self.kind {
            // TensorRT-LLM
            DetectorKind::TensorRtLlm(detector) => detector.evaluate(token_ids, prompt_token_ids),

            // vLLM
            DetectorKind::Vllm(VllmDetectorKind::Gumbel { key, context }) => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.windows(&tokens);

                gumbel_result(accumulate_scores(windows, |context, token| {
                    DetectorKind::vllm_gumbel_score(*key, context, token as u32)
                }))
            }
            DetectorKind::Vllm(VllmDetectorKind::DualKeyGumbel {
                key_a,
                key_b,
                alpha,
                context,
            }) => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.windows(&tokens);

                let (count, score) = accumulate_scores(windows, |context, token| {
                    let s_a = DetectorKind::vllm_gumbel_score(*key_a, context, token as u32);
                    let s_b = DetectorKind::vllm_gumbel_score(*key_b, context, token as u32);
                    (1.0 - alpha) * s_a + alpha * s_b
                });
                Evaluation::new(count, score, vllm_dual_key_p_value(*alpha, score, count))
            }

            // SGLang
            DetectorKind::Sglang(SglangDetectorKind::Gumbel { key, context }) => {
                let (tokens, prompt_len) =
                    context.prepare_inputs(token_ids, prompt_token_ids.unwrap_or_default());
                let windows = context.windows(&tokens, prompt_len);

                gumbel_result(accumulate_scores(windows, |context, token| {
                    let context_hash = murmur3_words(context);
                    DetectorKind::sglang_gumbel_score(*key, context_hash, token)
                }))
            }
            DetectorKind::Sglang(SglangDetectorKind::DualKeyGumbel {
                key_a,
                key_b,
                mixing_probability,
                context,
            }) => {
                let (tokens, prompt_len) =
                    context.prepare_inputs(token_ids, prompt_token_ids.unwrap_or_default());
                let windows = context.windows(&tokens, prompt_len);
                let mixing_threshold = (*mixing_probability * 2_f64.powi(32)) as u32;
                gumbel_result(accumulate_scores(windows, |context, token| {
                    let context_hash = murmur3_words(context);
                    let coin = position_coin(*key_a, *key_b, context_hash);
                    let key = if coin < mixing_threshold {
                        *key_a
                    } else {
                        *key_b
                    };
                    DetectorKind::sglang_gumbel_score(key, context_hash, token)
                }))
            }
            DetectorKind::Sglang(SglangDetectorKind::SynthId {
                keys,
                hash_iv,
                context,
            }) => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.scored_windows(&tokens, *hash_iv);
                let (count, score) = accumulate_scores(windows, |context_hash, token| {
                    crate::synthid::synthid_score(context_hash, token, keys)
                });
                Evaluation::new(
                    count,
                    score,
                    binomial_survival(score as usize, count * keys.len()),
                )
            }

            // Transformers
            DetectorKind::Transformers(detector) => detector.evaluate(token_ids),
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
            DetectorKind::TensorRtLlm(_) | DetectorKind::Transformers(_) => {
                eval.p_value < self.threshold
            }
            DetectorKind::Sglang(_) | DetectorKind::Vllm(_) => eval.p_value <= self.threshold,
        };
        Detection::new(eval, is_watermarked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SglangPrf, SglangRelease, VllmPrf, VllmProfile, VllmRelease};

    #[test]
    fn synthid_rejects_invalid_settings() {
        let key_count = ConfigError::OutOfRange {
            parameter: ConfigParameter::NumKeys,
            min: 1,
            max: 64,
        };
        let ngram = ConfigError::OutOfRange {
            parameter: ConfigParameter::NgramLen,
            min: 2,
            max: 17,
        };
        let history = ConfigError::OutOfRange {
            parameter: ConfigParameter::ContextHistorySize,
            min: 1,
            max: 2048,
        };
        for (keys, ngram_len, context_history_size, expected) in [
            (vec![], 5, 1024, key_count),
            ((0..65).collect(), 5, 1024, key_count),
            (vec![-1, 0, -1], 5, 1024, ConfigError::DuplicateSynthIdKeys),
            (vec![1], 1, 1024, ngram),
            (vec![1], 18, 1024, ngram),
            (vec![1], 5, 0, history),
            (vec![1], 5, 2049, history),
        ] {
            let profile = Profile::Sglang(SglangProfile {
                release: SglangRelease::V1_0_1,
                algorithm: SglangAlgorithm::SynthId {
                    keys,
                    ngram_len,
                    context_history_size,
                    skip_first_ngram_calls: false,
                },
                threshold: 0.01,
            });
            assert_eq!(
                WatermarkDetector::from_profile(&profile).err(),
                Some(BuildError::Config(expected))
            );
        }
    }

    fn sglang_dual_detector(mixing_probability: f64) -> Result<WatermarkDetector, BuildError> {
        WatermarkDetector::from_profile(&Profile::Sglang(SglangProfile {
            release: SglangRelease::V1_0_1,
            algorithm: SglangAlgorithm::DualKeyGumbel {
                prf: SglangPrf::MurmurHash3,
                key_a: 42,
                key_b: 0x8000_0000_0000_002B,
                mixing_probability,
                context_window: 2,
                max_contexts: 4096,
            },
            threshold: 0.01,
        }))
    }

    #[test]
    fn sglang_mixing_probability_requires_open_unit_interval() {
        for p in [
            f64::NEG_INFINITY,
            -0.1,
            0.0,
            1.0,
            1.1,
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(
                matches!(
                    sglang_dual_detector(p),
                    Err(BuildError::Config(ConfigError::InvalidOpenProbability {
                        parameter: ConfigParameter::MixingProbability
                    }))
                ),
                "p={p}"
            );
        }
        for p in [f64::EPSILON, 0.5, 1.0 - f64::EPSILON] {
            assert!(sglang_dual_detector(p).is_ok(), "p={p}");
        }
    }

    #[test]
    fn sglang_selects_key_b_at_the_exact_coin_threshold() {
        // Upstream position_coin for prompt [7, 11] and the keys above.
        let coin = f64::from(0xF001_DBB7_u32);
        let score = |threshold: f64| {
            sglang_dual_detector(threshold / 2_f64.powi(32))
                .unwrap()
                .detect_with_prompt(&[13], &[7, 11])
                .score
        };
        let key_score = |key| DetectorKind::sglang_gumbel_score(key, 0x27ED_2B40, 13);
        assert_eq!(score(coin), key_score(0x8000_0000_0000_002B));
        assert_eq!(score(coin + 0.75), key_score(0x8000_0000_0000_002B));
        assert_eq!(score(coin + 1.0), key_score(42));
    }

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
    ) -> Result<WatermarkDetector, ConfigError> {
        WatermarkDetector::new(
            DetectorKind::Vllm(VllmDetectorKind::Gumbel {
                key: 42,
                context: VllmContextPolicy {
                    context_width,
                    deduplicate_contexts,
                },
            }),
            threshold,
        )
    }

    #[test]
    fn test_invalid_context_width() {
        assert!(matches!(
            create_gumbel_detector(true, 0.01, 0),
            Err(ConfigError::Zero {
                parameter: ConfigParameter::ContextWidth
            })
        ));
    }

    #[test]
    fn test_invalid_threshold() {
        for threshold in [0.0, 1.0, f64::NAN] {
            assert!(matches!(
                create_gumbel_detector(true, threshold, 2),
                Err(ConfigError::InvalidOpenProbability {
                    parameter: ConfigParameter::Threshold
                })
            ));
        }
    }

    #[test]
    fn test_evaluate() {
        let detector = create_gumbel_detector(true, 0.01, 2).unwrap();
        let output = detector.evaluate(&[7, 11, 13, 7, 11, 17], None);
        assert_eq!(output.num_scored_tokens, 5);
        assert_eq!(output.score, 3.6035536941461612);
        assert_eq!(output.p_value, 0.7057587701966649);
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
        let Some(DetectionDetails::RedGreen {
            num_green_tokens,
            green_fraction,
        }) = detection.details
        else {
            panic!("Expected Red-Green statistics");
        };
        assert_eq!(num_green_tokens, 1);
        assert_eq!(green_fraction, Some(0.25));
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
