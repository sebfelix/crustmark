use super::{Evaluation, accumulate_scores, gumbel_result};
use crate::context::VllmContextPolicy;
use crate::key_derivation::{
    DUAL_KEY_GUMBEL_DOMAIN_A, DUAL_KEY_GUMBEL_DOMAIN_B, derive_domain_key,
};
use crate::prf::vllm::philox_word;
use crate::statistics::{gamma_survival, gamma_survival_integer_shape};
use crate::{
    BuildError, ConfigError, ConfigParameter, ResolveError, VllmAlgorithm, VllmProfile,
    VllmSchemeId,
};

/// Scoring keys and context policy for vLLM Gumbel-max detection.
pub(super) enum VllmDetector {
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

impl VllmDetector {
    /// Resolves the scheme, derives both scoring keys for dual-key profiles
    /// and validates the algorithm settings before the decision threshold.
    pub(super) fn from_profile(profile: &VllmProfile) -> Result<Self, BuildError> {
        let detector = match (profile.resolve()?, &profile.algorithm) {
            (
                VllmSchemeId::GumbelPhiloxV1,
                VllmAlgorithm::Gumbel {
                    key,
                    context_width,
                    deduplicate_contexts,
                    ..
                },
            ) => Self::Gumbel {
                key: *key,
                context: VllmContextPolicy {
                    context_width: *context_width,
                    deduplicate_contexts: *deduplicate_contexts,
                },
            },
            (
                VllmSchemeId::DualKeyGumbelPhiloxV1,
                VllmAlgorithm::DualKeyGumbel {
                    key,
                    alpha,
                    context_width,
                    deduplicate_contexts,
                    ..
                },
            ) => Self::DualKeyGumbel {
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

        detector.validate()?;
        ConfigParameter::Threshold.validate_open_probability(profile.threshold)?;
        Ok(detector)
    }

    /// Checks the context width first. Dual-key profiles also require alpha in [0, 1].
    fn validate(&self) -> Result<(), ConfigError> {
        match self {
            Self::Gumbel { context, .. } => {
                context.validate()?;
            }
            Self::DualKeyGumbel { alpha, context, .. } => {
                context.validate()?;
                ConfigParameter::Alpha.validate_probability(*alpha)?;
            }
        }

        Ok(())
    }

    /// Scores completion tokens using vLLM's own context padding.
    /// Both schemes ignore the prompt. Dual-key scoring weights key B by
    /// `alpha` and key A by `1 - alpha` at each scored position.
    pub(super) fn evaluate(
        &self,
        token_ids: &[u32],
        _prompt_token_ids: Option<&[u32]>,
    ) -> Evaluation {
        match self {
            Self::Gumbel { key, context } => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.windows(&tokens);

                gumbel_result(accumulate_scores(windows, |context, token| {
                    gumbel_score(*key, context, token as u32)
                }))
            }
            Self::DualKeyGumbel {
                key_a,
                key_b,
                alpha,
                context,
            } => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.windows(&tokens);

                let (count, score) = accumulate_scores(windows, |context, token| {
                    let s_a = gumbel_score(*key_a, context, token as u32);
                    let s_b = gumbel_score(*key_b, context, token as u32);
                    (1.0 - alpha) * s_a + alpha * s_b
                });
                Evaluation::new(count, score, dual_key_p_value(*alpha, score, count))
            }
        }
    }
}

/// Reproduces vLLM's single-precision Philox uniform before scoring in f64.
fn gumbel_score(key: u64, context: &[i64], token_id: u32) -> f64 {
    let philox_word = philox_word(key, context, token_id);
    let mantissa = philox_word >> 8;
    // 2^24 + 1 = 16_777_217
    let philox_uniform: f32 = ((mantissa + 1) as f64 / 16_777_217.0) as f32;
    -f64::from(-philox_uniform).ln_1p()
}

/// Uses the Gamma upper tail with the mean and variance of the weighted sum.
/// The Gamma distribution is exact for equal weights or a single active key.
fn dual_key_p_value(alpha: f64, score: f64, num_scored_tokens: usize) -> f64 {
    let variance = (1.0 - alpha).powi(2) + alpha.powi(2);
    let scaled_score = score / variance;
    let shape = num_scored_tokens as f64 / variance;
    if matches!(alpha, 0.0 | 0.5 | 1.0) {
        gamma_survival_integer_shape(scaled_score, shape.round() as usize)
    } else {
        gamma_survival(scaled_score, shape)
    }
}
