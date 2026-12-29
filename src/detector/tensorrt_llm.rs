use super::Evaluation;
use crate::context::TensorRtLlmContextPolicy;
use crate::prf::tensorrt_llm::{context_seed, philox_uniform, secondary_key};
use crate::statistics::gamma_survival_integer_shape;
use crate::{
    BuildError, ConfigParameter, TensorRtLlmAlgorithm, TensorRtLlmProfile, TensorRtLlmSchemeId,
};

/// Scoring keys and validated context policy for TensorRT-LLM Gumbel detection.
pub(super) struct TensorRtLlmDetector {
    primary: u64,
    secondary: Option<u64>,
    context: TensorRtLlmContextPolicy,
}

impl TensorRtLlmDetector {
    /// Derives the secondary key for dual-key profiles and checks the context
    /// width and history limit before validating the decision threshold.
    pub(super) fn from_profile(profile: &TensorRtLlmProfile) -> Result<Self, BuildError> {
        let (TensorRtLlmAlgorithm::Gumbel {
            key,
            context_width,
            deduplicate_contexts,
            deduplicate_contexts_max_history,
            ..
        }
        | TensorRtLlmAlgorithm::GumbelDualKey {
            key,
            context_width,
            deduplicate_contexts,
            deduplicate_contexts_max_history,
            ..
        }) = &profile.algorithm;
        let secondary = match profile.resolve()? {
            TensorRtLlmSchemeId::GumbelPhiloxV1 => None,
            TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1 => Some(secondary_key(*key)),
        };
        let detector = Self {
            primary: *key,
            secondary,
            context: TensorRtLlmContextPolicy {
                context_width: *context_width,
                deduplicate_contexts: *deduplicate_contexts,
                deduplicate_contexts_max_history: *deduplicate_contexts_max_history,
            },
        };

        detector.context.validate()?;
        ConfigParameter::Threshold.validate_open_probability(profile.threshold)?;
        Ok(detector)
    }

    /// Scores completion tokens using the available prompt context. Dual-key
    /// evaluation reports the winning score per key and a corrected p-value.
    pub(super) fn evaluate(&self, ids: &[u32], prompt: Option<&[u32]>) -> Evaluation {
        let (tokens, first) = self.context.prepare_inputs(ids, prompt);
        let windows = self.context.windows(&tokens, first, prompt);
        let mut count = 0;
        let mut primary = 0.0;
        let mut secondary = 0.0;
        for (_, context, token) in windows {
            count += 1;
            primary += score(self.primary, context, token);
            if let Some(key) = self.secondary {
                secondary += score(key, context, token);
            }
        }
        let p_primary = gamma_survival_integer_shape(primary, count);
        if self.secondary.is_none() || count == 0 {
            return Evaluation::new(count, primary, p_primary);
        }

        // NVIDIA tests the primary key alone and both keys together. Report
        // the winning test's score per key and correct for the two tests.
        let combined = primary + secondary;
        let p_both = gamma_survival_integer_shape(combined, 2 * count);
        let (score, p) = if p_primary <= p_both {
            (primary, p_primary)
        } else {
            (0.5 * combined, p_both)
        };
        Evaluation::new(count, score, (2.0 * p).min(1.0))
    }
}

fn score(key: u64, context: &[u32], token: u32) -> f64 {
    let uniform = philox_uniform(context_seed(key, context), token);
    -f64::from(-uniform).ln_1p()
}
