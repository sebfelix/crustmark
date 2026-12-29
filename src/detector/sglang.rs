use super::{Evaluation, accumulate_scores, gumbel_result};
use crate::context::SglangGumbelContextPolicy;
use crate::prf::murmur3::{murmur3_words, position_coin, watermark_hash};
use crate::statistics::binomial_survival;
use crate::synthid::{SglangSynthIdContextPolicy, compute_hash_iv, synthid_score};
use crate::{
    BuildError, ConfigError, ConfigParameter, ResolveError, SglangAlgorithm, SglangProfile,
    SglangSchemeId,
};

/// Scoring keys and context rules for SGLang Gumbel and SynthID detection.
pub(super) enum SglangDetector {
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

impl SglangDetector {
    /// Resolves the scheme and validates its settings before the decision
    /// threshold. SynthID validates the keys while deriving the hash IV.
    pub(super) fn from_profile(profile: &SglangProfile) -> Result<Self, BuildError> {
        let detector = match (profile.resolve()?, &profile.algorithm) {
            (
                SglangSchemeId::GumbelMurmurHash3V1,
                SglangAlgorithm::Gumbel {
                    key,
                    context_window,
                    max_contexts,
                    ..
                },
            ) => Self::Gumbel {
                key: *key,
                context: SglangGumbelContextPolicy {
                    context_window: *context_window,
                    max_contexts: *max_contexts,
                },
            },
            (
                SglangSchemeId::DualKeyGumbelMurmurHash3V1,
                SglangAlgorithm::DualKeyGumbel {
                    key_a,
                    key_b,
                    mixing_probability,
                    context_window,
                    max_contexts,
                    ..
                },
            ) => Self::DualKeyGumbel {
                key_a: *key_a,
                key_b: *key_b,
                mixing_probability: *mixing_probability,
                context: SglangGumbelContextPolicy {
                    context_window: *context_window,
                    max_contexts: *max_contexts,
                },
            },
            (
                SglangSchemeId::SynthIdV1,
                SglangAlgorithm::SynthId {
                    keys,
                    ngram_len,
                    context_history_size,
                    skip_first_ngram_calls,
                },
            ) => {
                let hash_iv = compute_hash_iv(keys)?;
                Self::SynthId {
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

        detector.validate()?;
        ConfigParameter::Threshold.validate_open_probability(profile.threshold)?;
        Ok(detector)
    }

    /// Checks the context policy before the optional dual-key mixing probability.
    fn validate(&self) -> Result<(), ConfigError> {
        match self {
            Self::Gumbel { context, .. } => {
                context.validate()?;
            }
            Self::DualKeyGumbel {
                mixing_probability,
                context,
                ..
            } => {
                context.validate()?;
                ConfigParameter::MixingProbability
                    .validate_open_probability(*mixing_probability)?;
            }
            Self::SynthId { context, .. } => context.validate()?,
        }

        Ok(())
    }

    /// Both Gumbel variants use the prompt as initial context. Dual-key Gumbel
    /// selects one key per context. SynthID ignores the prompt and counts set
    /// bits across all keys at eligible positions.
    pub(super) fn evaluate(
        &self,
        token_ids: &[u32],
        prompt_token_ids: Option<&[u32]>,
    ) -> Evaluation {
        match self {
            Self::Gumbel { key, context } => {
                let (tokens, prompt_len) =
                    context.prepare_inputs(token_ids, prompt_token_ids.unwrap_or_default());
                let windows = context.windows(&tokens, prompt_len);

                gumbel_result(accumulate_scores(windows, |context, token| {
                    let context_hash = murmur3_words(context);
                    gumbel_score(*key, context_hash, token)
                }))
            }
            Self::DualKeyGumbel {
                key_a,
                key_b,
                mixing_probability,
                context,
            } => {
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
                    gumbel_score(key, context_hash, token)
                }))
            }
            Self::SynthId {
                keys,
                hash_iv,
                context,
            } => {
                let tokens = context.prepare_inputs(token_ids);
                let windows = context.scored_windows(&tokens, *hash_iv);
                let (count, score) = accumulate_scores(windows, |context_hash, token| {
                    synthid_score(context_hash, token, keys)
                });
                Evaluation::new(
                    count,
                    score,
                    binomial_survival(score as usize, count * keys.len()),
                )
            }
        }
    }
}

/// Converts the 32-bit watermark hash to a uniform value in (0, 1)
/// and returns the corresponding unit-rate exponential score.
fn gumbel_score(key: u64, context_hash: u32, token_id: u32) -> f64 {
    let hash = watermark_hash(key, context_hash, token_id);
    let uniform = (f64::from(hash) + 0.5) / 2_f64.powi(32);
    -(-uniform).ln_1p()
}

#[cfg(test)]
mod tests {
    use super::{SglangDetector, gumbel_score};
    use crate::{
        BuildError, ConfigError, ConfigParameter, Profile, SglangAlgorithm, SglangPrf,
        SglangProfile, SglangRelease, WatermarkDetector,
    };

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
            // Key validation precedes both context checks.
            (vec![1, 1], 1, 0, ConfigError::DuplicateSynthIdKeys),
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

    #[test]
    fn gumbel_checks_context_before_mixing_probability_and_threshold() {
        for algorithm in [
            SglangAlgorithm::Gumbel {
                prf: SglangPrf::MurmurHash3,
                key: 42,
                context_window: 0,
                max_contexts: 4096,
            },
            SglangAlgorithm::DualKeyGumbel {
                prf: SglangPrf::MurmurHash3,
                key_a: 42,
                key_b: 43,
                mixing_probability: 0.0,
                context_window: 0,
                max_contexts: 4096,
            },
        ] {
            let profile = SglangProfile {
                release: SglangRelease::V1_0_1,
                algorithm,
                threshold: 0.0,
            };
            assert_eq!(
                SglangDetector::from_profile(&profile).err(),
                Some(BuildError::Config(ConfigError::OutOfRange {
                    parameter: ConfigParameter::ContextWindow,
                    min: 1,
                    max: 64,
                }))
            );
        }
    }

    #[test]
    fn sglang_rejects_invalid_threshold_with_valid_settings() {
        let profile = SglangProfile {
            release: SglangRelease::V1_0_1,
            algorithm: SglangAlgorithm::Gumbel {
                prf: SglangPrf::MurmurHash3,
                key: 42,
                context_window: 2,
                max_contexts: 4096,
            },
            threshold: f64::NAN,
        };
        assert_eq!(
            SglangDetector::from_profile(&profile).err(),
            Some(BuildError::Config(ConfigError::InvalidOpenProbability {
                parameter: ConfigParameter::Threshold,
            }))
        );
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
        let key_score = |key| gumbel_score(key, 0x27ED_2B40, 13);
        assert_eq!(score(coin), key_score(0x8000_0000_0000_002B));
        assert_eq!(score(coin + 0.75), key_score(0x8000_0000_0000_002B));
        assert_eq!(score(coin + 1.0), key_score(42));
    }
}
