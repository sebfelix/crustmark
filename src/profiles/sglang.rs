use super::ResolveError;

/// SGLang releases supported by the profile registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum SglangRelease {
    #[strum(serialize = "0.5.22")]
    /// SGLang 0.5.22.
    V0_5_22,
    #[strum(serialize = "0.5.23")]
    /// SGLang 0.5.23.
    V0_5_23,
    #[strum(serialize = "1.0.0")]
    /// SGLang 1.0.0.
    V1_0_0,
    #[strum(serialize = "1.0.1")]
    /// SGLang 1.0.1.
    V1_0_1,
}

impl SglangRelease {
    /// Git commit of the upstream SGLang release.
    pub const fn commit(self) -> &'static str {
        match self {
            Self::V0_5_22 => "baa9befa381511cd4d56f83980951e5a45fffc6d",
            Self::V0_5_23 => "297e54fd105e974cdf401e5b4d20253a22c16f90",
            Self::V1_0_0 => "168f85b3a1d85935da845cef2dd7fdd777329db1",
            Self::V1_0_1 => "48602b700b00aab999a28a1925c8012bec4c604a",
        }
    }
}

/// SGLang watermarking algorithms supported by the registry.
///
/// ```
/// use crustmark::{SglangAlgorithm, SglangPrf};
///
/// let algorithm = SglangAlgorithm::Gumbel {
///     prf: SglangPrf::MurmurHash3,
///     key: 42,
///     context_window: 4,
///     max_contexts: 4096,
/// };
/// assert_eq!(algorithm.to_string(), "gumbel");
/// ```
#[non_exhaustive]
#[derive(Clone, PartialEq, strum::Display)]
#[cfg_attr(feature = "bindings", derive(serde::Serialize, serde::Deserialize))]
pub enum SglangAlgorithm {
    #[strum(serialize = "gumbel")]
    /// Gumbel-max watermarking.
    Gumbel {
        /// Pseudorandom function used during generation.
        prf: SglangPrf,
        /// Watermark key used during generation.
        #[cfg_attr(alef, alef(sensitive))]
        key: u64,
        /// Number of preceding tokens used as context, in `1..=64`. SGLang defaults to 4.
        context_window: usize,
        /// Maximum number of distinct contexts to score, in `1..=4096`. SGLang defaults to 4096.
        max_contexts: usize,
    },

    #[strum(serialize = "dual_key_gumbel")]
    /// Dual-key Aaronson-Gumbel selects one key per distinct context.
    DualKeyGumbel {
        /// Pseudorandom function used during generation.
        prf: SglangPrf,
        /// Key A, selected with probability `mixing_probability`.
        #[cfg_attr(alef, alef(sensitive))]
        key_a: u64,
        /// Key B, selected with probability `1 - mixing_probability`.
        #[cfg_attr(alef, alef(sensitive))]
        key_b: u64,
        /// Probability of selecting key A, strictly between zero and one.
        mixing_probability: f64,
        /// Number of preceding tokens used as context, in `1..=64`. SGLang defaults to 4.
        context_window: usize,
        /// Maximum number of distinct contexts to score, in `1..=4096`. SGLang defaults to 4096.
        max_contexts: usize,
    },

    #[strum(serialize = "synthid")]
    /// SynthID tournament watermarking, configured as `synthid` in SGLang.
    SynthId {
        /// Between 1 and 64 distinct layer keys, in generation order.
        #[cfg_attr(alef, alef(sensitive))]
        keys: Vec<i64>,
        /// Number of tokens in each n-gram, including the scored token, in `2..=17`.
        /// SGLang defaults to 5.
        ngram_len: usize,
        /// Number of recent context hashes retained to detect repeats, in `1..=2048`.
        /// SGLang defaults to 1024.
        context_history_size: usize,
        /// Skip the first `ngram_len - 1` tokens when scoring and recording contexts.
        /// SGLang defaults to `false`.
        skip_first_ngram_calls: bool,
    },
}

// Keep watermark keys out of logs, including pretty-printed diagnostics.
impl std::fmt::Debug for SglangAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gumbel {
                prf,
                context_window,
                max_contexts,
                ..
            } => f
                .debug_struct("Gumbel")
                .field("prf", prf)
                .field("key", &"[REDACTED]")
                .field("context_window", context_window)
                .field("max_contexts", max_contexts)
                .finish(),
            Self::DualKeyGumbel {
                prf,
                mixing_probability,
                context_window,
                max_contexts,
                ..
            } => f
                .debug_struct("DualKeyGumbel")
                .field("prf", prf)
                .field("key_a", &"[REDACTED]")
                .field("key_b", &"[REDACTED]")
                .field("mixing_probability", mixing_probability)
                .field("context_window", context_window)
                .field("max_contexts", max_contexts)
                .finish(),
            Self::SynthId {
                ngram_len,
                context_history_size,
                skip_first_ngram_calls,
                ..
            } => f
                .debug_struct("SynthId")
                .field("keys", &"[REDACTED]")
                .field("ngram_len", ngram_len)
                .field("context_history_size", context_history_size)
                .field("skip_first_ngram_calls", skip_first_ngram_calls)
                .finish(),
        }
    }
}

/// SGLang PRFs supported by the registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
#[cfg_attr(feature = "bindings", derive(serde::Serialize, serde::Deserialize))]
pub enum SglangPrf {
    #[strum(serialize = "murmur3")]
    /// MurmurHash3 PRF.
    MurmurHash3,
}

/// SGLang watermarking schemes supported by Crustmark.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SglangSchemeId {
    /// Aaronson-Gumbel with MurmurHash3.
    GumbelMurmurHash3V1,
    /// Dual-key Aaronson-Gumbel with MurmurHash3.
    DualKeyGumbelMurmurHash3V1,
    /// SynthID with SGLang's signed 64-bit hashing and bounded context history.
    SynthIdV1,
}

/// Settings for detecting watermarks in tokens generated by SGLang.
///
/// Gumbel scores each distinct context once. Without prompt token IDs,
/// the first `context_window` generated tokens supply context only.
/// SynthID starts with a zero-filled context, ignores the prompt, and
/// checks for repeated contexts within a bounded history.
#[derive(Clone)]
pub struct SglangProfile {
    /// SGLang release used for generation.
    pub release: SglangRelease,
    /// Watermarking algorithm used during generation.
    pub algorithm: SglangAlgorithm,
    /// Maximum p-value Crustmark classifies as watermarked, strictly between zero and one.
    pub threshold: f64,
}

impl SglangProfile {
    /// Select the SGLang scheme for this release, algorithm, and PRF.
    pub(crate) fn resolve(&self) -> Result<SglangSchemeId, ResolveError> {
        match (self.release, &self.algorithm) {
            (
                SglangRelease::V0_5_22
                | SglangRelease::V0_5_23
                | SglangRelease::V1_0_0
                | SglangRelease::V1_0_1,
                SglangAlgorithm::Gumbel {
                    prf: SglangPrf::MurmurHash3,
                    ..
                },
            ) => Ok(SglangSchemeId::GumbelMurmurHash3V1),
            (
                SglangRelease::V0_5_22
                | SglangRelease::V0_5_23
                | SglangRelease::V1_0_0
                | SglangRelease::V1_0_1,
                SglangAlgorithm::DualKeyGumbel {
                    prf: SglangPrf::MurmurHash3,
                    ..
                },
            ) => Ok(SglangSchemeId::DualKeyGumbelMurmurHash3V1),
            (SglangRelease::V1_0_1, SglangAlgorithm::SynthId { .. }) => {
                Ok(SglangSchemeId::SynthIdV1)
            }
            _ => Err(ResolveError::UnsupportedProfile),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SglangAlgorithm, SglangPrf};

    #[test]
    fn formatting_redacts_keys() {
        let gumbel = SglangAlgorithm::Gumbel {
            prf: SglangPrf::MurmurHash3,
            key: 42,
            context_window: 4,
            max_contexts: 4096,
        };
        let dual = SglangAlgorithm::DualKeyGumbel {
            prf: SglangPrf::MurmurHash3,
            key_a: 42,
            key_b: 43,
            mixing_probability: 0.5,
            context_window: 4,
            max_contexts: 4096,
        };
        assert_eq!(gumbel.to_string(), "gumbel");
        assert_eq!(dual.to_string(), "dual_key_gumbel");
        let synthid = SglangAlgorithm::SynthId {
            keys: vec![-42, 43],
            ngram_len: 5,
            context_history_size: 1024,
            skip_first_ngram_calls: false,
        };
        for algorithm in [gumbel, dual, synthid] {
            for debug in [format!("{algorithm:?}"), format!("{algorithm:#?}")] {
                assert!(debug.contains("[REDACTED]"));
                assert!(!debug.contains("42") && !debug.contains("43"));
            }
        }
    }
}
