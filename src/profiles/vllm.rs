use super::ResolveError;

/// vLLM releases supported by the profile registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmRelease {
    #[strum(serialize = "pr-70164-b5e5b3b")]
    /// Unreleased SynthID-Text snapshot from vLLM PR #70164.
    Pr70164B5e5b3b,
    #[strum(serialize = "0.30.0")]
    /// vLLM 0.30.0.
    V0_30_0,
    #[strum(serialize = "0.31.0")]
    /// vLLM 0.31.0.
    V0_31_0,
    #[strum(serialize = "0.32.0")]
    /// vLLM 0.32.0.
    V0_32_0,
    #[strum(serialize = "0.33.0")]
    /// vLLM 0.33.0.
    V0_33_0,
    #[strum(serialize = "0.34.0")]
    /// vLLM 0.34.0.
    V0_34_0,
    #[strum(serialize = "0.35.0")]
    /// vLLM 0.35.0.
    V0_35_0,
}

impl VllmRelease {
    /// Git commit of the upstream vLLM release.
    pub const fn commit(self) -> &'static str {
        match self {
            Self::V0_30_0 => "ced6857afa0ea7b2e3f0846a62e1394e90f15607",
            Self::V0_31_0 => "db9527a46873454610df6dbedf79a36d6bf1a7f6",
            Self::V0_32_0 => "5df63a7203cdb9328d824a27b682e77c7b9928be",
            Self::V0_33_0 => "4ba787ec9959e566d3b587a796dff07673324da5",
            Self::V0_34_0 => "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
            Self::V0_35_0 => "4cc0dd4cb95e7cbe783e2532778520cfda95b914",
            Self::Pr70164B5e5b3b => "b5e5b3bde122d857a444c9841206c96e9bbc8a51",
        }
    }
}

/// vLLM watermarking algorithms supported by the registry.
///
/// Display prints only the algorithm name. Construct each variant with the
/// settings used during generation.
///
/// ```
/// use crustmark::{VllmAlgorithm, VllmPrf};
///
/// let algorithm = VllmAlgorithm::DualKeyGumbel {
///     prf: VllmPrf::Philox,
///     key: 42,
///     alpha: 0.2,
///     context_width: 4,
///     deduplicate_contexts: true,
/// };
/// assert_eq!(algorithm.to_string(), "dual_key_gumbel");
/// ```
#[non_exhaustive]
#[derive(Clone, PartialEq, strum::Display)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    /// Gumbel-max watermarking.
    Gumbel {
        /// Pseudorandom function used during generation.
        prf: VllmPrf,
        /// Watermark key used during generation.
        key: u64,
        /// Number of preceding token IDs used as context. Must be positive.
        context_width: usize,
        /// Whether to score each distinct context only once.
        deduplicate_contexts: bool,
    },

    #[strum(serialize = "dual_key_gumbel")]
    /// Dual-key Gumbel-max using two keys derived from the master key.
    DualKeyGumbel {
        /// Pseudorandom function used during generation.
        prf: VllmPrf,
        /// Master key from which both watermark keys are derived.
        key: u64,
        /// Weight of key B in `0.0..=1.0`. Key A receives `1 - alpha`.
        /// The vLLM detector defaults to 0.2 in 0.30.0–0.31.0 and 0.1 in
        /// 0.32.0–0.35.0. Crustmark requires an explicit value.
        alpha: f64,
        /// Number of preceding token IDs used as context. Must be positive.
        context_width: usize,
        /// Whether to score each distinct context only once.
        deduplicate_contexts: bool,
    },

    #[strum(serialize = "synthid_text")]
    /// SynthID-Text tournament watermarking.
    SynthIdText {
        /// Pseudorandom function used during generation.
        prf: VllmPrf,
        /// Watermark key used during generation.
        key: u64,
        /// Tournament depth (1–32). vLLM defaults to 30.
        depth: u8,
        /// Number of preceding token IDs used as context. Must be positive.
        context_width: usize,
        /// Whether to score each distinct context only once.
        deduplicate_contexts: bool,
    },
}

// Keep watermark keys out of logs, including pretty-printed diagnostics.
impl std::fmt::Debug for VllmAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gumbel {
                prf,
                context_width,
                deduplicate_contexts,
                ..
            } => f
                .debug_struct("Gumbel")
                .field("prf", prf)
                .field("key", &"[REDACTED]")
                .field("context_width", context_width)
                .field("deduplicate_contexts", deduplicate_contexts)
                .finish(),
            Self::DualKeyGumbel {
                prf,
                alpha,
                context_width,
                deduplicate_contexts,
                ..
            } => f
                .debug_struct("DualKeyGumbel")
                .field("prf", prf)
                .field("key", &"[REDACTED]")
                .field("alpha", alpha)
                .field("context_width", context_width)
                .field("deduplicate_contexts", deduplicate_contexts)
                .finish(),
            Self::SynthIdText {
                prf,
                depth,
                context_width,
                deduplicate_contexts,
                ..
            } => f
                .debug_struct("SynthIdText")
                .field("prf", prf)
                .field("key", &"[REDACTED]")
                .field("depth", depth)
                .field("context_width", context_width)
                .field("deduplicate_contexts", deduplicate_contexts)
                .finish(),
        }
    }
}

/// vLLM PRFs supported by the registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmPrf {
    #[strum(serialize = "philox")]
    /// Philox PRF.
    Philox,
}

/// vLLM watermarking schemes supported by Crustmark.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VllmSchemeId {
    /// Gumbel-max with the Philox PRF.
    GumbelPhiloxV1,
    /// Dual-key Gumbel-max with the Philox PRF.
    DualKeyGumbelPhiloxV1,
    /// SynthID-Text with domain-separated Philox g-bits.
    SynthIdTextPhiloxV1,
}

/// Settings needed to match a vLLM watermarking deployment.
///
/// The release, algorithm, PRF, key, and context settings must match generation.
#[derive(Clone)]
pub struct VllmProfile {
    /// Inference engine and release.
    pub release: VllmRelease,
    /// Watermarking algorithm used during generation.
    pub algorithm: VllmAlgorithm,
    /// Maximum p-value classified as watermarked; must be strictly between 0 and 1.
    pub threshold: f64,
}

impl VllmProfile {
    /// Select the vLLM scheme for this release, algorithm, and PRF.
    pub(crate) fn resolve(&self) -> Result<VllmSchemeId, ResolveError> {
        match self.release {
            VllmRelease::V0_30_0
            | VllmRelease::V0_31_0
            | VllmRelease::V0_32_0
            | VllmRelease::V0_33_0
            | VllmRelease::V0_34_0
            | VllmRelease::V0_35_0 => match &self.algorithm {
                VllmAlgorithm::Gumbel {
                    prf: VllmPrf::Philox,
                    ..
                } => Ok(VllmSchemeId::GumbelPhiloxV1),
                VllmAlgorithm::DualKeyGumbel {
                    prf: VllmPrf::Philox,
                    ..
                } => Ok(VllmSchemeId::DualKeyGumbelPhiloxV1),
                VllmAlgorithm::SynthIdText { .. } => Err(ResolveError::UnsupportedProfile),
            },
            VllmRelease::Pr70164B5e5b3b => match &self.algorithm {
                VllmAlgorithm::SynthIdText {
                    prf: VllmPrf::Philox,
                    ..
                } => Ok(VllmSchemeId::SynthIdTextPhiloxV1),
                _ => Err(ResolveError::UnsupportedProfile),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formatting_redacts_keys() {
        let gumbel = VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 2,
            deduplicate_contexts: true,
        };
        let dual = VllmAlgorithm::DualKeyGumbel {
            prf: VllmPrf::Philox,
            key: 42,
            alpha: 0.1,
            context_width: 2,
            deduplicate_contexts: true,
        };
        assert_eq!(gumbel.to_string(), "gumbel");
        assert_eq!(dual.to_string(), "dual_key_gumbel");
        for algorithm in [gumbel, dual] {
            for debug in [format!("{algorithm:?}"), format!("{algorithm:#?}")] {
                assert!(debug.contains("[REDACTED]"));
                assert!(!debug.contains("42") && !debug.contains("43"));
            }
        }
    }

    #[test]
    fn dual_key_gumbel_resolves_across_releases() {
        for release in [
            VllmRelease::V0_30_0,
            VllmRelease::V0_31_0,
            VllmRelease::V0_32_0,
            VllmRelease::V0_33_0,
            VllmRelease::V0_34_0,
            VllmRelease::V0_35_0,
        ] {
            for alpha in [0.0, 0.1, 0.2, 0.5, 0.8, 1.0] {
                let profile = VllmProfile {
                    release,
                    algorithm: VllmAlgorithm::DualKeyGumbel {
                        prf: VllmPrf::Philox,
                        key: 42,
                        alpha,
                        context_width: 2,
                        deduplicate_contexts: true,
                    },
                    threshold: 0.01,
                };
                assert_eq!(
                    profile.resolve(),
                    Ok(VllmSchemeId::DualKeyGumbelPhiloxV1),
                    "vLLM {release}, alpha={alpha}"
                );
            }
        }
    }
}
