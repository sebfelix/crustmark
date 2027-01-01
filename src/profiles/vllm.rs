use super::{Engine, ResolveError, Version, VersionParseError};
use std::{fmt, ops::Range, str::FromStr};

const SUPPORTED_RELEASES: Range<Version> = Version::new(0, 30, 0)..Version::new(0, 37, 0);

/// An exact vLLM release. [`crate::resolve`] checks profile compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VllmRelease {
    /// Upstream version, including the patch and any release candidate number.
    pub version: Version,
}

impl VllmRelease {
    /// vLLM 0.30.0.
    pub const V0_30_0: Self = Self {
        version: Version::new(0, 30, 0),
    };
    /// vLLM 0.31.0.
    pub const V0_31_0: Self = Self {
        version: Version::new(0, 31, 0),
    };
    /// vLLM 0.32.0.
    pub const V0_32_0: Self = Self {
        version: Version::new(0, 32, 0),
    };
    /// vLLM 0.33.0.
    pub const V0_33_0: Self = Self {
        version: Version::new(0, 33, 0),
    };
    /// vLLM 0.34.0.
    pub const V0_34_0: Self = Self {
        version: Version::new(0, 34, 0),
    };
    /// vLLM 0.35.0.
    pub const V0_35_0: Self = Self {
        version: Version::new(0, 35, 0),
    };
    /// vLLM 0.36.0.
    pub const V0_36_0: Self = Self {
        version: Version::new(0, 36, 0),
    };
}

impl VllmRelease {
    /// Returns the upstream Git commit recorded for this exact release, if known.
    pub const fn commit(self) -> Option<&'static str> {
        match self {
            Self::V0_30_0 => Some("ced6857afa0ea7b2e3f0846a62e1394e90f15607"),
            Self::V0_31_0 => Some("db9527a46873454610df6dbedf79a36d6bf1a7f6"),
            Self::V0_32_0 => Some("5df63a7203cdb9328d824a27b682e77c7b9928be"),
            Self::V0_33_0 => Some("4ba787ec9959e566d3b587a796dff07673324da5"),
            Self::V0_34_0 => Some("62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"),
            Self::V0_35_0 => Some("4cc0dd4cb95e7cbe783e2532778520cfda95b914"),
            Self::V0_36_0 => Some("770a0d5eab903ce8c34f7fd24334cb190dabae94"),
            _ => None,
        }
    }

    /// Parses an exact version without checking profile compatibility.
    /// Use [`crate::resolve`] to check support.
    ///
    /// # Errors
    ///
    /// Returns [`VersionParseError`] if the input is not a valid [`Version`].
    pub fn parse(s: &str) -> Result<Self, VersionParseError> {
        s.parse()
    }
}

/// Formats the exact upstream version, including any release candidate suffix.
impl fmt::Display for VllmRelease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.version.fmt(f)
    }
}

/// Parses the same syntax as [`Version`], including unsupported releases.
impl FromStr for VllmRelease {
    type Err = VersionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self {
            version: Version::from_str(s)?,
        })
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
        #[cfg_attr(alef, alef(sensitive))]
        key: u64,
        /// Number of preceding token IDs used as context. Crustmark accepts `1..=256`.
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
        #[cfg_attr(alef, alef(sensitive))]
        key: u64,
        /// Weight of key B in `0.0..=1.0`. Key A receives `1 - alpha`.
        /// The vLLM detector defaults to 0.2 in 0.30.0–0.31.0 and 0.1 in
        /// 0.32.0–0.36.0. Crustmark requires an explicit value.
        alpha: f64,
        /// Number of preceding token IDs used as context. Crustmark accepts `1..=256`.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VllmSchemeId {
    /// Gumbel-max with the Philox PRF.
    GumbelPhiloxV1,
    /// Dual-key Gumbel-max with the Philox PRF.
    DualKeyGumbelPhiloxV1,
}

/// Settings needed to match a vLLM watermarking deployment.
///
/// The release, algorithm, PRF, key, and context settings must match generation.
#[derive(Debug, Clone, PartialEq)]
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
    ///
    /// # Errors
    ///
    /// Returns [`ResolveError::UnsupportedRelease`] for unsupported versions.
    pub(crate) fn resolve(&self) -> Result<VllmSchemeId, ResolveError> {
        if !self.release.version.in_stable_range(SUPPORTED_RELEASES) {
            return Err(ResolveError::UnsupportedRelease {
                engine: Engine::Vllm,
                version: self.release.version,
            });
        }

        match &self.algorithm {
            VllmAlgorithm::Gumbel {
                prf: VllmPrf::Philox,
                ..
            } => Ok(VllmSchemeId::GumbelPhiloxV1),
            VllmAlgorithm::DualKeyGumbel {
                prf: VllmPrf::Philox,
                ..
            } => Ok(VllmSchemeId::DualKeyGumbelPhiloxV1),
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
            VllmRelease::V0_36_0,
            VllmRelease::parse("0.36.42").unwrap(),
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
