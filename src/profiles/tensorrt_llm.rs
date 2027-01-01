use super::{Engine, ResolveError, Version, VersionParseError};
use std::{fmt, str::FromStr};

/// Which contexts TensorRT-LLM searches for repeated token sequences.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum TensorRtLlmDeduplication {
    /// Score repeated contexts.
    #[strum(serialize = "none")]
    None,
    /// Search for repeated contexts within the current completion.
    #[strum(serialize = "single_turn")]
    SingleTurn,
    /// Also search the prompt and skip the first `context_width` completion tokens.
    #[strum(serialize = "all")]
    All,
}

/// An exact TensorRT-LLM release. [`crate::resolve`] checks profile compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorRtLlmRelease {
    /// Upstream version, including the patch and any release candidate number.
    pub version: Version,
}

impl TensorRtLlmRelease {
    /// TensorRT-LLM 1.4.0 release candidate 7.
    pub const V1_4_0_RC7: Self = Self {
        version: Version::rc(1, 4, 0, 7),
    };

    /// Returns the upstream Git commit recorded for this exact release, if known.
    pub const fn commit(self) -> Option<&'static str> {
        match self {
            Self::V1_4_0_RC7 => Some("d420e3d96405f6ed673a17a50030a7f0f5aca593"),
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
impl fmt::Display for TensorRtLlmRelease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.version.fmt(f)
    }
}

/// Parses the same syntax as [`Version`], including unsupported releases.
impl FromStr for TensorRtLlmRelease {
    type Err = VersionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self {
            version: Version::from_str(s)?,
        })
    }
}

/// TensorRT-LLM pseudorandom functions supported by the profile registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum TensorRtLlmPrf {
    /// Philox4x32-10 seeded from the watermark key and preceding token IDs.
    #[strum(serialize = "philox")]
    Philox,
}

/// TensorRT-LLM watermarking schemes identified by algorithm and PRF semantics.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorRtLlmSchemeId {
    /// Single-key Gumbel-max with the TensorRT-LLM Philox PRF (`gumbel`).
    GumbelPhiloxV1,
    /// Dual-key Gumbel-max with a derived secondary key (`gumbel_dual_key`).
    /// The detector tests the primary key alone and both keys together.
    GumbelDualKeyPhiloxV1,
}

/// TensorRT-LLM watermarking algorithms. Both variants use the configured
/// primary key. Dual-key detection derives the secondary key internally.
#[non_exhaustive]
#[derive(Clone, PartialEq, strum::Display)]
pub enum TensorRtLlmAlgorithm {
    /// Single-key Gumbel-max.
    #[strum(serialize = "gumbel")]
    Gumbel {
        /// Pseudorandom function used during generation.
        prf: TensorRtLlmPrf,
        /// Primary watermark key.
        #[cfg_attr(alef, alef(sensitive))]
        key: u64,
        /// Number of preceding tokens in each context, in `1..=64`.
        context_width: usize,
        /// Which contexts to check for repeats.
        deduplicate_contexts: TensorRtLlmDeduplication,
        /// Positive history length in positions, or `None` for unlimited history.
        deduplicate_contexts_max_history: Option<usize>,
    },
    /// Dual-key Gumbel-max. Detection does not require the generation parameter `alpha`.
    #[strum(serialize = "gumbel_dual_key")]
    GumbelDualKey {
        /// Pseudorandom function used during generation.
        prf: TensorRtLlmPrf,
        /// Primary watermark key, also used to derive the secondary key.
        #[cfg_attr(alef, alef(sensitive))]
        key: u64,
        /// Number of preceding tokens in each context, in `1..=64`.
        context_width: usize,
        /// Which contexts to check for repeats.
        deduplicate_contexts: TensorRtLlmDeduplication,
        /// Positive history length in positions, or `None` for unlimited history.
        deduplicate_contexts_max_history: Option<usize>,
    },
}

impl std::fmt::Debug for TensorRtLlmAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gumbel {
                prf,
                context_width,
                deduplicate_contexts,
                deduplicate_contexts_max_history,
                ..
            }
            | Self::GumbelDualKey {
                prf,
                context_width,
                deduplicate_contexts,
                deduplicate_contexts_max_history,
                ..
            } => f
                .debug_struct(&self.to_string())
                .field("prf", prf)
                .field("key", &"[REDACTED]")
                .field("context_width", context_width)
                .field("deduplicate_contexts", deduplicate_contexts)
                .field(
                    "deduplicate_contexts_max_history",
                    deduplicate_contexts_max_history,
                )
                .finish(),
        }
    }
}

/// Settings for token IDs or text generated by TensorRT-LLM.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorRtLlmProfile {
    /// TensorRT-LLM release used for generation.
    pub release: TensorRtLlmRelease,
    /// Algorithm and context settings used for generation.
    pub algorithm: TensorRtLlmAlgorithm,
    /// Declare a watermark when the p-value is strictly below this value in (0, 1).
    pub threshold: f64,
}

impl TensorRtLlmProfile {
    /// Select the TensorRT-LLM scheme for this release, algorithm, and PRF.
    ///
    /// # Errors
    ///
    /// Returns [`ResolveError::UnsupportedRelease`] for unsupported versions.
    pub(crate) fn resolve(&self) -> Result<TensorRtLlmSchemeId, ResolveError> {
        // Only this candidate has been verified while stable support is pending.
        if self.release != TensorRtLlmRelease::V1_4_0_RC7 {
            return Err(ResolveError::UnsupportedRelease {
                engine: Engine::TensorRtLlm,
                version: self.release.version,
            });
        }
        match &self.algorithm {
            TensorRtLlmAlgorithm::Gumbel {
                prf: TensorRtLlmPrf::Philox,
                ..
            } => Ok(TensorRtLlmSchemeId::GumbelPhiloxV1),
            TensorRtLlmAlgorithm::GumbelDualKey {
                prf: TensorRtLlmPrf::Philox,
                ..
            } => Ok(TensorRtLlmSchemeId::GumbelDualKeyPhiloxV1),
        }
    }
}
