use std::str::FromStr;

/// Inference engine and release that produced the text.
#[non_exhaustive]
pub enum ProviderRelease {
    /// A vLLM release.
    Vllm(VllmRelease),
}

impl ProviderRelease {
    /// Git commit of the upstream engine release.
    pub const fn commit(&self) -> &'static str {
        match self {
            Self::Vllm(release) => release.commit(),
        }
    }
}

/// vLLM releases supported by the profile registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmRelease {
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
        }
    }
}

/// Provider-specific watermarking algorithm.
#[non_exhaustive]
pub enum WatermarkingAlgorithm {
    /// A vLLM watermarking algorithm.
    Vllm(VllmAlgorithm),
}

/// vLLM watermarking algorithms supported by the registry.
///
/// Display prints only the vLLM algorithm name. Parsing accepts `"gumbel"`.
/// Construct [`Self::DualKeyGumbel`] explicitly because its name omits `alpha`.
///
/// ```
/// use crustmark::VllmAlgorithm;
///
/// let algorithm = VllmAlgorithm::DualKeyGumbel { alpha: 0.2 };
/// assert_eq!(algorithm.to_string(), "dual_key_gumbel");
/// assert!("dual_key_gumbel".parse::<VllmAlgorithm>().is_err());
/// assert_eq!("gumbel".parse(), Ok(VllmAlgorithm::Gumbel));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, strum::Display)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    /// Gumbel-max watermarking.
    Gumbel,

    #[strum(serialize = "dual_key_gumbel")]
    /// Dual-key Gumbel-max using two keys derived from [`Profile::key`].
    DualKeyGumbel {
        /// Weight of key B in `0.0..=1.0`. Key A receives `1 - alpha`.
        /// The vLLM detector defaults to 0.2 in 0.30.0–0.31.0 and 0.1 in
        /// 0.32.0–0.35.0. Crustmark requires an explicit value.
        alpha: f64,
    },
}

impl FromStr for VllmAlgorithm {
    type Err = strum::ParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "gumbel" => Ok(VllmAlgorithm::Gumbel),
            _ => Err(strum::ParseError::VariantNotFound),
        }
    }
}

impl TryFrom<&str> for VllmAlgorithm {
    type Error = strum::ParseError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        VllmAlgorithm::from_str(value)
    }
}

/// Provider-specific pseudorandom function (PRF).
#[non_exhaustive]
pub enum Prf {
    /// A vLLM PRF.
    Vllm(VllmPrf),
}

/// vLLM PRFs supported by the registry.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmPrf {
    #[strum(serialize = "philox")]
    /// Philox PRF.
    Philox,
}

/// Algorithm semantics shared by compatible provider releases.
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq)]
pub enum SchemeId {
    /// vLLM Gumbel-max with the Philox PRF, as verified for supported releases.
    VllmGumbelPhiloxV1,
    /// vLLM dual-key Gumbel-max with the Philox PRF.
    VllmDualKeyGumbelPhiloxV1,
}

/// Settings needed to match a watermarking deployment.
///
/// The release, algorithm, PRF, key, and context settings must match generation.
pub struct Profile {
    /// Inference engine and release.
    pub release: ProviderRelease,
    /// Watermarking algorithm used during generation.
    pub algorithm: WatermarkingAlgorithm,
    /// Pseudorandom function used by the algorithm.
    pub prf: Prf,
    /// Configured watermark key. For [`VllmAlgorithm::DualKeyGumbel`],
    /// supply the master key before key derivation.
    pub key: u64,
    /// Number of preceding token IDs used as context; must be positive.
    pub context_width: usize,
    /// Whether repeated contexts are scored only once.
    pub deduplicate_contexts: bool,
    /// Maximum p-value classified as watermarked; must be strictly between 0 and 1.
    pub threshold: f64,
}

/// Error when a profile has no supported algorithm mapping.
#[non_exhaustive]
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    /// The provider, release, algorithm, and PRF combination is unsupported.
    #[error("Could not resolve a valid profile.")]
    UnsupportedProfile,
}

/// Map a deployment profile to the detector semantics implemented by Crustmark.
///
/// This checks the provider, release, algorithm, and PRF. Configuration values
/// such as the threshold are validated when building a detector.
pub fn resolve(profile: &Profile) -> Result<SchemeId, ResolveError> {
    match profile.release {
        ProviderRelease::Vllm(
            VllmRelease::V0_30_0
            | VllmRelease::V0_31_0
            | VllmRelease::V0_32_0
            | VllmRelease::V0_33_0
            | VllmRelease::V0_34_0
            | VllmRelease::V0_35_0,
        ) => match (&profile.algorithm, &profile.prf) {
            (WatermarkingAlgorithm::Vllm(VllmAlgorithm::Gumbel), Prf::Vllm(VllmPrf::Philox)) => {
                Ok(SchemeId::VllmGumbelPhiloxV1)
            }
            (
                WatermarkingAlgorithm::Vllm(VllmAlgorithm::DualKeyGumbel { .. }),
                Prf::Vllm(VllmPrf::Philox),
            ) => Ok(SchemeId::VllmDualKeyGumbelPhiloxV1),
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        detector::{BuildError, ConfigError, WatermarkDetector},
        profiles::{VllmAlgorithm::Gumbel, VllmPrf::Philox},
    };

    use super::*;

    #[test]
    fn gumbel_parses_by_name() {
        assert_eq!("gumbel".parse::<VllmAlgorithm>(), Ok(Gumbel));
        assert_eq!(VllmAlgorithm::try_from("gumbel"), Ok(Gumbel));
    }

    #[test]
    fn parsing_rejects_missing_alpha_and_unknown_algorithms() {
        for name in ["dual_key_gumbel", "unknown", ""] {
            let expected = Err(strum::ParseError::VariantNotFound);
            assert_eq!(name.parse::<VllmAlgorithm>(), expected, "{name:?}");
            assert_eq!(VllmAlgorithm::try_from(name), expected, "{name:?}");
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
                let profile = Profile {
                    release: ProviderRelease::Vllm(release),
                    algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::DualKeyGumbel { alpha }),
                    prf: Prf::Vllm(Philox),
                    key: 42,
                    context_width: 2,
                    deduplicate_contexts: true,
                    threshold: 0.01,
                };
                assert_eq!(
                    resolve(&profile),
                    Ok(SchemeId::VllmDualKeyGumbelPhiloxV1),
                    "vLLM {release}, alpha={alpha}"
                );
            }
        }
    }

    #[test]
    fn test_resolve_profiles() {
        let valid_vllm_gumbel_v1 = Profile {
            release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
            algorithm: WatermarkingAlgorithm::Vllm(Gumbel),
            prf: Prf::Vllm(Philox),
            key: 42,
            context_width: 2,
            deduplicate_contexts: true,
            threshold: 0.01,
        };
        assert_eq!(
            resolve(&valid_vllm_gumbel_v1),
            Ok(SchemeId::VllmGumbelPhiloxV1)
        );

        let mut invalid_threshold = valid_vllm_gumbel_v1;
        invalid_threshold.threshold = 0.0;

        assert!(matches!(
            WatermarkDetector::from_profile(&invalid_threshold),
            Err(BuildError::Config(ConfigError::InvalidThreshold))
        ));
    }
}
