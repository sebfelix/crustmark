/// Inference engine and release that produced the text.
pub enum ProviderRelease {
    /// A vLLM release.
    Vllm(VllmRelease),
}

/// vLLM releases supported by the profile registry.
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

/// Provider-specific watermarking algorithm.
pub enum WatermarkingAlgorithm {
    /// A vLLM watermarking algorithm.
    Vllm(VllmAlgorithm),
}

/// vLLM watermarking algorithms supported by the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    /// Gumbel-max watermarking.
    Gumbel,
}

/// Provider-specific pseudorandom function (PRF).
pub enum Prf {
    /// A vLLM PRF.
    Vllm(VllmPrf),
}

/// vLLM PRFs supported by the registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmPrf {
    #[strum(serialize = "philox")]
    /// Philox PRF.
    Philox,
}

/// Algorithm semantics shared by compatible provider releases.
#[derive(Debug, PartialEq, Eq)]
pub enum SchemeId {
    /// vLLM Gumbel-max with the Philox PRF, as verified for supported releases.
    VllmGumbelPhiloxV1,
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
    /// Secret or configured watermark key.
    pub key: u64,
    /// Number of preceding token IDs used as context; must be positive.
    pub context_width: usize,
    /// Whether repeated contexts are scored only once.
    pub deduplicate_contexts: bool,
    /// Maximum p-value classified as watermarked; must be strictly between 0 and 1.
    pub threshold: f64,
}

/// Error when a profile has no supported algorithm mapping.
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
