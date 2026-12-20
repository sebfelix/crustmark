pub enum ProviderRelease {
    Vllm(VllmRelease),
}

// all currently supported vLLM releases
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmRelease {
    #[strum(serialize = "0.30.0")]
    V0_30_0,
    #[strum(serialize = "0.31.0")]
    V0_31_0,
    #[strum(serialize = "0.32.0")]
    V0_32_0,
    #[strum(serialize = "0.33.0")]
    V0_33_0,
    #[strum(serialize = "0.34.0")]
    V0_34_0,
    #[strum(serialize = "0.35.0")]
    V0_35_0,
}

pub enum WatermarkingAlgorithm {
    Vllm(VllmAlgorithm),
}

// all algorithms supported in any vLLM release
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    Gumbel,
}

pub enum Prf {
    Vllm(VllmPrf),
}

// all PRF's implemented in any vLLM release
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmPrf {
    #[strum(serialize = "philox")]
    Philox,
}

// captures the watermarking scheme (by semantics, not by vLLM version)
#[derive(Debug, PartialEq, Eq)]
pub enum SchemeId {
    VllmGumbelPhiloxV1,
}

pub struct Profile {
    pub release: ProviderRelease,
    pub algorithm: WatermarkingAlgorithm,
    pub prf: Prf,
    pub key: u64,
    pub context_width: usize,
    pub deduplicate_contexts: bool,
    pub threshold: f64,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    #[error("Could not resolve a valid profile.")]
    UnsupportedProfile,
}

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
