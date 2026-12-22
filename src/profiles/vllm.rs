use std::str::FromStr;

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
/// Display prints only the vLLM algorithm name. Parsing accepts `"gumbel"`.
/// Construct [`Self::DualKeyGumbel`] and [`Self::SynthidText`] explicitly
/// because their names omit `alpha` and `depth`, respectively.
///
/// ```
/// use crustmark::VllmAlgorithm;
///
/// let algorithm = VllmAlgorithm::DualKeyGumbel { alpha: 0.2 };
/// assert_eq!(algorithm.to_string(), "dual_key_gumbel");
/// assert!("dual_key_gumbel".parse::<VllmAlgorithm>().is_err());
/// let synthid = VllmAlgorithm::SynthidText { depth: 30 };
/// assert_eq!(synthid.to_string(), "synthid_text");
/// assert!("synthid_text".parse::<VllmAlgorithm>().is_err());
/// assert_eq!("gumbel".parse(), Ok(VllmAlgorithm::Gumbel));
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, strum::Display)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    /// Gumbel-max watermarking.
    Gumbel,

    #[strum(serialize = "dual_key_gumbel")]
    /// Dual-key Gumbel-max using two keys derived from [`VllmProfile::key`].
    DualKeyGumbel {
        /// Weight of key B in `0.0..=1.0`. Key A receives `1 - alpha`.
        /// The vLLM detector defaults to 0.2 in 0.30.0–0.31.0 and 0.1 in
        /// 0.32.0–0.35.0. Crustmark requires an explicit value.
        alpha: f64,
    },

    #[strum(serialize = "synthid_text")]
    /// SynthID-Text tournament watermarking.
    SynthidText {
        /// Tournament depth (1–32). vLLM defaults to 30.
        depth: u8,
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
    SynthidTextPhiloxV1,
}

/// Settings needed to match a vLLM watermarking deployment.
///
/// The release, algorithm, PRF, key, and context settings must match generation.
#[derive(Clone, Copy)]
pub struct VllmProfile {
    /// Inference engine and release.
    pub release: VllmRelease,
    /// Watermarking algorithm used during generation.
    pub algorithm: VllmAlgorithm,
    /// Pseudorandom function used by the algorithm.
    pub prf: VllmPrf,
    /// Configured watermark key. For [`VllmAlgorithm::DualKeyGumbel`] and
    /// [`VllmAlgorithm::SynthidText`], supply the master key. The detector
    /// derives the algorithm-specific keys internally.
    pub key: u64,
    /// Number of preceding token IDs used as context; must be positive.
    pub context_width: usize,
    /// Whether repeated contexts are scored only once.
    pub deduplicate_contexts: bool,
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
            | VllmRelease::V0_35_0 => match (self.algorithm, self.prf) {
                (VllmAlgorithm::Gumbel, VllmPrf::Philox) => Ok(VllmSchemeId::GumbelPhiloxV1),
                (VllmAlgorithm::DualKeyGumbel { .. }, VllmPrf::Philox) => {
                    Ok(VllmSchemeId::DualKeyGumbelPhiloxV1)
                }
                _ => Err(ResolveError::UnsupportedProfile),
            },
            VllmRelease::Pr70164B5e5b3b => match (self.algorithm, self.prf) {
                (VllmAlgorithm::SynthidText { .. }, VllmPrf::Philox) => {
                    Ok(VllmSchemeId::SynthidTextPhiloxV1)
                }
                _ => Err(ResolveError::UnsupportedProfile),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gumbel_parses_by_name() {
        assert_eq!("gumbel".parse::<VllmAlgorithm>(), Ok(VllmAlgorithm::Gumbel));
        assert_eq!(VllmAlgorithm::try_from("gumbel"), Ok(VllmAlgorithm::Gumbel));
    }

    #[test]
    fn parsing_rejects_missing_parameters_and_unknown_algorithms() {
        for name in ["dual_key_gumbel", "synthid_text", "unknown", ""] {
            let expected = Err(strum::ParseError::VariantNotFound);
            assert_eq!(name.parse::<VllmAlgorithm>(), expected, "{name:?}");
            assert_eq!(VllmAlgorithm::try_from(name), expected, "{name:?}");
        }
    }

    const GUMBEL_ONLY_RELEASES: [VllmRelease; 6] = [
        VllmRelease::V0_30_0,
        VllmRelease::V0_31_0,
        VllmRelease::V0_32_0,
        VllmRelease::V0_33_0,
        VllmRelease::V0_34_0,
        VllmRelease::V0_35_0,
    ];

    fn resolve_vllm(
        release: VllmRelease,
        algorithm: VllmAlgorithm,
    ) -> Result<VllmSchemeId, ResolveError> {
        VllmProfile {
            release,
            algorithm,
            prf: VllmPrf::Philox,
            key: 42,
            context_width: 2,
            deduplicate_contexts: true,
            threshold: 0.01,
        }
        .resolve()
    }

    #[test]
    fn dual_key_gumbel_resolves_across_releases() {
        for release in GUMBEL_ONLY_RELEASES {
            for alpha in [0.0, 0.1, 0.2, 0.5, 0.8, 1.0] {
                assert_eq!(
                    resolve_vllm(release, VllmAlgorithm::DualKeyGumbel { alpha }),
                    Ok(VllmSchemeId::DualKeyGumbelPhiloxV1),
                    "vLLM {release}, alpha={alpha}"
                );
            }
        }
    }

    #[test]
    fn synthid_snapshot_only_supports_synthid() {
        let snapshot = VllmRelease::Pr70164B5e5b3b;
        assert_eq!(
            resolve_vllm(snapshot, VllmAlgorithm::SynthidText { depth: 30 }),
            Ok(VllmSchemeId::SynthidTextPhiloxV1)
        );
        for algorithm in [
            VllmAlgorithm::Gumbel,
            VllmAlgorithm::DualKeyGumbel { alpha: 0.1 },
        ] {
            assert_eq!(
                resolve_vllm(snapshot, algorithm),
                Err(ResolveError::UnsupportedProfile),
                "{algorithm}"
            );
        }
    }

    #[test]
    fn gumbel_only_releases_reject_synthid() {
        for release in GUMBEL_ONLY_RELEASES {
            assert_eq!(
                resolve_vllm(release, VllmAlgorithm::SynthidText { depth: 30 }),
                Err(ResolveError::UnsupportedProfile),
                "vLLM {release}"
            );
        }
    }
}
