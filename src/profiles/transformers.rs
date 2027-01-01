use super::{Engine, ResolveError, Version, VersionParseError};
use std::{fmt, ops::Range, str::FromStr};

const SUPPORTED_RELEASES: Range<Version> = Version::new(5, 23, 0)..Version::new(5, 28, 0);

/// An exact Transformers release. [`crate::resolve`] checks compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransformersRelease {
    /// Upstream version, including the patch and any release candidate number.
    pub version: Version,
}

impl TransformersRelease {
    /// Transformers 5.23.0.
    pub const V5_23_0: Self = Self {
        version: Version::new(5, 23, 0),
    };
    /// Transformers 5.24.0.
    pub const V5_24_0: Self = Self {
        version: Version::new(5, 24, 0),
    };
    /// Transformers 5.24.1.
    pub const V5_24_1: Self = Self {
        version: Version::new(5, 24, 1),
    };
    /// Transformers 5.25.0.
    pub const V5_25_0: Self = Self {
        version: Version::new(5, 25, 0),
    };
    /// Transformers 5.25.1.
    pub const V5_25_1: Self = Self {
        version: Version::new(5, 25, 1),
    };
    /// Transformers 5.26.0.
    pub const V5_26_0: Self = Self {
        version: Version::new(5, 26, 0),
    };
    /// Transformers 5.27.0.
    pub const V5_27_0: Self = Self {
        version: Version::new(5, 27, 0),
    };
    /// Transformers 5.27.1.
    pub const V5_27_1: Self = Self {
        version: Version::new(5, 27, 1),
    };
}

impl TransformersRelease {
    /// Returns the upstream Git commit recorded for this exact release, if known.
    /// Compatible patches without their own recorded commit return `None`.
    pub const fn commit(self) -> Option<&'static str> {
        match self {
            Self::V5_23_0 => Some("52b080b6416a7897e2af90febeb4dfad22b84d19"),
            Self::V5_24_0 => Some("eeee11099135592f1d03c2871fbd3d8132e5a4d7"),
            Self::V5_24_1 => Some("e68083bdf4035ba6d75976a3b7ce15c98a61f278"),
            Self::V5_25_0 => Some("100a003cfc8854ef2d743c259304ae05d4b97b1e"),
            Self::V5_25_1 => Some("377606c5730cb01c00c9e45b2a64849c94caac4e"),
            Self::V5_26_0 => Some("29794f6f32e02c53c7ef47e0435fe51e5dd569cb"),
            Self::V5_27_0 => Some("dbe0f7546e32e2dc3fdc19123b303289908d2e90"),
            Self::V5_27_1 => Some("7c10499824af65dad91c0f7e0122ab6282d5994c"),
            _ => None,
        }
    }

    /// Parses an exact version without checking profile compatibility.
    /// Use [`crate::resolve`] to check support.
    ///
    /// # Errors
    ///
    /// Returns [`VersionParseError`] if the input is not a valid [`Version`].
    ///
    /// ```
    /// use crustmark::TransformersRelease;
    ///
    /// let release = TransformersRelease::parse("5.27.42")?;
    /// assert_eq!(release.version.patch, 42);
    /// assert_eq!(release.to_string(), "5.27.42");
    /// # Ok::<(), crustmark::VersionParseError>(())
    /// ```
    pub fn parse(s: &str) -> Result<Self, VersionParseError> {
        s.parse()
    }
}

/// Formats the exact upstream version, including any release candidate suffix.
impl fmt::Display for TransformersRelease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.version.fmt(f)
    }
}

/// Parses the same syntax as [`Version`], including unsupported releases.
impl FromStr for TransformersRelease {
    type Err = VersionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self {
            version: Version::from_str(s)?,
        })
    }
}

/// How Transformers derives the seed for a token's greenlist.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum TransformersSeedingScheme {
    /// Seed the permutation from the key and the last preceding token.
    #[strum(serialize = "lefthash")]
    LeftHash,
    /// Include the candidate token in the window used to derive the seed.
    #[strum(serialize = "selfhash")]
    SelfHash,
}

/// PyTorch permutation generator used by Transformers during generation.
///
/// The string representation preserves the CUDA thread capacity, for example
/// `torch_cuda_philox:30720`. Parsing alone does not check detector support.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display)]
pub enum TransformersPrf {
    /// PyTorch's CPU `randperm` using MT19937. CUDA produces different permutations.
    #[strum(serialize = "torch_cpu_mt19937")]
    TorchCpuMt19937,

    /// PyTorch's CUDA `randperm` using Philox.
    #[strum(to_string = "torch_cuda_philox:{thread_capacity}")]
    TorchCudaPhilox {
        /// Effective thread capacity of the generating GPU. For PyTorch 2.13,
        /// round the maximum resident threads per SM down to a multiple
        /// of 256, then multiply by the SM count. Must be positive.
        thread_capacity: u32,
    },
}

/// Parses the CPU name or the CUDA name followed by a decimal `u32` capacity.
/// Zero is syntactically valid but cannot reproduce a CUDA permutation.
impl FromStr for TransformersPrf {
    type Err = strum::ParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Some(value) = s.strip_prefix("torch_cuda_philox:") {
            let thread_capacity = value
                .parse::<u32>()
                .map_err(|_| strum::ParseError::VariantNotFound)?;
            return Ok(Self::TorchCudaPhilox { thread_capacity });
        }
        if s == "torch_cpu_mt19937" {
            return Ok(Self::TorchCpuMt19937);
        }

        Err(strum::ParseError::VariantNotFound)
    }
}

/// Accepts the same CPU and CUDA names as [`FromStr`].
impl TryFrom<&str> for TransformersPrf {
    type Error = strum::ParseError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Transformers watermarking schemes identified by algorithm and PRF semantics.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TransformersSchemeId {
    /// Red-Green with `lefthash` and PyTorch CPU permutations.
    RedGreenLeftHashTorchCpuV1,
    /// Red-Green with `lefthash` and PyTorch CUDA permutations.
    RedGreenLeftHashTorchCudaV1,
    /// Red-Green with `selfhash` and PyTorch CPU permutations.
    RedGreenSelfHashTorchCpuV1,
    /// Red-Green with `selfhash` and PyTorch CUDA permutations.
    RedGreenSelfHashTorchCudaV1,
}

/// Transformers watermarking algorithms.
#[non_exhaustive]
#[derive(Clone, PartialEq, strum::Display)]
pub enum TransformersAlgorithm {
    /// Count green tokens and test for an excess over the expected fraction.
    /// The generation bias is unnecessary for detection.
    #[strum(serialize = "red_green")]
    RedGreen {
        /// Pseudorandom function used during generation.
        prf: TransformersPrf,
        /// Rule for selecting the tokens that determine each seed.
        seeding_scheme: TransformersSeedingScheme,
        /// Watermark key used during generation. Debug output redacts this value.
        #[cfg_attr(alef, alef(sensitive))]
        hashing_key: u64,
        /// Size of the vocabulary permuted during generation (model `vocab_size`).
        vocab_size: usize,
        /// Expected green fraction, strictly between zero and one. Transformers defaults to 0.25.
        greenlist_ratio: f64,
        /// Positive context width. A scored n-gram spans this many tokens
        /// for `selfhash` and one additional token for `lefthash`.
        context_width: usize,
        /// Count each distinct n-gram only once when enabled.
        ignore_repeated_ngrams: bool,
        /// Strip this token if it starts the sequence. Use the decoder start
        /// token for encoder-decoder models. `None` skips stripping.
        bos_token_id: Option<u32>,
    },
}

impl std::fmt::Debug for TransformersAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RedGreen {
                prf,
                seeding_scheme,
                vocab_size,
                greenlist_ratio,
                context_width,
                ignore_repeated_ngrams,
                bos_token_id,
                ..
            } => f
                .debug_struct(&self.to_string())
                .field("prf", prf)
                .field("seeding_scheme", seeding_scheme)
                .field("hashing_key", &"[REDACTED]")
                .field("vocab_size", vocab_size)
                .field("greenlist_ratio", greenlist_ratio)
                .field("context_width", context_width)
                .field("ignore_repeated_ngrams", ignore_repeated_ngrams)
                .field("bos_token_id", bos_token_id)
                .finish(),
        }
    }
}

/// Settings for token IDs or text generated by Transformers.
///
/// Match the PRF to the device used by the watermark processor. For example,
/// a CUDA GPU with 20 SMs and 1,536 resident threads per SM uses
/// `TransformersPrf::TorchCudaPhilox { thread_capacity: 30_720 }`.
/// Detection runs on the CPU for either PRF.
///
/// # Examples
///
/// ```
/// use crustmark::{
///     TransformersAlgorithm, TransformersPrf, TransformersProfile, TransformersRelease,
///     TransformersSchemeId, TransformersSeedingScheme, p_value_from_z_score,
///     DetectionDetails, Profile, SchemeId, WatermarkDetector, resolve,
/// };
///
/// let profile = TransformersProfile {
///     release: TransformersRelease::V5_27_1,
///     algorithm: TransformersAlgorithm::RedGreen {
///         prf: TransformersPrf::TorchCpuMt19937,
///         seeding_scheme: TransformersSeedingScheme::LeftHash,
///         hashing_key: 15485863,
///         vocab_size: 32_000,
///         greenlist_ratio: 0.25,
///         context_width: 1,
///         ignore_repeated_ngrams: false,
///         bos_token_id: Some(1),
///     },
///     threshold: p_value_from_z_score(3.0),
/// };
/// let profile = Profile::Transformers(profile);
/// assert_eq!(
///     resolve(&profile),
///     Ok(SchemeId::Transformers(TransformersSchemeId::RedGreenLeftHashTorchCpuV1))
/// );
/// let detector = WatermarkDetector::from_profile(&profile)?;
/// let result = detector.detect(&[1, 7, 11, 13, 17]);
/// assert_eq!(result.num_scored_tokens, 3);
/// if let Some(DetectionDetails::RedGreen { num_green_tokens, .. }) = result.details {
///     println!("Green tokens: {num_green_tokens}, z-score: {}", result.score);
/// }
/// # Ok::<(), crustmark::BuildError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TransformersProfile {
    /// Transformers release used for generation.
    pub release: TransformersRelease,
    /// Algorithm and context settings used for generation.
    pub algorithm: TransformersAlgorithm,
    /// Declare a watermark when the p-value is strictly below this value in (0, 1).
    /// Use [`crate::p_value_from_z_score`] to convert a Transformers z-threshold.
    pub threshold: f64,
}

impl TransformersProfile {
    /// Selects the Red-Green scheme for this release, seeding rule and PRF.
    /// The detector validates numeric settings during construction.
    ///
    /// # Errors
    ///
    /// Returns [`ResolveError::UnsupportedRelease`] for release candidates and
    /// versions outside the stable range `5.23.0..5.28.0` (exclusive end).
    pub(crate) fn resolve(&self) -> Result<TransformersSchemeId, ResolveError> {
        if !self.release.version.in_stable_range(SUPPORTED_RELEASES) {
            return Err(ResolveError::UnsupportedRelease {
                engine: Engine::Transformers,
                version: self.release.version,
            });
        }

        let TransformersAlgorithm::RedGreen {
            prf,
            seeding_scheme,
            ..
        } = &self.algorithm;

        Ok(match (seeding_scheme, prf) {
            (TransformersSeedingScheme::LeftHash, TransformersPrf::TorchCpuMt19937) => {
                TransformersSchemeId::RedGreenLeftHashTorchCpuV1
            }
            (TransformersSeedingScheme::SelfHash, TransformersPrf::TorchCpuMt19937) => {
                TransformersSchemeId::RedGreenSelfHashTorchCpuV1
            }
            (TransformersSeedingScheme::LeftHash, TransformersPrf::TorchCudaPhilox { .. }) => {
                TransformersSchemeId::RedGreenLeftHashTorchCudaV1
            }
            (TransformersSeedingScheme::SelfHash, TransformersPrf::TorchCudaPhilox { .. }) => {
                TransformersSchemeId::RedGreenSelfHashTorchCudaV1
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RELEASES: &[(TransformersRelease, &str, &str)] = &[
        (
            TransformersRelease::V5_23_0,
            "5.23.0",
            "52b080b6416a7897e2af90febeb4dfad22b84d19",
        ),
        (
            TransformersRelease::V5_24_0,
            "5.24.0",
            "eeee11099135592f1d03c2871fbd3d8132e5a4d7",
        ),
        (
            TransformersRelease::V5_24_1,
            "5.24.1",
            "e68083bdf4035ba6d75976a3b7ce15c98a61f278",
        ),
        (
            TransformersRelease::V5_25_0,
            "5.25.0",
            "100a003cfc8854ef2d743c259304ae05d4b97b1e",
        ),
        (
            TransformersRelease::V5_25_1,
            "5.25.1",
            "377606c5730cb01c00c9e45b2a64849c94caac4e",
        ),
        (
            TransformersRelease::V5_26_0,
            "5.26.0",
            "29794f6f32e02c53c7ef47e0435fe51e5dd569cb",
        ),
        (
            TransformersRelease::V5_27_0,
            "5.27.0",
            "dbe0f7546e32e2dc3fdc19123b303289908d2e90",
        ),
        (
            TransformersRelease::V5_27_1,
            "5.27.1",
            "7c10499824af65dad91c0f7e0122ab6282d5994c",
        ),
    ];

    fn red_green(seeding_scheme: TransformersSeedingScheme) -> TransformersAlgorithm {
        TransformersAlgorithm::RedGreen {
            prf: TransformersPrf::TorchCpuMt19937,
            seeding_scheme,
            hashing_key: 987_654_321,
            vocab_size: 128,
            greenlist_ratio: 0.25,
            context_width: 3,
            ignore_repeated_ngrams: true,
            bos_token_id: Some(1),
        }
    }

    #[test]
    fn release_names_and_commits_match_upstream() {
        for &(release, version, commit) in RELEASES {
            assert_eq!(version.parse(), Ok(release));
            assert_eq!(release.to_string(), version);
            assert_eq!(release.commit(), Some(commit), "{version}");
        }
    }

    #[test]
    fn parsing_preserves_candidate_suffixes_and_version_errors() {
        let candidate = TransformersRelease::parse("5.27.1rc2").unwrap();
        assert_eq!(candidate.version, Version::rc(5, 27, 1, 2));
        assert_eq!(candidate.to_string(), "5.27.1rc2");
        assert_eq!(candidate.commit(), None);
        for (input, error) in [
            ("5.27", VersionParseError::InvalidFormat),
            ("5.27.x", VersionParseError::InvalidNumber),
            ("5.27.1rc", VersionParseError::InvalidReleaseCandidate),
        ] {
            assert_eq!(TransformersRelease::parse(input), Err(error), "{input}");
        }
    }

    #[test]
    fn resolves_both_seeding_schemes_across_releases() {
        for (name, seeding, expected) in [
            (
                "lefthash",
                TransformersSeedingScheme::LeftHash,
                TransformersSchemeId::RedGreenLeftHashTorchCpuV1,
            ),
            (
                "selfhash",
                TransformersSeedingScheme::SelfHash,
                TransformersSchemeId::RedGreenSelfHashTorchCpuV1,
            ),
        ] {
            assert_eq!(name.parse(), Ok(seeding));
            assert_eq!(seeding.to_string(), name);
            for &(release, _, _) in RELEASES {
                let profile = TransformersProfile {
                    release,
                    algorithm: red_green(seeding),
                    threshold: crate::p_value_from_z_score(3.0),
                };
                assert_eq!(profile.resolve(), Ok(expected), "{release} {name}");
            }
        }
    }

    #[test]
    fn formatting_redacts_the_hashing_key() {
        let algorithm = red_green(TransformersSeedingScheme::LeftHash);
        assert_eq!(algorithm.to_string(), "red_green");
        for debug in [format!("{algorithm:?}"), format!("{algorithm:#?}")] {
            assert!(debug.contains("[REDACTED]"));
            assert!(!debug.contains("987654321"));
        }
    }

    #[test]
    fn cpu_prf_name_round_trips() {
        let prf = TransformersPrf::TorchCpuMt19937;
        assert_eq!(prf.to_string(), "torch_cpu_mt19937");
        assert_eq!("torch_cpu_mt19937".parse(), Ok(prf));
        assert_eq!(TransformersPrf::try_from("torch_cpu_mt19937"), Ok(prf));
    }

    #[test]
    fn cuda_prf_round_trips_with_capacity() {
        for thread_capacity in [0, 1, 30_720, u32::MAX] {
            let prf = TransformersPrf::TorchCudaPhilox { thread_capacity };
            let name = format!("torch_cuda_philox:{thread_capacity}");
            assert_eq!(prf.to_string(), name);
            assert_eq!(name.parse(), Ok(prf));
            assert_eq!(TransformersPrf::try_from(name.as_str()), Ok(prf));
        }
    }

    #[test]
    fn rejects_unknown_prfs_and_malformed_capacities() {
        for input in [
            "unknown",
            "torch_cpu_mt19937:1",
            "torch_cuda_philox",
            "torch_cuda_philox:",
            "torch_cuda_philox:abc",
            "torch_cuda_philox:-1",
            "torch_cuda_philox:4294967296",
            "torch_cuda_philox:30720:1",
        ] {
            assert_eq!(TransformersPrf::try_from(input), input.parse(), "{input}");
            assert_eq!(
                input.parse::<TransformersPrf>(),
                Err(strum::ParseError::VariantNotFound),
                "{input}"
            );
        }
    }

    #[test]
    fn cuda_scheme_ids_depend_on_seeding_but_not_thread_capacity() {
        for (scheme, expected) in [
            (
                TransformersSeedingScheme::LeftHash,
                TransformersSchemeId::RedGreenLeftHashTorchCudaV1,
            ),
            (
                TransformersSeedingScheme::SelfHash,
                TransformersSchemeId::RedGreenSelfHashTorchCudaV1,
            ),
        ] {
            for thread_capacity in [30_720, 98_304] {
                let mut algorithm = red_green(scheme);
                let TransformersAlgorithm::RedGreen { prf, .. } = &mut algorithm;
                *prf = TransformersPrf::TorchCudaPhilox { thread_capacity };
                for &(release, _, _) in RELEASES {
                    let profile = TransformersProfile {
                        release,
                        algorithm: algorithm.clone(),
                        threshold: 0.01,
                    };
                    assert_eq!(profile.resolve(), Ok(expected), "{release} {scheme}");
                }
            }
        }
    }
}
