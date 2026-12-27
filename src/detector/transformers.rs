use crate::context::TransformersContextPolicy;
use crate::prf::transformers::{SelfHash, lefthash_seed};
use crate::{
    ConfigError, ConfigParameter, TransformersAlgorithm, TransformersProfile,
    TransformersSeedingScheme,
};

/// Key-specific state shared across all windows scored by a detector.
enum SeedGenerator {
    LeftHash(u64),
    SelfHash(SelfHash),
}

impl SeedGenerator {
    /// Builds the lookup table once for SelfHash. LeftHash only needs the key.
    fn new(scheme: TransformersSeedingScheme, hashing_key: u64) -> Self {
        match scheme {
            TransformersSeedingScheme::LeftHash => Self::LeftHash(hashing_key),
            TransformersSeedingScheme::SelfHash => Self::SelfHash(SelfHash::new(hashing_key)),
        }
    }

    /// Derives the greenlist seed for the target at the end of the window.
    /// LeftHash uses its immediate predecessor. SelfHash uses the entire window.
    ///
    /// # Panics
    ///
    /// Panics if LeftHash receives fewer than two tokens or SelfHash receives
    /// an empty window.
    fn seed(&self, window: &[u32]) -> u64 {
        match self {
            Self::LeftHash(key) => lefthash_seed(*key, window[window.len() - 2]),
            Self::SelfHash(generator) => generator.seed(window),
        }
    }
}

/// Reusable state for Transformers Red-Green detection on CPU.
pub(super) struct TransformersDetector {
    seed_generator: SeedGenerator,
    context: TransformersContextPolicy,
    vocab_size: u32,
    /// Truncated number of entries selected from the vocabulary permutation.
    greenlist_size: u32,
    /// Original probability used for the z-score, even when the size rounds down.
    greenlist_ratio: f64,
}

impl TransformersDetector {
    /// Validates the algorithm settings before building any key-specific state.
    /// The enclosing detector handles the decision threshold.
    pub(super) fn from_profile(profile: &TransformersProfile) -> Result<Self, ConfigError> {
        let TransformersAlgorithm::RedGreen {
            seeding_scheme,
            hashing_key,
            vocab_size,
            greenlist_ratio,
            context_width,
            ignore_repeated_ngrams,
            bos_token_id,
            ..
        } = &profile.algorithm;
        ConfigParameter::GreenlistRatio.validate_open_probability(*greenlist_ratio)?;
        // PyTorch switches to a different CPU shuffle at u32::MAX / 20.
        ConfigParameter::VocabSize.validate_range(*vocab_size, 1, (u32::MAX / 20 - 1) as usize)?;
        // LeftHash adds one target token to the context width.
        ConfigParameter::ContextWidth.validate_range(*context_width, 1, usize::MAX - 1)?;

        let greenlist_size = ((*vocab_size as f64) * greenlist_ratio) as u32;
        Ok(Self {
            seed_generator: SeedGenerator::new(*seeding_scheme, *hashing_key),
            context: TransformersContextPolicy {
                context_width: *context_width,
                seeding_scheme: *seeding_scheme,
                ignore_repeated_ngrams: *ignore_repeated_ngrams,
                bos_token_id: *bos_token_id,
            },
            vocab_size: *vocab_size as u32,
            greenlist_size,
            greenlist_ratio: *greenlist_ratio,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TransformersPrf, TransformersRelease};

    fn profile(
        vocab_size: usize,
        greenlist_ratio: f64,
        context_width: usize,
    ) -> TransformersProfile {
        TransformersProfile {
            release: TransformersRelease::V5_27_1,
            algorithm: TransformersAlgorithm::RedGreen {
                prf: TransformersPrf::TorchCpuMt19937,
                seeding_scheme: TransformersSeedingScheme::LeftHash,
                hashing_key: 15_485_863,
                vocab_size,
                greenlist_ratio,
                context_width,
                ignore_repeated_ngrams: true,
                bos_token_id: Some(7),
            },
            threshold: 0.01,
        }
    }

    #[test]
    fn from_profile_preserves_context_and_ratio_when_greenlist_size_rounds_down() {
        let detector = TransformersDetector::from_profile(&profile(11, 0.25, 2)).unwrap();
        assert_eq!(detector.vocab_size, 11);
        assert_eq!(detector.greenlist_size, 2);
        assert_eq!(detector.greenlist_ratio, 0.25);
        assert_eq!(detector.context.context_width, 2);
        assert_eq!(
            detector.context.seeding_scheme,
            TransformersSeedingScheme::LeftHash
        );
        assert!(detector.context.ignore_repeated_ngrams);
        assert_eq!(detector.context.bos_token_id, Some(7));
        assert_eq!(detector.seed_generator.seed(&[5, 3, 10]), 46_457_589);
    }

    #[test]
    fn vocabulary_must_fit_the_supported_torch_cpu_shuffle() {
        let max = (u32::MAX / 20 - 1) as usize;
        for size in [1, max] {
            assert!(TransformersDetector::from_profile(&profile(size, 0.25, 1)).is_ok());
        }
        for size in [0, max + 1, usize::MAX] {
            assert_eq!(
                TransformersDetector::from_profile(&profile(size, 0.25, 1)).err(),
                Some(ConfigError::OutOfRange {
                    parameter: ConfigParameter::VocabSize,
                    min: 1,
                    max
                })
            );
        }
    }

    #[test]
    fn context_width_must_leave_room_for_the_target() {
        for width in [0, usize::MAX] {
            assert_eq!(
                TransformersDetector::from_profile(&profile(11, 0.25, width)).err(),
                Some(ConfigError::OutOfRange {
                    parameter: ConfigParameter::ContextWidth,
                    min: 1,
                    max: usize::MAX - 1,
                })
            );
        }
    }

    #[test]
    fn greenlist_ratio_must_be_strictly_between_zero_and_one() {
        for ratio in [-0.1, 0.0, 1.0, 1.1, f64::NAN] {
            assert_eq!(
                TransformersDetector::from_profile(&profile(11, ratio, 1)).err(),
                Some(ConfigError::InvalidOpenProbability {
                    parameter: ConfigParameter::GreenlistRatio,
                })
            );
        }
    }

    #[test]
    fn lefthash_uses_only_the_immediate_predecessor() {
        let generator = SeedGenerator::new(TransformersSeedingScheme::LeftHash, 15_485_863);
        assert_eq!(generator.seed(&[3, 7]), 46_457_589);
        assert_eq!(generator.seed(&[3, 11]), 46_457_589);
        assert_eq!(generator.seed(&[13, 3, 11]), 46_457_589);
    }

    #[test]
    fn selfhash_includes_the_target_in_the_window() {
        let generator = SeedGenerator::new(TransformersSeedingScheme::SelfHash, 15_485_863);
        // Reference seeds from Transformers 5.27.1.
        assert_eq!(generator.seed(&[3]), 12_974_505_249_251_180_699);
        assert_eq!(generator.seed(&[7, 11, 3]), 11_126_170_155_911_504_069);
    }
}
