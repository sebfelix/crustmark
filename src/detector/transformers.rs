use super::Evaluation;
use crate::context::TransformersContextPolicy;
use crate::prf::transformers::{SelfHash, lefthash_seed};
use crate::prf::{torch_cpu, torch_cuda};
use crate::{
    BuildError, ConfigParameter, DetectionDetails, TransformersAlgorithm, TransformersPrf,
    TransformersProfile, TransformersSeedingScheme, p_value_from_z_score,
};

/// Key-specific state shared across all windows scored by a detector.
enum SeedGenerator {
    LeftHash(u64),
    SelfHash(SelfHash),
}

impl SeedGenerator {
    /// Builds the SelfHash table once using the generating device's permutation.
    /// LeftHash derives its seed independently of the permutation generator.
    fn new(scheme: TransformersSeedingScheme, hashing_key: u64, prf: TransformersPrf) -> Self {
        match (scheme, prf) {
            (TransformersSeedingScheme::LeftHash, _) => Self::LeftHash(hashing_key),
            (TransformersSeedingScheme::SelfHash, TransformersPrf::TorchCpuMt19937) => {
                Self::SelfHash(SelfHash::new_cpu(hashing_key))
            }
            (
                TransformersSeedingScheme::SelfHash,
                TransformersPrf::TorchCudaPhilox { thread_capacity },
            ) => Self::SelfHash(SelfHash::new_cuda(hashing_key, thread_capacity)),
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

/// Reusable state for detecting Transformers Red-Green watermarks generated
/// with PyTorch CPU or CUDA permutations.
pub(super) struct TransformersDetector {
    prf: TransformersPrf,
    seed_generator: SeedGenerator,
    context: TransformersContextPolicy,
    vocab_size: u32,
    /// Truncated number of entries selected from the vocabulary permutation.
    greenlist_size: u32,
    /// Original probability used for the z-score, even when the size rounds down.
    greenlist_ratio: f64,
}

impl TransformersDetector {
    /// Checks compatibility, algorithm settings and the decision threshold
    /// before building the SelfHash permutation table.
    pub(super) fn from_profile(profile: &TransformersProfile) -> Result<Self, BuildError> {
        profile.resolve()?;
        let TransformersAlgorithm::RedGreen {
            prf,
            seeding_scheme,
            hashing_key,
            vocab_size,
            greenlist_ratio,
            context_width,
            ignore_repeated_ngrams,
            bos_token_id,
        } = &profile.algorithm;
        ConfigParameter::GreenlistRatio.validate_open_probability(*greenlist_ratio)?;
        // PyTorch switches to a different CPU shuffle at u32::MAX / 20.
        ConfigParameter::VocabSize.validate_range(*vocab_size, 1, (u32::MAX / 20 - 1) as usize)?;
        // LeftHash adds one target token to the context width.
        ConfigParameter::ContextWidth.validate_range(*context_width, 1, usize::MAX - 1)?;
        if let TransformersPrf::TorchCudaPhilox { thread_capacity } = prf {
            ConfigParameter::ThreadCapacity.validate_positive(*thread_capacity as usize)?;
        }

        ConfigParameter::Threshold.validate_open_probability(profile.threshold)?;

        let greenlist_size = ((*vocab_size as f64) * greenlist_ratio) as u32;
        Ok(Self {
            prf: *prf,
            seed_generator: SeedGenerator::new(*seeding_scheme, *hashing_key, *prf),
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

    /// Replays the generating device's greenlist selection for one target.
    fn is_green(&self, seed: u64, token_id: u32) -> bool {
        match self.prf {
            TransformersPrf::TorchCpuMt19937 => {
                torch_cpu::is_green(self.vocab_size, self.greenlist_size, seed, token_id)
            }
            TransformersPrf::TorchCudaPhilox { thread_capacity } => torch_cuda::is_green(
                self.vocab_size,
                self.greenlist_size,
                seed,
                token_id,
                thread_capacity,
            ),
        }
    }

    /// Returns `(num_scored_tokens, num_green_tokens)` after BOS removal and
    /// optional n-gram deduplication. Each window contributes one target.
    /// Inputs too short to score yield `(0, 0)`.
    fn count_tokens(&self, token_ids: &[u32]) -> (usize, usize) {
        let tokens = self.context.prepare_inputs(token_ids);
        let mut num_scored_tokens = 0;
        let mut num_green_tokens = 0;

        for window in self.context.windows(tokens) {
            let seed = self.seed_generator.seed(window);
            let target = window
                .last()
                .expect("Scored windows always contain a target");
            num_green_tokens += usize::from(self.is_green(seed, *target));
            num_scored_tokens += 1;
        }

        (num_scored_tokens, num_green_tokens)
    }

    /// Stores the z-score in [`Evaluation::score`] and its upper-tail probability
    /// in [`Evaluation::p_value`]. Red-Green details are always present.
    ///
    /// Both seeding schemes ignore separately supplied prompt tokens.
    /// With no scored tokens the green fraction is undefined. We report a neutral
    /// score of zero and a p-value of one to prevent a positive detection.
    /// If tokens were scored but none were green, the fraction is `Some(0.0)`.
    pub(super) fn evaluate(
        &self,
        token_ids: &[u32],
        _prompt_token_ids: Option<&[u32]>,
    ) -> Evaluation {
        let (num_scored_tokens, num_green_tokens) = self.count_tokens(token_ids);
        if num_scored_tokens == 0 {
            return Evaluation {
                num_scored_tokens,
                score: 0.0,
                p_value: 1.0,
                details: Some(DetectionDetails::RedGreen {
                    num_green_tokens,
                    green_fraction: None,
                }),
            };
        }
        let total = num_scored_tokens as f64;
        let green = num_green_tokens as f64;
        let ratio = self.greenlist_ratio;

        let green_fraction = green / total;
        let z_score = (green - ratio * total) / (ratio * total * (1.0 - ratio)).sqrt();
        let p_value = p_value_from_z_score(z_score);
        let details = Some(DetectionDetails::RedGreen {
            num_green_tokens,
            green_fraction: Some(green_fraction),
        });

        Evaluation {
            num_scored_tokens,
            score: z_score,
            p_value,
            details,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ConfigError, TransformersRelease};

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
    fn selfhash_checks_algorithm_settings_before_threshold() {
        for prf in [
            TransformersPrf::TorchCpuMt19937,
            TransformersPrf::TorchCudaPhilox {
                thread_capacity: 30_720,
            },
        ] {
            for (ratio, parameter) in [
                (1.0, ConfigParameter::GreenlistRatio),
                (0.25, ConfigParameter::Threshold),
            ] {
                let mut settings = profile(128, ratio, 1);
                settings.threshold = 0.0;
                let TransformersAlgorithm::RedGreen {
                    prf: device,
                    seeding_scheme,
                    ..
                } = &mut settings.algorithm;
                *device = prf;
                *seeding_scheme = TransformersSeedingScheme::SelfHash;
                assert_eq!(
                    TransformersDetector::from_profile(&settings).err(),
                    Some(BuildError::Config(ConfigError::InvalidOpenProbability {
                        parameter
                    })),
                    "{prf:?}, ratio={ratio}"
                );
            }
        }
    }

    #[test]
    fn evaluation_without_scored_tokens_is_neutral() {
        let detector = TransformersDetector::from_profile(&profile(128, 0.25, 2)).unwrap();
        let result = detector.evaluate(&[7, 11, 13], None);
        assert_eq!(result.num_scored_tokens, 0);
        assert_eq!(result.score, 0.0);
        assert_eq!(result.p_value, 1.0);
        assert!(matches!(
            result.details,
            Some(DetectionDetails::RedGreen {
                num_green_tokens: 0,
                green_fraction: None,
            })
        ));
    }

    #[test]
    fn scored_tokens_without_green_hits_have_a_zero_fraction() {
        // The configured ratio rounds down to an empty greenlist.
        let detector = TransformersDetector::from_profile(&profile(128, 0.001, 1)).unwrap();
        let result = detector.evaluate(&[3, 5, 11], None);
        assert_eq!(result.num_scored_tokens, 2);
        assert!(matches!(
            result.details,
            Some(DetectionDetails::RedGreen {
                num_green_tokens: 0,
                green_fraction: Some(0.0),
            })
        ));
    }

    #[test]
    fn evaluation_uses_configured_ratio_when_greenlist_size_rounds_down() {
        // Transformers 5.27.1, lefthash_fractional_size.
        let mut profile = profile(129, 0.3, 1);
        let TransformersAlgorithm::RedGreen {
            ignore_repeated_ngrams,
            bos_token_id,
            ..
        } = &mut profile.algorithm;
        *ignore_repeated_ngrams = false;
        *bos_token_id = Some(1);
        let detector = TransformersDetector::from_profile(&profile).unwrap();
        let result = detector.evaluate(&[7, 11, 13, 7, 11, 17, 0, 127], None);
        assert_eq!(result.num_scored_tokens, 7);
        assert!((result.score - (-0.08247860988423232)).abs() < 1e-14);
        assert!((result.p_value - 0.5328669363939076).abs() < 1e-14);
        let DetectionDetails::RedGreen {
            num_green_tokens,
            green_fraction,
        } = result.details.expect("Expected Red-Green statistics");
        assert_eq!(num_green_tokens, 2);
        assert_eq!(green_fraction, Some(2.0 / 7.0));
    }

    #[test]
    fn evaluation_matches_transformers_at_z_threshold() {
        // Transformers 5.27.1, lefthash_at_threshold.
        let mut profile = profile(128, 0.25, 1);
        let TransformersAlgorithm::RedGreen {
            ignore_repeated_ngrams,
            ..
        } = &mut profile.algorithm;
        *ignore_repeated_ngrams = false;
        let detector = TransformersDetector::from_profile(&profile).unwrap();
        let result = detector.evaluate(&[3; 4], None);
        assert_eq!(result.num_scored_tokens, 3);
        assert_eq!(result.score, 3.0);
        assert!((result.p_value - 0.0013498980316300957).abs() < 1e-16);
        let DetectionDetails::RedGreen {
            num_green_tokens,
            green_fraction,
        } = result.details.expect("Expected Red-Green statistics");
        assert_eq!(num_green_tokens, 3);
        assert_eq!(green_fraction, Some(1.0));
    }

    #[test]
    fn lefthash_counts_repeated_and_unique_ngrams_like_transformers_5_27_1() {
        let tokens = [4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 8];
        for (deduplicate, expected) in [(false, (9, 4)), (true, (5, 2))] {
            let mut profile = profile(128, 0.25, 3);
            let TransformersAlgorithm::RedGreen {
                ignore_repeated_ngrams,
                bos_token_id,
                ..
            } = &mut profile.algorithm;
            *ignore_repeated_ngrams = deduplicate;
            *bos_token_id = Some(1);
            let detector = TransformersDetector::from_profile(&profile).unwrap();
            assert_eq!(detector.count_tokens(&tokens), expected);
        }
    }

    #[test]
    fn selfhash_counts_after_bos_removal_like_transformers_5_27_1() {
        let mut profile = profile(128, 0.25, 1);
        let TransformersAlgorithm::RedGreen {
            seeding_scheme,
            ignore_repeated_ngrams,
            bos_token_id,
            ..
        } = &mut profile.algorithm;
        *seeding_scheme = TransformersSeedingScheme::SelfHash;
        *ignore_repeated_ngrams = false;
        *bos_token_id = Some(1);
        let detector = TransformersDetector::from_profile(&profile).unwrap();
        assert_eq!(
            detector.count_tokens(&[1, 7, 11, 13, 7, 11, 17, 0, 127]),
            (8, 1)
        );
    }

    #[test]
    fn no_scored_windows_yield_zero_counts() {
        let detector = TransformersDetector::from_profile(&profile(128, 0.25, 2)).unwrap();
        assert_eq!(detector.count_tokens(&[]), (0, 0));
        assert_eq!(detector.count_tokens(&[7, 11, 13]), (0, 0));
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
                Some(BuildError::Config(ConfigError::OutOfRange {
                    parameter: ConfigParameter::VocabSize,
                    min: 1,
                    max
                }))
            );
        }
    }

    #[test]
    fn context_width_must_leave_room_for_the_target() {
        for width in [0, usize::MAX] {
            assert_eq!(
                TransformersDetector::from_profile(&profile(11, 0.25, width)).err(),
                Some(BuildError::Config(ConfigError::OutOfRange {
                    parameter: ConfigParameter::ContextWidth,
                    min: 1,
                    max: usize::MAX - 1,
                }))
            );
        }
    }

    #[test]
    fn greenlist_ratio_must_be_strictly_between_zero_and_one() {
        for ratio in [-0.1, 0.0, 1.0, 1.1, f64::NAN] {
            assert_eq!(
                TransformersDetector::from_profile(&profile(11, ratio, 1)).err(),
                Some(BuildError::Config(ConfigError::InvalidOpenProbability {
                    parameter: ConfigParameter::GreenlistRatio,
                }))
            );
        }
    }

    #[test]
    fn lefthash_uses_only_the_immediate_predecessor_for_both_prfs() {
        for prf in [
            TransformersPrf::TorchCpuMt19937,
            TransformersPrf::TorchCudaPhilox {
                thread_capacity: 30_720,
            },
        ] {
            let generator =
                SeedGenerator::new(TransformersSeedingScheme::LeftHash, 15_485_863, prf);
            assert_eq!(generator.seed(&[3, 7]), 46_457_589);
            assert_eq!(generator.seed(&[3, 11]), 46_457_589);
            assert_eq!(generator.seed(&[13, 3, 11]), 46_457_589);
        }
    }

    #[test]
    fn cuda_selfhash_uses_the_recorded_gpu_permutation() {
        // The fixed table depends on the GPU even for a single-token window.
        for (thread_capacity, single, triple) in [
            (30_720, 24_835_641_853_151_367, 5_183_316_967_778_838),
            (
                73_728,
                11_281_210_253_574_693_846,
                11_281_210_253_574_693_846,
            ),
        ] {
            let generator = SeedGenerator::new(
                TransformersSeedingScheme::SelfHash,
                15_485_863,
                TransformersPrf::TorchCudaPhilox { thread_capacity },
            );
            assert_eq!(generator.seed(&[3]), single, "capacity = {thread_capacity}");
            assert_eq!(
                generator.seed(&[7, 11, 3]),
                triple,
                "capacity = {thread_capacity}"
            );
        }
    }

    #[test]
    fn cpu_selfhash_includes_the_target_in_the_window() {
        let generator = SeedGenerator::new(
            TransformersSeedingScheme::SelfHash,
            15_485_863,
            TransformersPrf::TorchCpuMt19937,
        );
        // Reference seeds from Transformers 5.27.1.
        assert_eq!(generator.seed(&[3]), 12_974_505_249_251_180_699);
        assert_eq!(generator.seed(&[7, 11, 3]), 11_126_170_155_911_504_069);
    }
}
