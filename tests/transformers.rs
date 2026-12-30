use crustmark::{
    BuildError, ConfigError, ConfigParameter, DetectionDetails, Engine, Profile, ResolveError,
    SchemeId, TransformersAlgorithm, TransformersPrf, TransformersProfile, TransformersRelease,
    TransformersSchemeId, TransformersSeedingScheme, WatermarkDetector, p_value_from_z_score,
    resolve,
};

fn settings(seeding_scheme: TransformersSeedingScheme) -> TransformersProfile {
    TransformersProfile {
        release: TransformersRelease::V5_27_1,
        algorithm: TransformersAlgorithm::RedGreen {
            prf: TransformersPrf::TorchCpuMt19937,
            seeding_scheme,
            hashing_key: 15_485_863,
            vocab_size: 128,
            greenlist_ratio: 0.25,
            context_width: 1,
            ignore_repeated_ngrams: false,
            bos_token_id: Some(1),
        },
        threshold: p_value_from_z_score(3.0),
    }
}

fn cuda_profile(scheme: TransformersSeedingScheme, thread_capacity: u32, n: usize) -> Profile {
    let mut profile = settings(scheme);
    let TransformersAlgorithm::RedGreen {
        prf, vocab_size, ..
    } = &mut profile.algorithm
    else {
        panic!("expected Red-Green profile")
    };
    *prf = TransformersPrf::TorchCudaPhilox { thread_capacity };
    *vocab_size = n;
    Profile::Transformers(profile)
}

#[test]
fn cuda_rejects_zero_capacity_before_building_the_seed_generator() {
    for scheme in [
        TransformersSeedingScheme::LeftHash,
        TransformersSeedingScheme::SelfHash,
    ] {
        let profile = cuda_profile(scheme, 0, 32);
        assert!(resolve(&profile).is_ok());
        assert_eq!(
            WatermarkDetector::from_profile(&profile).err(),
            Some(BuildError::Config(ConfigError::Zero {
                parameter: ConfigParameter::ThreadCapacity,
            }))
        );
    }
}

#[test]
fn cuda_lefthash_matches_the_recorded_greenlist_after_bos_removal() {
    let profile = cuda_profile(TransformersSeedingScheme::LeftHash, 30_720, 32);
    let detector = WatermarkDetector::from_profile(&profile).unwrap();
    // Transformers 5.27.1, PyTorch 2.13 CUDA, predecessor 3.
    let green = [10, 23, 14, 0, 6, 19, 5, 30];
    for target in 0..32 {
        let result = detector.detect(&[1, 3, target]);
        assert_eq!(result.num_scored_tokens, 1);
        assert!(
            matches!(
                result.details,
                Some(DetectionDetails::RedGreen { num_green_tokens, .. })
                    if num_green_tokens == usize::from(green.contains(&target))
            ),
            "target = {target}"
        );
    }
}

#[test]
fn cuda_lefthash_uses_the_generating_gpus_thread_capacity() {
    // At vocabulary size 151,936 these targets belong to opposite greenlists
    // for the same predecessor and key in the two GPU reports.
    for (capacity, green, red) in [(30_720, 151_437, 138_616), (73_728, 138_616, 151_437)] {
        let profile = cuda_profile(TransformersSeedingScheme::LeftHash, capacity, 151_936);
        let detector = WatermarkDetector::from_profile(&profile).unwrap();
        for (target, expected) in [(green, 1), (red, 0)] {
            let result = detector.detect(&[3, target]);
            assert_eq!(result.num_scored_tokens, 1);
            assert!(
                matches!(
                    result.details,
                    Some(DetectionDetails::RedGreen { num_green_tokens, .. })
                        if num_green_tokens == expected
                ),
                "capacity = {capacity}, target = {target}"
            );
        }
    }
}

#[test]
fn cuda_selfhash_uses_each_candidate_to_seed_its_own_greenlist() {
    let profile = cuda_profile(TransformersSeedingScheme::SelfHash, 30_720, 32);
    let detector = WatermarkDetector::from_profile(&profile).unwrap();
    // cuda_probe.py replay with the GPU-verified table and context width 1.
    // These are the candidates present in their own greenlists.
    let hits = [12, 14, 18, 21, 24, 27, 28, 30];
    for target in 0..32 {
        // Token 3 is a recorded miss. The extra token satisfies the minimum length.
        let result = detector.detect(&[3, target]);
        assert_eq!(result.num_scored_tokens, 2);
        assert!(
            matches!(
                result.details,
                Some(DetectionDetails::RedGreen { num_green_tokens, .. })
                    if num_green_tokens == usize::from(hits.contains(&target))
            ),
            "target = {target}"
        );
    }
}

#[test]
fn profile_resolves_both_schemes_and_preserves_release_commit() {
    for (scheme, expected) in [
        (
            TransformersSeedingScheme::LeftHash,
            TransformersSchemeId::RedGreenLeftHashTorchCpuV1,
        ),
        (
            TransformersSeedingScheme::SelfHash,
            TransformersSchemeId::RedGreenSelfHashTorchCpuV1,
        ),
    ] {
        let profile = Profile::Transformers(settings(scheme));
        assert_eq!(profile.commit(), TransformersRelease::V5_27_1.commit());
        assert_eq!(resolve(&profile), Ok(SchemeId::Transformers(expected)));

        let mut patch = settings(scheme);
        patch.release = TransformersRelease::parse("5.27.42").unwrap();
        let profile = Profile::Transformers(patch);
        assert_eq!(profile.commit(), None);
        assert_eq!(resolve(&profile), Ok(SchemeId::Transformers(expected)));
        WatermarkDetector::from_profile(&profile).unwrap();
    }
}

#[test]
fn unsupported_versions_parse_but_fail_resolution_and_detector_construction() {
    // Releases before 5.23.0 use a different p-value approximation.
    for version in ["5.22.2", "5.27.1rc1", "5.28.0rc1", "5.28.0"] {
        let mut settings = settings(TransformersSeedingScheme::LeftHash);
        settings.release = TransformersRelease::parse(version).unwrap();
        let expected = ResolveError::UnsupportedRelease {
            engine: Engine::Transformers,
            version: settings.release.version,
        };
        let profile = Profile::Transformers(settings);
        assert_eq!(resolve(&profile).unwrap_err(), expected, "{version}");
        assert_eq!(
            WatermarkDetector::from_profile(&profile).err(),
            Some(BuildError::Resolve(expected)),
            "{version}"
        );
    }
}

#[test]
fn both_schemes_require_a_strictly_smaller_p_value() {
    // Transformers 5.27.1 scores three green targets at z = 3 for both inputs.
    for (scheme, len) in [
        (TransformersSeedingScheme::LeftHash, 4),
        (TransformersSeedingScheme::SelfHash, 3),
    ] {
        let detector =
            WatermarkDetector::from_profile(&Profile::Transformers(settings(scheme))).unwrap();
        let tokens = [3; 5];
        let at = detector.detect(&tokens[..len]);
        assert_eq!(at.num_scored_tokens, 3);
        assert_eq!(at.score, 3.0);
        assert_eq!(at.p_value, p_value_from_z_score(3.0));
        assert!(!at.is_watermarked);
        assert!(matches!(
            at.details,
            Some(DetectionDetails::RedGreen {
                num_green_tokens: 3,
                green_fraction: Some(1.0),
                ..
            })
        ));
        assert!(detector.detect(&tokens).is_watermarked);
        assert!(!detector.detect(&tokens[..len - 1]).is_watermarked);
    }
}

#[test]
fn prompt_cannot_supply_missing_context_after_bos_removal() {
    let profile = Profile::Transformers(settings(TransformersSeedingScheme::LeftHash));
    let detector = WatermarkDetector::from_profile(&profile).unwrap();
    let result = detector.detect_with_prompt(&[1, 3], &[3; 5]);
    assert_eq!(result.num_scored_tokens, 0);
    assert_eq!(result.score, 0.0);
    assert_eq!(result.p_value, 1.0);
    assert!(!result.is_watermarked);
    assert!(matches!(
        result.details,
        Some(DetectionDetails::RedGreen {
            num_green_tokens: 0,
            green_fraction: None,
            ..
        })
    ));
}

#[test]
fn build_errors_identify_invalid_algorithm_settings_and_thresholds() {
    let mut profile = settings(TransformersSeedingScheme::LeftHash);
    let TransformersAlgorithm::RedGreen {
        greenlist_ratio, ..
    } = &mut profile.algorithm
    else {
        unreachable!()
    };
    *greenlist_ratio = 1.0;
    let mut invalid_threshold = settings(TransformersSeedingScheme::LeftHash);
    invalid_threshold.threshold = 0.0;
    for (settings, parameter) in [
        (profile, ConfigParameter::GreenlistRatio),
        (invalid_threshold, ConfigParameter::Threshold),
    ] {
        assert_eq!(
            WatermarkDetector::from_profile(&Profile::Transformers(settings)).err(),
            Some(BuildError::Config(ConfigError::InvalidOpenProbability {
                parameter
            }))
        );
    }
}
