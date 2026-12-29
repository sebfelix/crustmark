use std::collections::{HashMap, HashSet};

use crustmark::{
    Profile, SchemeId, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease,
    TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile,
    TensorRtLlmRelease, TensorRtLlmSchemeId, TransformersAlgorithm, TransformersPrf,
    TransformersProfile, TransformersRelease, TransformersSeedingScheme, Version, VllmAlgorithm,
    VllmPrf, VllmProfile, VllmRelease, VllmSchemeId, resolve,
};

#[test]
fn parsed_releases_find_their_constants_in_hash_sets() {
    assert!(HashSet::from([VllmRelease::V0_36_0]).contains(&VllmRelease::parse("0.36.0").unwrap()));
    assert!(
        HashSet::from([SglangRelease::V1_0_1]).contains(&SglangRelease::parse("1.0.1").unwrap())
    );
    assert!(
        HashSet::from([TensorRtLlmRelease::V1_4_0_RC7])
            .contains(&TensorRtLlmRelease::parse("1.4.0rc7").unwrap())
    );
    assert!(
        HashSet::from([TransformersRelease::V5_27_1])
            .contains(&TransformersRelease::parse("5.27.1").unwrap())
    );
}

#[test]
fn version_keys_distinguish_candidates_stable_releases_and_patches() {
    let mut versions = HashSet::from([
        Version::rc(1, 4, 0, 0),
        Version::rc(1, 4, 0, 1),
        Version::new(1, 4, 0),
        Version::new(1, 4, 1),
    ]);
    assert_eq!(versions.len(), 4);
    assert!(!versions.insert("1.4.0rc0".parse().unwrap()));
    assert!(!versions.insert("1.4.0".parse().unwrap()));
}

#[test]
fn scheme_keys_group_compatible_patches_and_distinguish_engines() {
    let mut counts = HashMap::new();
    for version in ["0.36.0", "0.36.42"] {
        let profile = Profile::Vllm(VllmProfile {
            release: VllmRelease::parse(version).unwrap(),
            algorithm: VllmAlgorithm::Gumbel {
                prf: VllmPrf::Philox,
                key: 42,
                context_width: 2,
                deduplicate_contexts: true,
            },
            threshold: 0.01,
        });
        *counts.entry(resolve(&profile).unwrap()).or_insert(0) += 1;
    }
    let vllm = SchemeId::Vllm(VllmSchemeId::GumbelPhiloxV1);
    let tensorrt = SchemeId::TensorRtLlm(TensorRtLlmSchemeId::GumbelPhiloxV1);
    assert_eq!(counts.get(&vllm), Some(&2));
    assert!(!counts.contains_key(&tensorrt));
}

fn check_key(make_profile: impl Fn(u64) -> Profile) {
    // Change only one key. Both debug formats must hide the change.
    let profile = make_profile(123_456_789);
    let other = make_profile(987_654_321);
    assert_eq!(profile.clone(), profile);
    assert_ne!(profile, other);
    for (first, second) in [
        (format!("{profile:?}"), format!("{other:?}")),
        (format!("{profile:#?}"), format!("{other:#?}")),
    ] {
        assert!(first.contains("[REDACTED]"));
        assert_eq!(first, second);
    }
}

#[test]
fn vllm_profiles_compare_and_redact_master_keys() {
    let profile = |algorithm| {
        Profile::Vllm(VllmProfile {
            release: VllmRelease::V0_36_0,
            algorithm,
            threshold: 0.01,
        })
    };
    check_key(|key| {
        profile(VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: true,
        })
    });
    check_key(|key| {
        profile(VllmAlgorithm::DualKeyGumbel {
            prf: VllmPrf::Philox,
            key,
            alpha: 0.1,
            context_width: 2,
            deduplicate_contexts: true,
        })
    });
}

#[test]
fn sglang_profiles_compare_and_redact_each_key() {
    let profile = |algorithm| {
        Profile::Sglang(SglangProfile {
            release: SglangRelease::V1_0_1,
            algorithm,
            threshold: 0.01,
        })
    };
    check_key(|key| {
        profile(SglangAlgorithm::Gumbel {
            prf: SglangPrf::MurmurHash3,
            key,
            context_window: 2,
            max_contexts: 4096,
        })
    });
    let dual = |key_a, key_b| {
        profile(SglangAlgorithm::DualKeyGumbel {
            prf: SglangPrf::MurmurHash3,
            key_a,
            key_b,
            mixing_probability: 0.5,
            context_window: 2,
            max_contexts: 4096,
        })
    };
    check_key(|key| dual(key, 43));
    check_key(|key| dual(42, key));
    let synthid = |keys| {
        profile(SglangAlgorithm::SynthId {
            keys,
            ngram_len: 3,
            context_history_size: 4,
            skip_first_ngram_calls: false,
        })
    };
    check_key(|key| synthid(vec![-(key as i64), 43]));
    check_key(|key| synthid(vec![-42, key as i64]));
}

#[test]
fn tensorrt_llm_profiles_compare_and_redact_keys() {
    let profile = |algorithm| {
        Profile::TensorRtLlm(TensorRtLlmProfile {
            release: TensorRtLlmRelease::V1_4_0_RC7,
            algorithm,
            threshold: 0.01,
        })
    };
    check_key(|key| {
        profile(TensorRtLlmAlgorithm::Gumbel {
            prf: TensorRtLlmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
            deduplicate_contexts_max_history: None,
        })
    });
    check_key(|key| {
        profile(TensorRtLlmAlgorithm::GumbelDualKey {
            prf: TensorRtLlmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
            deduplicate_contexts_max_history: None,
        })
    });
}

#[test]
fn transformers_profiles_compare_and_redact_hashing_keys() {
    check_key(|hashing_key| {
        Profile::Transformers(TransformersProfile {
            release: TransformersRelease::V5_27_1,
            algorithm: TransformersAlgorithm::RedGreen {
                prf: TransformersPrf::TorchCpuMt19937,
                seeding_scheme: TransformersSeedingScheme::LeftHash,
                hashing_key,
                vocab_size: 128,
                greenlist_ratio: 0.25,
                context_width: 1,
                ignore_repeated_ngrams: false,
                bos_token_id: None,
            },
            threshold: 0.01,
        })
    });
}
