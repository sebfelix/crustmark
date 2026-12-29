use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, TensorRtLlmAlgorithm,
    TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile, TensorRtLlmRelease,
    TransformersAlgorithm, TransformersPrf, TransformersProfile, TransformersRelease,
    TransformersSeedingScheme, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease,
};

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
