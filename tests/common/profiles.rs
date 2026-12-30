use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, TensorRtLlmAlgorithm,
    TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile, TensorRtLlmRelease,
    TransformersAlgorithm, TransformersPrf, TransformersProfile, TransformersRelease,
    TransformersSeedingScheme, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease,
};

/// One small, valid profile per scheme. Keep the keys explicit so the same
/// profiles can exercise equality and key redaction without constructing detectors.
pub fn profiles(key: u64, second_key: u64) -> Vec<Profile> {
    let vllm = |algorithm| {
        Profile::Vllm(VllmProfile {
            release: VllmRelease::V0_36_0,
            algorithm,
            threshold: 0.01,
        })
    };
    let sglang = |algorithm| {
        Profile::Sglang(SglangProfile {
            release: SglangRelease::V1_0_1,
            algorithm,
            threshold: 0.01,
        })
    };
    let tensorrt = |algorithm| {
        Profile::TensorRtLlm(TensorRtLlmProfile {
            release: TensorRtLlmRelease::V1_4_0_RC7,
            algorithm,
            threshold: 0.01,
        })
    };
    let mut profiles = vec![
        vllm(VllmAlgorithm::Gumbel {
            prf: VllmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: true,
        }),
        vllm(VllmAlgorithm::DualKeyGumbel {
            prf: VllmPrf::Philox,
            key,
            alpha: 0.1,
            context_width: 2,
            deduplicate_contexts: true,
        }),
        sglang(SglangAlgorithm::Gumbel {
            prf: SglangPrf::MurmurHash3,
            key,
            context_window: 2,
            max_contexts: 4096,
        }),
        sglang(SglangAlgorithm::DualKeyGumbel {
            prf: SglangPrf::MurmurHash3,
            key_a: key,
            key_b: second_key,
            mixing_probability: 0.5,
            context_window: 2,
            max_contexts: 4096,
        }),
        sglang(SglangAlgorithm::SynthId {
            keys: vec![-(key as i64), second_key as i64],
            ngram_len: 3,
            context_history_size: 4,
            skip_first_ngram_calls: false,
        }),
        tensorrt(TensorRtLlmAlgorithm::Gumbel {
            prf: TensorRtLlmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
            deduplicate_contexts_max_history: None,
        }),
        tensorrt(TensorRtLlmAlgorithm::GumbelDualKey {
            prf: TensorRtLlmPrf::Philox,
            key,
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
            deduplicate_contexts_max_history: None,
        }),
    ];
    for prf in [
        TransformersPrf::TorchCpuMt19937,
        TransformersPrf::TorchCudaPhilox {
            thread_capacity: 30_720,
        },
    ] {
        for seeding_scheme in [
            TransformersSeedingScheme::LeftHash,
            TransformersSeedingScheme::SelfHash,
        ] {
            profiles.push(Profile::Transformers(TransformersProfile {
                release: TransformersRelease::V5_27_1,
                algorithm: TransformersAlgorithm::RedGreen {
                    prf,
                    seeding_scheme,
                    hashing_key: key,
                    vocab_size: 128,
                    greenlist_ratio: 0.25,
                    context_width: 2,
                    ignore_repeated_ngrams: true,
                    bos_token_id: Some(1),
                },
                threshold: 0.01,
            }));
        }
    }
    profiles
}
