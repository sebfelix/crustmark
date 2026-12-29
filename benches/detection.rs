use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, TensorRtLlmAlgorithm,
    TensorRtLlmDeduplication, TensorRtLlmPrf, TensorRtLlmProfile, TensorRtLlmRelease,
    TransformersAlgorithm, TransformersPrf, TransformersProfile, TransformersRelease,
    TransformersSeedingScheme, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector,
    p_value_from_z_score,
};

const QWEN_FIXTURE: &str =
    include_str!("../tests/fixtures/text/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json");

fn qwen_token_ids() -> Vec<u32> {
    let fixture: serde_json::Value = serde_json::from_str(QWEN_FIXTURE).unwrap();

    let reference = fixture["references"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == "generated_unmarked_essay")
        .unwrap();

    serde_json::from_value(reference["in"]["token_ids"].clone()).unwrap()
}

fn vllm_profile(algorithm: VllmAlgorithm) -> Profile {
    Profile::Vllm(VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm,
        threshold: 0.01,
    })
}

fn sglang_profile(algorithm: SglangAlgorithm) -> Profile {
    Profile::Sglang(SglangProfile {
        release: crustmark::SglangRelease::V1_0_1,
        algorithm,
        threshold: 0.01,
    })
}

fn tensorrt_llm_profile(algorithm: TensorRtLlmAlgorithm) -> Profile {
    Profile::TensorRtLlm(TensorRtLlmProfile {
        release: TensorRtLlmRelease::V1_4_0_RC7,
        algorithm,
        threshold: 0.01,
    })
}

fn transformers_profile(
    seeding_scheme: TransformersSeedingScheme,
    prf: TransformersPrf,
) -> Profile {
    Profile::Transformers(TransformersProfile {
        release: TransformersRelease::V5_27_1,
        algorithm: TransformersAlgorithm::RedGreen {
            prf,
            seeding_scheme,
            hashing_key: 15_485_863,
            vocab_size: 151_936,
            greenlist_ratio: 0.25,
            context_width: 4,
            ignore_repeated_ngrams: true,
            bos_token_id: Some(151_643),
        },
        threshold: p_value_from_z_score(3.0),
    })
}

fn bench_detection(c: &mut Criterion) {
    let profiles = [
        (
            "vllm_gumbel",
            vllm_profile(VllmAlgorithm::Gumbel {
                prf: VllmPrf::Philox,
                key: 42,
                context_width: 4,
                deduplicate_contexts: true,
            }),
        ),
        (
            "vllm_dual_key_gumbel",
            vllm_profile(VllmAlgorithm::DualKeyGumbel {
                prf: VllmPrf::Philox,
                key: 42,
                context_width: 4,
                deduplicate_contexts: true,
                alpha: 0.1,
            }),
        ),
        (
            "sglang_gumbel",
            sglang_profile(SglangAlgorithm::Gumbel {
                prf: SglangPrf::MurmurHash3,
                key: 42,
                context_window: 4,
                max_contexts: 4096,
            }),
        ),
        (
            "sglang_synthid",
            sglang_profile(SglangAlgorithm::SynthId {
                keys: (1..=8).collect(),
                ngram_len: 5,
                context_history_size: 1024,
                skip_first_ngram_calls: false,
            }),
        ),
        (
            "sglang_dual_key_gumbel",
            sglang_profile(SglangAlgorithm::DualKeyGumbel {
                prf: SglangPrf::MurmurHash3,
                key_a: 42,
                key_b: 69,
                context_window: 4,
                max_contexts: 4096,
                mixing_probability: 0.25,
            }),
        ),
        (
            "tensorrt_llm_gumbel",
            tensorrt_llm_profile(TensorRtLlmAlgorithm::Gumbel {
                prf: TensorRtLlmPrf::Philox,
                key: 42,
                context_width: 4,
                deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
                deduplicate_contexts_max_history: Some(8192),
            }),
        ),
        (
            "tensorrt_llm_gumbel_dual_key",
            tensorrt_llm_profile(TensorRtLlmAlgorithm::GumbelDualKey {
                prf: TensorRtLlmPrf::Philox,
                key: 42,
                context_width: 4,
                deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
                deduplicate_contexts_max_history: Some(8192),
            }),
        ),
        (
            "transformers_lefthash",
            transformers_profile(
                TransformersSeedingScheme::LeftHash,
                TransformersPrf::TorchCpuMt19937,
            ),
        ),
        (
            "transformers_cuda_lefthash",
            transformers_profile(
                TransformersSeedingScheme::LeftHash,
                TransformersPrf::TorchCudaPhilox {
                    thread_capacity: 30_720,
                },
            ),
        ),
        (
            "transformers_selfhash",
            transformers_profile(
                TransformersSeedingScheme::SelfHash,
                TransformersPrf::TorchCpuMt19937,
            ),
        ),
        (
            "transformers_cuda_selfhash",
            transformers_profile(
                TransformersSeedingScheme::SelfHash,
                TransformersPrf::TorchCudaPhilox {
                    thread_capacity: 30_720,
                },
            ),
        ),
    ];
    let mut group = c.benchmark_group("detection");
    let qwen_tokens = qwen_token_ids();

    for (name, profile) in profiles {
        let detector = WatermarkDetector::from_profile(&profile).unwrap();

        for size in [100_usize, 1000, 4096] {
            let unique: Vec<u32> = (0..size as u32).collect();
            let repeated: Vec<u32> = (0..16).cycle().take(size).collect();

            for (scenario, token_ids) in [("unique", unique), ("repeated", repeated)] {
                group.throughput(Throughput::Elements(size as u64));

                group.bench_with_input(
                    BenchmarkId::new(format!("{name}/{scenario}"), size),
                    &token_ids,
                    |b, tokens| b.iter(|| detector.detect(black_box(tokens))),
                );
            }
        }

        group.throughput(Throughput::Elements(qwen_tokens.len() as u64));
        group.bench_with_input(
            BenchmarkId::new(format!("{name}/qwen"), qwen_tokens.len()),
            &qwen_tokens,
            |b, tokens| b.iter(|| detector.detect(black_box(tokens))),
        );
    }

    group.finish();
}

criterion_group!(benches, bench_detection);
criterion_main!(benches);
