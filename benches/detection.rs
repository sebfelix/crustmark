use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use crustmark::{
    Profile, SglangAlgorithm, SglangPrf, SglangProfile, VllmAlgorithm, VllmPrf, VllmProfile,
    VllmRelease, WatermarkDetector,
};

fn vllm_profile(algorithm: VllmAlgorithm) -> Profile {
    Profile::Vllm(VllmProfile {
        release: VllmRelease::V0_35_0,
        algorithm,
        prf: VllmPrf::Philox,
        key: 42,
        context_width: 4,
        deduplicate_contexts: true,
        threshold: 0.01,
    })
}

fn sglang_profile(algorithm: SglangAlgorithm) -> Profile {
    Profile::Sglang(SglangProfile {
        release: crustmark::SglangRelease::V1_0_1,
        algorithm,
        prf: SglangPrf::MurmurHash3,
        key: 42,
        context_window: 4,
        max_contexts: 4096,
        threshold: 0.01,
    })
}

fn bench_detection(c: &mut Criterion) {
    let profiles = [
        ("vllm_gumbel", vllm_profile(VllmAlgorithm::Gumbel)),
        (
            "vllm_dual_key_gumbel",
            vllm_profile(VllmAlgorithm::DualKeyGumbel { alpha: 0.1 }),
        ),
        ("sglang_gumbel", sglang_profile(SglangAlgorithm::Gumbel)),
        (
            "sglang_dual_key_gumbel",
            sglang_profile(SglangAlgorithm::DualKeyGumbel {
                key_b: 69,
                mixing_probability: 0.25,
            }),
        ),
    ];
    let mut group = c.benchmark_group("detection");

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
    }

    group.finish();
}

criterion_group!(benches, bench_detection);
criterion_main!(benches);
