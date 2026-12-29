//! Check fixture coverage offline, including text cases that need the Hub for re-tokenization.
#[path = "common/cases.rs"]
mod cases;
#[path = "common/fixtures.rs"]
mod fixtures;

use crustmark::{SglangRelease, TensorRtLlmRelease, TransformersRelease, VllmRelease};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn collect_json(dir: &Path, paths: &mut BTreeSet<PathBuf>) {
    for entry in dir.read_dir().unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if entry.file_type().unwrap().is_dir() {
            collect_json(&path, paths);
        } else if path.extension().is_some_and(|ext| ext == "json") {
            paths.insert(path.strip_prefix(fixtures::root()).unwrap().to_owned());
        }
    }
}

fn registered_files() -> BTreeSet<PathBuf> {
    let mut files = BTreeSet::new();
    let mut register = |path: String| {
        assert!(
            files.insert(PathBuf::from(&path)),
            "duplicate registration: {path}"
        );
    };
    for &release in fixtures::VLLM_RELEASES {
        for algorithm in ["gumbel", "dual_key_gumbel"] {
            register(format!("tokens/vllm/{release}/{algorithm}.json"));
        }
    }
    for &release in fixtures::SGLANG_RELEASES {
        for algorithm in ["gumbel", "dual_key_gumbel"] {
            register(format!("tokens/sglang/{release}/{algorithm}.json"));
        }
    }
    // Fixed inputs used via include_str! in integration tests and PRF unit tests.
    for path in [
        "tokens/sglang/1.0.1/synthid.json",
        "tokens/tensorrt_llm/1.4.0rc7/philox.json",
        "tokens/tensorrt_llm/1.4.0rc7/gumbel.json",
        "tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json",
        "tokens/transformers/5.27.1/red_green.json",
        "tokens/transformers/5.27.1/red_green_cuda.json",
        "text/vllm/0.35.0/gumbel_qwen3_0_6b.json",
        "text/vllm/0.35.0/gumbel_qwen3_0_6b_generated.json",
        "text/vllm/0.35.0/dual_key_gumbel_qwen3_0_6b_generated.json",
        "text/sglang/1.0.1/gumbel_qwen3_0_6b_generated.json",
        "text/sglang/1.0.1/dual_key_gumbel_qwen3_0_6b_generated.json",
        "text/sglang/1.0.1/synthid_qwen3_0_6b_generated.json",
        "text/tensorrt_llm/1.4.0rc7/gumbel_qwen3_0_6b_generated.json",
        "text/tensorrt_llm/1.4.0rc7/gumbel_dual_key_qwen3_0_6b_generated.json",
        "text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json",
    ] {
        register(path.to_owned());
    }
    files
}

#[test]
fn every_fixture_is_registered_and_present() {
    let mut actual = BTreeSet::new();
    collect_json(fixtures::root(), &mut actual);
    let expected = registered_files();
    let missing: Vec<_> = expected.difference(&actual).collect();
    let extra: Vec<_> = actual.difference(&expected).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "missing: {missing:?}, unregistered: {extra:?}"
    );
}

#[test]
fn metadata_and_cases_match_the_registered_files() {
    for path in registered_files() {
        let data = fixtures::read_json(&fixtures::root().join(&path));
        let label = path.to_str().unwrap();
        let mut parts = label.split('/');
        let kind = parts.next().unwrap();
        let engine = parts.next().unwrap();
        let version = parts.next().unwrap();
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let algorithm = stem.split_once("_qwen3_").map_or(stem, |(algo, _)| algo);
        let algorithm = algorithm.strip_suffix("_cuda").unwrap_or(algorithm);
        let commit = match engine {
            "vllm" => VllmRelease::parse(version).unwrap().commit(),
            "sglang" => SglangRelease::parse(version).unwrap().commit(),
            "tensorrt_llm" => TensorRtLlmRelease::parse(version).unwrap().commit(),
            "transformers" => TransformersRelease::parse(version).unwrap().commit(),
            _ => panic!("unknown engine in {label}"),
        }
        .unwrap_or_else(|| panic!("no pinned commit for {label}"));
        assert_eq!(data["engine"], engine, "{label}");
        assert_eq!(data["algorithm"], algorithm, "{label}");
        assert_eq!(data["version"], version, "{label}");
        assert_eq!(data["commit"], commit, "{label}");
        if stem == "red_green_cuda" {
            assert_eq!(data["device"], "cuda_replay", "{label}");
            assert_eq!(data["thread_capacity"], 30_720, "{label}");
        }
        if kind == "text" {
            assert_eq!(data["tokenizer"]["repo_id"], "Qwen/Qwen3-0.6B", "{label}");
            assert_eq!(
                data["tokenizer"]["commit"], "c1899de289a04d12100db370d81485cdf75e47ca",
                "{label}"
            );
        }
        cases::check(&data, label, kind, engine, stem);
    }
}
