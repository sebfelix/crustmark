#[path = "common/assertions.rs"]
mod assertions;
use assertions::assert_relative;

use crustmark::{
    Detection, DetectionDetails, Profile, TransformersAlgorithm, TransformersPrf,
    TransformersProfile, TransformersRelease, WatermarkDetector, p_value_from_z_score,
};
use serde_json::{Value, from_value};

const RELEASE: TransformersRelease = TransformersRelease::V5_27_1;
const TOKENS: &str = include_str!("fixtures/tokens/transformers/5.27.1/red_green.json");
const CUDA: &str = include_str!("fixtures/tokens/transformers/5.27.1/red_green_cuda.json");
const TEXT: &str =
    include_str!("fixtures/text/transformers/5.27.1/red_green_qwen3_0_6b_generated.json");
const MODEL: &str = "Qwen/Qwen3-0.6B";
const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";

fn fixture(json: &str, device: &str) -> Value {
    let data: Value = serde_json::from_str(json).unwrap();
    assert_eq!(data["engine"], "transformers");
    assert_eq!(data["version"], RELEASE.to_string());
    assert_eq!(RELEASE.commit(), Some(data["commit"].as_str().unwrap()));
    assert_eq!(data["algorithm"], "red_green");
    assert_eq!(data["device"], device);
    assert_eq!(data["torch"], "2.13.0+cpu");
    data
}

fn profile(input: &Value, prf: TransformersPrf) -> Profile {
    Profile::Transformers(TransformersProfile {
        release: RELEASE,
        algorithm: TransformersAlgorithm::RedGreen {
            prf,
            seeding_scheme: input["seeding_scheme"].as_str().unwrap().parse().unwrap(),
            hashing_key: input["hashing_key"].as_u64().unwrap(),
            vocab_size: from_value(input["vocab_size"].clone()).unwrap(),
            greenlist_ratio: input["greenlist_ratio"].as_f64().unwrap(),
            context_width: from_value(input["context_width"].clone()).unwrap(),
            ignore_repeated_ngrams: input["ignore_repeated_ngrams"].as_bool().unwrap(),
            bos_token_id: from_value(input["bos_token_id"].clone()).unwrap(),
        },
        threshold: p_value_from_z_score(input["z_threshold"].as_f64().unwrap()),
    })
}

fn check(result: Detection, case: &Value) {
    let name = case["name"].as_str().unwrap();
    let expected = &case["out"];
    assert_eq!(
        expected["num_scored_tokens"], result.num_scored_tokens,
        "{name}"
    );
    assert_eq!(expected["is_watermarked"], result.is_watermarked, "{name}");
    let Some(DetectionDetails::RedGreen {
        num_green_tokens,
        green_fraction: Some(fraction),
        ..
    }) = result.details
    else {
        panic!("{name}: missing Red-Green statistics");
    };
    assert_eq!(expected["num_green_tokens"], num_green_tokens, "{name}");
    for (field, actual) in [
        ("green_fraction", fraction),
        ("z_score", result.score),
        ("p_value", result.p_value),
    ] {
        let reference = expected[field].as_f64().unwrap();
        assert_relative(actual, reference, 1e-12, &format!("{name} {field}"));
    }
}

#[test]
fn token_cases_match_transformers_cpu() {
    check_token_cases(fixture(TOKENS, "cpu"), TransformersPrf::TorchCpuMt19937, 30);
}

#[test]
fn token_cases_match_transformers_on_both_cuda_devices() {
    let replay = fixture(CUDA, "cuda_replay");
    let laptop: Value = serde_json::from_str(include_str!(
        "reference_generators/transformers/cuda.rtx-pro-1000.json"
    ))
    .unwrap();
    let quadro: Value = serde_json::from_str(include_str!(
        "reference_generators/transformers/cuda.quadro-rtx-6000.json"
    ))
    .unwrap();

    // The independently recorded CPU replay used the laptop's thread capacity.
    assert_eq!(laptop["capacity"], replay["thread_capacity"]);
    assert_eq!(laptop["references"], replay["references"]);
    for (report, thread_capacity) in [(laptop, 30_720), (quadro, 73_728)] {
        assert_eq!(report["capacity"], thread_capacity);
        let cases = report["references"].as_array().unwrap();
        for (case, baseline) in cases.iter().zip(replay["references"].as_array().unwrap()) {
            assert_eq!(case["name"], baseline["name"]);
            assert_eq!(case["in"], baseline["in"]);
        }
        check_token_cases(
            report,
            TransformersPrf::TorchCudaPhilox { thread_capacity },
            10,
        );
    }
}

fn check_token_cases(data: Value, prf: TransformersPrf, count: usize) {
    let cases = data["references"].as_array().unwrap();
    assert_eq!(cases.len(), count);
    for case in cases {
        let input = &case["in"];
        let ids: Vec<u32> = from_value(input["token_ids"].clone()).unwrap();
        let detector = WatermarkDetector::from_profile(&profile(input, prf)).unwrap();
        check(detector.detect(&ids), case);
        // A separate prompt must leave the completion-only reference unchanged.
        check(detector.detect_with_prompt(&ids, &[17, 23, 42]), case);
    }
}

#[test]
fn qwen_completions_match_with_correct_key_wrong_key_and_no_watermark() {
    let data = fixture(TEXT, "cpu");
    assert_eq!(data["tokenizer"]["repo_id"], MODEL);
    assert_eq!(data["tokenizer"]["commit"], REVISION);
    let cases = data["references"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    for scheme in ["lefthash", "selfhash"] {
        for label in ["marked", "wrong_key", "unmarked"] {
            let name = format!("{scheme}_{label}");
            let case = cases.iter().find(|c| c["name"] == name).unwrap();
            let input = &case["in"];
            assert_eq!(input["seeding_scheme"], scheme);
            assert_eq!(case["out"]["is_watermarked"], label == "marked", "{name}");
            let sample = if label == "unmarked" {
                "unmarked"
            } else {
                scheme
            };
            assert_eq!(case["sample"], sample);
            let ids: Vec<u32> = from_value(data["samples"][sample]["token_ids"].clone()).unwrap();
            assert_eq!(ids.len(), 96);
            let detector =
                WatermarkDetector::from_profile(&profile(input, TransformersPrf::TorchCpuMt19937))
                    .unwrap();
            check(detector.detect(&ids), case);
        }
    }
}

#[cfg(feature = "hub")]
#[test]
#[ignore = "downloads a pinned tokenizer from the Hugging Face Hub"]
fn pinned_qwen_text_matches_transformers_cpu() {
    let tokenizer = crustmark::TokenizerSpec {
        repo_id: MODEL.into(),
        commit: REVISION.into(),
    }
    .load()
    .unwrap();
    let data = fixture(TEXT, "cpu");
    for case in data["references"].as_array().unwrap() {
        let sample = &data["samples"][case["sample"].as_str().unwrap()];
        let text = sample["text"].as_str().unwrap();
        let detector = crustmark::TextDetector::from_profile(
            &profile(&case["in"], TransformersPrf::TorchCpuMt19937),
            tokenizer.clone(),
        )
        .unwrap();
        let ids = detector.token_ids(text).unwrap();
        assert_eq!(serde_json::json!(ids), sample["token_ids"]);
        check(detector.detect_text(text).unwrap(), case);
    }
}
