use crustmark::{
    Profile, SchemeId, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, VllmSchemeId,
    WatermarkDetector, resolve,
};
use std::io;
use std::path::{Path, PathBuf};

const REL_TOL: f64 = 1e-12;
// PyTorch gammaincc and spec_math igamc differ by up to 1.09e-9 on these inputs.
const GENERAL_GAMMA_REL_TOL: f64 = 2e-9;
// The upstream binomial tail sums log probabilities in PyTorch.
const SYNTHID_REL_TOL: f64 = 1e-10;

struct ExpectedFixture {
    release: VllmRelease,
    algorithm: &'static str,
    prf: VllmPrf,
    scheme: SchemeId,
}

impl ExpectedFixture {
    const fn gumbel_philox_v1(release: VllmRelease) -> Self {
        Self {
            release,
            algorithm: "gumbel",
            prf: VllmPrf::Philox,
            scheme: SchemeId::Vllm(VllmSchemeId::GumbelPhiloxV1),
        }
    }

    const fn dual_key_gumbel_philox_v1(release: VllmRelease) -> Self {
        Self {
            release,
            algorithm: "dual_key_gumbel",
            prf: VllmPrf::Philox,
            scheme: SchemeId::Vllm(VllmSchemeId::DualKeyGumbelPhiloxV1),
        }
    }

    const fn synthid_text_philox_v1(release: VllmRelease) -> Self {
        Self {
            release,
            algorithm: "synthid_text",
            prf: VllmPrf::Philox,
            scheme: SchemeId::Vllm(VllmSchemeId::SynthIdTextPhiloxV1),
        }
    }

    fn path(&self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/tokens/vllm")
            .join(self.release.to_string())
            .join(format!("{}.json", self.algorithm))
    }
}

// Keep the expected mappings independent of the production resolver.
const VLLM_FIXTURES: &[ExpectedFixture] = &[
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_30_0),
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_31_0),
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_32_0),
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_33_0),
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_34_0),
    ExpectedFixture::gumbel_philox_v1(VllmRelease::V0_35_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_30_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_31_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_32_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_33_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_34_0),
    ExpectedFixture::dual_key_gumbel_philox_v1(VllmRelease::V0_35_0),
    ExpectedFixture::synthid_text_philox_v1(VllmRelease::Pr70164B5e5b3b),
];

fn assert_eq_rel(case: &str, field: &str, left: f64, right: f64, rel_tolerance: f64) {
    let difference = (left - right).abs();
    let tolerance = rel_tolerance * left.abs().max(right.abs());
    assert!(
        difference <= tolerance,
        "{case} {field}: left={left}, right={right}, difference={difference}, tolerance={tolerance}"
    );
}

fn json_paths(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut paths = Vec::new();

    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();

        if entry.file_type()?.is_dir() {
            paths.extend(json_paths(&path)?);
        } else if path.extension().is_some_and(|ext| ext == "json") {
            paths.push(path);
        }
    }

    paths.sort();
    Ok(paths)
}

fn assert_dual_key_cases(path: &Path, references: &[serde_json::Value]) {
    const CASES: &[&str] = &[
        "basic",
        "empty",
        "single_high_token",
        "long_repeated_deduplicated",
        "long_repeated_all_scored",
        "long_varied_high_key",
        "gumbel_like_positive",
        "width_one_zero_key",
        "max_key_width_five",
        "alternating_keys_positive",
    ];
    const ALPHAS: &[f64] = &[0.0, 0.1, 0.2, 0.5, 0.8, 1.0];

    assert_eq!(
        references.len(),
        CASES.len() * ALPHAS.len(),
        "{}",
        path.display()
    );
    for case in CASES {
        for &alpha in ALPHAS {
            let name = format!("{case}_alpha_{alpha:.1}");
            let reference = references
                .iter()
                .find(|r| r["name"] == name)
                .unwrap_or_else(|| panic!("Missing {name} in {}", path.display()));
            assert_eq!(reference["in"]["alpha"], alpha, "{} {name}", path.display());
        }
    }
}

fn assert_synthid_cases(path: &Path, references: &[serde_json::Value]) {
    let cases = [
        "synthid-text-philox-key42-cw4",
        "wrong_key_43",
        "wrong_key_44",
        "empty",
        "repeated_deduplicated",
        "repeated_all_scored",
        "width_one_zero_key",
        "max_key_width_five",
        "depth_1",
        "depth_16",
        "depth_31",
        "depth_32",
    ];
    assert_eq!(references.len(), cases.len(), "{}", path.display());
    for name in cases {
        assert!(
            references.iter().any(|r| r["name"] == name),
            "Missing {name} in {}",
            path.display()
        );
    }
}

fn test_single_fixture(expected: &ExpectedFixture) {
    let path = expected.path();
    let fixture =
        std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
    let json: serde_json::Value = serde_json::from_str(&fixture).unwrap();

    assert_eq!(json["engine"], "vllm", "{}", path.display());
    let release = json["version"]
        .as_str()
        .unwrap()
        .parse::<VllmRelease>()
        .unwrap();
    assert_eq!(release, expected.release, "{}", path.display());
    assert_eq!(json["commit"], release.commit(), "{}", path.display());
    let algorithm = json["algorithm"].as_str().unwrap();
    assert_eq!(algorithm, expected.algorithm, "{}", path.display());

    let references = json["references"].as_array().unwrap();
    assert!(
        !references.is_empty(),
        "No references in {}",
        path.display()
    );

    if expected.scheme == SchemeId::Vllm(VllmSchemeId::DualKeyGumbelPhiloxV1) {
        assert_dual_key_cases(&path, references);
    } else if expected.scheme == SchemeId::Vllm(VllmSchemeId::SynthIdTextPhiloxV1) {
        assert_synthid_cases(&path, references);
    }

    for r in references {
        let case = format!("{} {}", path.display(), r["name"]);
        let input = r["in"].as_object().unwrap();
        let prf = input["prf"].as_str().unwrap().parse::<VllmPrf>().unwrap();
        assert_eq!(prf, expected.prf, "{}", path.display());

        let key = input["key"].as_u64().unwrap();
        let context_width = usize::try_from(input["context_width"].as_u64().unwrap()).unwrap();
        let deduplicate_contexts = input["deduplicate_contexts"].as_bool().unwrap();
        let algorithm = match algorithm {
            "gumbel" => VllmAlgorithm::Gumbel {
                prf,
                key,
                context_width,
                deduplicate_contexts,
            },
            "dual_key_gumbel" => VllmAlgorithm::DualKeyGumbel {
                prf,
                key,
                context_width,
                deduplicate_contexts,
                alpha: input
                    .get("alpha")
                    .and_then(serde_json::Value::as_f64)
                    .unwrap_or_else(|| panic!("Missing or invalid alpha in {case}")),
            },
            "synthid_text" => VllmAlgorithm::SynthIdText {
                prf,
                key,
                context_width,
                deduplicate_contexts,
                depth: input["depth"]
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .unwrap_or_else(|| panic!("Missing or invalid depth in {case}")),
            },
            name => panic!("Unknown algorithm {name} in {case}"),
        };
        let p_value_tol = match algorithm {
            VllmAlgorithm::DualKeyGumbel { alpha, .. } if !matches!(alpha, 0.0 | 0.5 | 1.0) => {
                GENERAL_GAMMA_REL_TOL
            }
            VllmAlgorithm::SynthIdText { .. } => SYNTHID_REL_TOL,
            _ => REL_TOL,
        };

        let profile = Profile::Vllm(VllmProfile {
            release,
            algorithm,
            threshold: input["p_value_threshold"].as_f64().unwrap(),
        });
        assert_eq!(resolve(&profile).unwrap(), expected.scheme, "{case}");

        let d = WatermarkDetector::from_profile(&profile).unwrap();
        let token_ids = input["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect::<Vec<u32>>();
        let res = d.detect(&token_ids);
        // All vLLM schemes use their own padding regardless of the prompt.
        let prompted = d.detect_with_prompt(&token_ids, &[17, 23, 42]);
        assert_eq!(prompted.num_scored_tokens, res.num_scored_tokens, "{case}");
        assert_eq!(prompted.score, res.score, "{case}");
        assert_eq!(prompted.p_value, res.p_value, "{case}");
        assert_eq!(prompted.is_watermarked, res.is_watermarked, "{case}");

        let output = r["out"].as_object().unwrap();
        assert_eq!(
            res.num_scored_tokens,
            usize::try_from(output["num_scored_tokens"].as_u64().unwrap()).unwrap(),
            "{case}"
        );
        let score = output["score"].as_f64().unwrap();
        if matches!(
            expected.scheme,
            SchemeId::Vllm(VllmSchemeId::SynthIdTextPhiloxV1)
        ) {
            assert_eq!(res.score, score, "{case}");
        } else {
            assert_eq_rel(&case, "score", res.score, score, REL_TOL);
        }
        assert_eq_rel(
            &case,
            "p_value",
            res.p_value,
            output["p_value"].as_f64().unwrap(),
            p_value_tol,
        );
        assert_eq!(
            res.is_watermarked,
            output["is_watermarked"].as_bool().unwrap(),
            "{case}"
        );
    }
}

#[test]
fn test_all_fixtures() {
    for expected in VLLM_FIXTURES {
        test_single_fixture(expected);
    }
}

#[test]
fn test_vllm_fixture_inventory() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokens/vllm");
    let mut expected: Vec<_> = VLLM_FIXTURES.iter().map(ExpectedFixture::path).collect();
    expected.sort();
    assert_eq!(json_paths(&root).unwrap(), expected);
}
