#[path = "common/assertions.rs"]
mod assertions;
#[path = "common/fixtures.rs"]
pub mod fixtures;
use assertions::assert_relative;

use crustmark::{
    Profile, SchemeId, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, VllmSchemeId,
    WatermarkDetector, resolve,
};
use std::path::PathBuf;

const REL_TOL: f64 = 1e-12;
// vLLM sums log terms for integer shapes. At 4096 tokens the largest
// relative difference from its recorded p-value is about 3.26e-11.
const LONG_INTEGER_GAMMA_REL_TOL: f64 = 5e-11;
// PyTorch gammaincc and spec_math igamc differ by up to 1.09e-9 on these inputs.
const GENERAL_GAMMA_REL_TOL: f64 = 2e-9;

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

    fn path(&self) -> PathBuf {
        fixtures::root()
            .join("tokens/vllm")
            .join(self.release.to_string())
            .join(format!("{}.json", self.algorithm))
    }
}

fn test_single_fixture(expected: &ExpectedFixture) {
    let path = expected.path();
    let json = fixtures::read_json(&path);
    assert_eq!(json["engine"], "vllm", "{}", path.display());
    let release = json["version"]
        .as_str()
        .unwrap()
        .parse::<VllmRelease>()
        .unwrap();
    assert_eq!(release, expected.release, "{}", path.display());
    assert_eq!(
        json["commit"],
        release.commit().unwrap(),
        "{}",
        path.display()
    );
    let algorithm = json["algorithm"].as_str().unwrap();
    assert_eq!(algorithm, expected.algorithm, "{}", path.display());

    let references = json["references"].as_array().unwrap();
    assert!(
        !references.is_empty(),
        "No references in {}",
        path.display()
    );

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
            name => panic!("Unknown algorithm {name} in {case}"),
        };
        let output = r["out"].as_object().unwrap();
        let count = usize::try_from(output["num_scored_tokens"].as_u64().unwrap()).unwrap();
        let p_value_tol = match algorithm {
            VllmAlgorithm::DualKeyGumbel { alpha, .. } if !matches!(alpha, 0.0 | 0.5 | 1.0) => {
                GENERAL_GAMMA_REL_TOL
            }
            _ if count >= 1024 => LONG_INTEGER_GAMMA_REL_TOL,
            _ => REL_TOL,
        };

        let profile = Profile::Vllm(VllmProfile {
            release,
            algorithm,
            threshold: input["p_value_threshold"].as_f64().unwrap(),
        });
        assert_eq!(resolve(&profile).unwrap(), expected.scheme, "{case}");

        let d = WatermarkDetector::from_profile(&profile).unwrap();
        let token_ids: Vec<u32> = match (input.get("token_ids"), input.get("token_ids_range_end")) {
            (Some(ids), None) => ids
                .as_array()
                .unwrap()
                .iter()
                .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                .collect(),
            (None, Some(end)) => (0..u32::try_from(end.as_u64().unwrap()).unwrap()).collect(),
            _ => panic!("Expected exactly one token sequence in {case}"),
        };
        let res = d.detect(&token_ids);
        // Both vLLM schemes use their own padding regardless of the prompt.
        let prompted = d.detect_with_prompt(&token_ids, &[17, 23, 42]);
        assert_eq!(prompted, res, "{case}");
        assert!(res.details.is_none(), "{case}");

        assert_eq!(res.num_scored_tokens, count, "{case}");
        assert_relative(
            res.score,
            output["score"].as_f64().unwrap(),
            REL_TOL,
            &format!("{case} score"),
        );
        assert_relative(
            res.p_value,
            output["p_value"].as_f64().unwrap(),
            p_value_tol,
            &format!("{case} p_value"),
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
    for &release in fixtures::VLLM_RELEASES {
        test_single_fixture(&ExpectedFixture::gumbel_philox_v1(release));
        test_single_fixture(&ExpectedFixture::dual_key_gumbel_philox_v1(release));
    }
}
