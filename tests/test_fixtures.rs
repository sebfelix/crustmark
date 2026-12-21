use crustmark::{
    Prf, Profile, ProviderRelease, SchemeId, VllmAlgorithm, VllmPrf, VllmRelease,
    WatermarkDetector, WatermarkingAlgorithm, resolve,
};
use std::io;
use std::path::{Path, PathBuf};

const REL_TOL: f64 = 1e-12;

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
            scheme: SchemeId::VllmGumbelPhiloxV1,
        }
    }

    fn path(&self) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/vllm")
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
];

fn assert_eq_rel(left: f64, right: f64, rel_tolerance: f64) {
    let difference = (left - right).abs();
    let tolerance = rel_tolerance * left.abs().max(right.abs());
    assert!(
        difference <= tolerance,
        "left={left}, right={right}, difference={difference}, tolerance={tolerance}"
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
    let algorithm = json["algorithm"].as_str().unwrap();
    assert_eq!(algorithm, expected.algorithm, "{}", path.display());

    let references = json["references"].as_array().unwrap();
    assert!(
        !references.is_empty(),
        "No references in {}",
        path.display()
    );

    for r in references {
        let input = r["in"].as_object().unwrap();
        let prf = input["prf"].as_str().unwrap().parse::<VllmPrf>().unwrap();
        assert_eq!(prf, expected.prf, "{}", path.display());

        let profile = Profile {
            release: ProviderRelease::Vllm(release),
            algorithm: WatermarkingAlgorithm::Vllm(algorithm.parse::<VllmAlgorithm>().unwrap()),
            prf: Prf::Vllm(prf),
            key: input["key"].as_u64().unwrap(),
            context_width: usize::try_from(input["context_width"].as_u64().unwrap()).unwrap(),
            deduplicate_contexts: input["deduplicate_contexts"].as_bool().unwrap(),
            threshold: input["p_value_threshold"].as_f64().unwrap(),
        };
        assert_eq!(
            resolve(&profile).unwrap(),
            expected.scheme,
            "{}",
            path.display()
        );

        let d = WatermarkDetector::from_profile(&profile).unwrap();
        let token_ids = input["token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
            .collect::<Vec<u32>>();
        let res = d.detect(&token_ids);

        let output = r["out"].as_object().unwrap();
        assert_eq!(
            res.num_scored_tokens,
            usize::try_from(output["num_scored_tokens"].as_u64().unwrap()).unwrap()
        );
        assert_eq_rel(res.score, output["score"].as_f64().unwrap(), REL_TOL);
        assert_eq_rel(res.p_value, output["p_value"].as_f64().unwrap(), REL_TOL);
        assert_eq!(
            res.is_watermarked,
            output["is_watermarked"].as_bool().unwrap()
        );
    }
}

#[test]
fn test_all_fixtures() {
    for expected in VLLM_FIXTURES {
        test_single_fixture(expected);
    }
}

// Reference data only. Move these releases into VLLM_FIXTURES once the
// Rust detector can be checked against their recorded outputs.
const DUAL_KEY_RELEASES: &[VllmRelease] = &[
    VllmRelease::V0_30_0,
    VllmRelease::V0_31_0,
    VllmRelease::V0_32_0,
    VllmRelease::V0_33_0,
    VllmRelease::V0_34_0,
    VllmRelease::V0_35_0,
];

#[test]
fn test_vllm_fixture_inventory() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vllm");
    let mut expected: Vec<_> = VLLM_FIXTURES.iter().map(ExpectedFixture::path).collect();
    for release in DUAL_KEY_RELEASES {
        let path = root.join(release.to_string()).join("dual_key_gumbel.json");
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(fixture["engine"], "vllm");
        assert_eq!(fixture["version"], release.to_string());
        assert_eq!(fixture["algorithm"], "dual_key_gumbel");
        let cases = fixture["references"].as_array().unwrap();
        for alpha in [0.0, 0.1, 0.2, 0.5, 0.8, 1.0] {
            assert!(
                cases.iter().any(|case| case["in"]["alpha"] == alpha),
                "Missing alpha={alpha} in {}",
                path.display()
            );
        }
        expected.push(path);
    }
    expected.sort();
    assert_eq!(json_paths(&root).unwrap(), expected);
}
