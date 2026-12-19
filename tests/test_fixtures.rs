use crustmark::{
    Prf, Profile, ProviderRelease, SchemeId, VllmAlgorithm, VllmPrf, VllmRelease,
    WatermarkDetector, WatermarkingAlgorithm, resolve,
};
use std::io;
use std::path::{Path, PathBuf};

const REL_TOL: f64 = 1e-12;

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

fn collect_fixtures() -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    json_paths(&root).unwrap()
}

fn test_single_fixture(path: &Path) {
    let fixture = std::fs::read_to_string(path).unwrap();
    let json: serde_json::Value = serde_json::from_str(&fixture).unwrap();

    let version_dir = path.parent().unwrap();
    let provider_dir = version_dir.parent().unwrap();

    assert_eq!(
        json["engine"].as_str().unwrap(),
        provider_dir.file_name().unwrap()
    );
    assert_eq!(
        json["version"].as_str().unwrap(),
        version_dir.file_name().unwrap()
    );
    assert_eq!(
        json["algorithm"].as_str().unwrap(),
        path.file_stem().unwrap()
    );

    let references = json["references"].as_array().unwrap();

    let version = json["version"].as_str().unwrap().to_string();
    let alg = json["algorithm"].as_str().unwrap().to_string();

    for r in references {
        let input = r["in"].as_object().unwrap();
        assert_eq!(input["prf"].as_str().unwrap(), "philox");
        let prf = input["prf"].as_str().unwrap().to_string();

        let profile = Profile {
            release: ProviderRelease::Vllm(version.parse::<VllmRelease>().unwrap()),
            algorithm: WatermarkingAlgorithm::Vllm(alg.parse::<VllmAlgorithm>().unwrap()),
            prf: Prf::Vllm(prf.parse::<VllmPrf>().unwrap()),
            key: input["key"].as_u64().unwrap(),
            context_width: usize::try_from(input["context_width"].as_u64().unwrap()).unwrap(),
            deduplicate_contexts: input["deduplicate_contexts"].as_bool().unwrap(),
            threshold: input["p_value_threshold"].as_f64().unwrap(),
        };
        assert_eq!(resolve(&profile).unwrap(), SchemeId::VllmGumbelPhiloxV1);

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
    for fixture_path in collect_fixtures() {
        test_single_fixture(&fixture_path);
    }
}

#[test]
fn test_vllm_fixture_existence() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/vllm");
    let versions = ["0.30.0", "0.31.0", "0.32.0", "0.33.0", "0.34.0", "0.35.0"];
    let algorithms = ["gumbel"];

    for version in versions.iter() {
        for alg in algorithms.iter() {
            let file_name = format!("{}.json", alg);
            let path = root.join(version).join(file_name);
            assert!(path.is_file(), "fehlende Fixture: {}", path.display());
        }
    }
}
