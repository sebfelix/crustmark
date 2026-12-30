#[path = "common/profiles.rs"]
mod profiles;

use crustmark::{
    BuildError, Engine, Profile, ResolveError, SchemeId, SglangRelease, SglangSchemeId,
    TensorRtLlmRelease, TensorRtLlmSchemeId, TransformersRelease, Version, VllmAlgorithm, VllmPrf,
    VllmProfile, VllmRelease, VllmSchemeId, resolve,
};
use std::collections::{HashMap, HashSet};

#[test]
fn engines_display_their_upstream_names() {
    for (engine, name) in [
        (Engine::Vllm, "vLLM"),
        (Engine::Sglang, "SGLang"),
        (Engine::TensorRtLlm, "TensorRT-LLM"),
        (Engine::Transformers, "Transformers"),
    ] {
        assert_eq!(engine.to_string(), name);
    }
}

#[test]
fn build_errors_preserve_resolution_messages() {
    for (error, message) in [
        (
            ResolveError::UnsupportedRelease {
                engine: Engine::Vllm,
                version: Version::rc(0, 37, 0, 1),
            },
            "Unsupported vLLM release 0.37.0rc1.",
        ),
        (
            ResolveError::UnsupportedAlgorithm {
                engine: Engine::Sglang,
                version: Version::new(1, 0, 0),
                algorithm: "synthid".into(),
            },
            "Algorithm 'synthid' is not supported by SGLang 1.0.0.",
        ),
    ] {
        assert_eq!(error.to_string(), message);
        assert_eq!(BuildError::from(error).to_string(), message);
    }
}

#[test]
fn parsed_releases_find_their_constants_in_hash_sets() {
    assert!(HashSet::from([VllmRelease::V0_36_0]).contains(&VllmRelease::parse("0.36.0").unwrap()));
    assert!(
        HashSet::from([SglangRelease::V1_0_1]).contains(&SglangRelease::parse("1.0.1").unwrap())
    );
    assert!(
        HashSet::from([TensorRtLlmRelease::V1_4_0_RC7])
            .contains(&TensorRtLlmRelease::parse("1.4.0rc7").unwrap())
    );
    assert!(
        HashSet::from([TransformersRelease::V5_27_1])
            .contains(&TransformersRelease::parse("5.27.1").unwrap())
    );
}

#[test]
fn version_keys_distinguish_candidates_stable_releases_and_patches() {
    let mut versions = HashSet::from([
        Version::rc(1, 4, 0, 0),
        Version::rc(1, 4, 0, 1),
        Version::new(1, 4, 0),
        Version::new(1, 4, 1),
    ]);
    assert_eq!(versions.len(), 4);
    assert!(!versions.insert("1.4.0rc0".parse().unwrap()));
    assert!(!versions.insert("1.4.0".parse().unwrap()));
}

#[test]
fn scheme_keys_group_compatible_patches_and_distinguish_engines() {
    let mut counts = HashMap::new();
    for version in ["0.36.0", "0.36.42"] {
        let profile = Profile::Vllm(VllmProfile {
            release: VllmRelease::parse(version).unwrap(),
            algorithm: VllmAlgorithm::Gumbel {
                prf: VllmPrf::Philox,
                key: 42,
                context_width: 2,
                deduplicate_contexts: true,
            },
            threshold: 0.01,
        });
        *counts.entry(resolve(&profile).unwrap()).or_insert(0) += 1;
    }
    let vllm = SchemeId::Vllm(VllmSchemeId::GumbelPhiloxV1);
    let tensorrt = SchemeId::TensorRtLlm(TensorRtLlmSchemeId::GumbelPhiloxV1);
    assert_eq!(counts.get(&vllm), Some(&2));
    assert!(!counts.contains_key(&tensorrt));
}

fn check_key(profile: &Profile, other: &Profile) {
    assert_eq!(profile, &profile.clone());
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
fn profiles_compare_and_redact_each_key() {
    // Change one key at a time, including the second SGLang key or SynthID layer.
    let originals = profiles::profiles(123_456_789, 987_654_321);
    let primary = profiles::profiles(222_222_222, 987_654_321);
    let secondary = profiles::profiles(123_456_789, 333_333_333);
    for (i, profile) in originals.iter().enumerate() {
        check_key(profile, &primary[i]);
        if matches!(
            resolve(profile).unwrap(),
            SchemeId::Sglang(
                SglangSchemeId::DualKeyGumbelMurmurHash3V1 | SglangSchemeId::SynthIdV1
            )
        ) {
            check_key(profile, &secondary[i]);
        }
    }
}
