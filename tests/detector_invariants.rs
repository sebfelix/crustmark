#[path = "common/profiles.rs"]
mod profiles;

use crustmark::{Detection, DetectionDetails, Profile, SchemeId, WatermarkDetector, resolve};
use std::collections::HashSet;

const TOKENS: &[u32] = &[7, 11, 13, 7, 11, 17];
const PROMPT: &[u32] = &[3, 5, 8];

fn check_result(scheme: SchemeId, result: &Detection, len: usize) {
    let n = result.num_scored_tokens;
    assert!(n <= len, "{scheme:?}: {result:?}");
    assert!(result.score.is_finite(), "{scheme:?}: {result:?}");
    assert!(
        (0.0..=1.0).contains(&result.p_value),
        "{scheme:?}: {result:?}"
    );
    if n == 0 {
        assert_eq!(result.score, 0.0, "{scheme:?}");
        assert_eq!(result.p_value, 1.0, "{scheme:?}");
        assert!(!result.is_watermarked, "{scheme:?}");
    }
    if matches!(scheme, SchemeId::Transformers(_)) {
        let Some(DetectionDetails::RedGreen {
            num_green_tokens,
            green_fraction,
            ..
        }) = &result.details
        else {
            panic!("missing Red-Green statistics for {scheme:?}");
        };
        assert!(*num_green_tokens <= n, "{scheme:?}");
        let expected_fraction = if n == 0 {
            None
        } else {
            Some(*num_green_tokens as f64 / n as f64)
        };
        assert_eq!(*green_fraction, expected_fraction, "{scheme:?}");
    } else {
        assert!(result.details.is_none(), "{scheme:?}");
    }
}

#[test]
fn results_are_bounded_and_independent_of_previous_and_concurrent_calls() {
    let mut schemes = HashSet::new();
    for profile in profiles::profiles(42, 43) {
        let scheme = resolve(&profile).unwrap();
        assert!(
            schemes.insert(scheme),
            "duplicate test profile for {scheme:?}"
        );
        let detector = WatermarkDetector::from_profile(&profile).unwrap();
        let baseline = detector.detect(TOKENS);
        let prompted = detector.detect_with_prompt(TOKENS, PROMPT);
        for tokens in [&[][..], &[1], &[7, 7, 7, 7], TOKENS] {
            for result in [
                detector.detect(tokens),
                detector.detect_with_prompt(tokens, &[]),
                detector.detect_with_prompt(tokens, PROMPT),
            ] {
                check_result(scheme, &result, tokens.len());
            }
        }
        std::thread::scope(|scope| {
            let other = scope.spawn(|| detector.detect_with_prompt(TOKENS, PROMPT));
            assert_eq!(detector.detect(TOKENS), baseline, "{scheme:?}");
            assert_eq!(other.join().unwrap(), prompted, "{scheme:?}");
        });
    }
    assert_eq!(schemes.len(), 11);
}

#[test]
fn only_the_decision_changes_at_the_exact_p_value() {
    for mut profile in profiles::profiles(42, 43) {
        let scheme = resolve(&profile).unwrap();
        let inclusive = matches!(scheme, SchemeId::Vllm(_) | SchemeId::Sglang(_));
        let baseline = WatermarkDetector::from_profile(&profile)
            .unwrap()
            .detect(TOKENS);
        let p = baseline.p_value;
        // All three cutoffs must be valid, including for corrected dual-key tests.
        assert!(p.next_down() > 0.0 && p.next_up() < 1.0, "{scheme:?}: {p}");
        for (threshold, decision) in [(p.next_down(), false), (p, inclusive), (p.next_up(), true)] {
            match &mut profile {
                Profile::Vllm(s) => s.threshold = threshold,
                Profile::Sglang(s) => s.threshold = threshold,
                Profile::TensorRtLlm(s) => s.threshold = threshold,
                Profile::Transformers(s) => s.threshold = threshold,
                _ => panic!("missing threshold setup for {scheme:?}"),
            }
            let actual = WatermarkDetector::from_profile(&profile)
                .unwrap()
                .detect(TOKENS);
            let mut expected = baseline.clone();
            expected.is_watermarked = decision;
            assert_eq!(actual, expected, "{scheme:?}, threshold={threshold}");
        }
    }
}
