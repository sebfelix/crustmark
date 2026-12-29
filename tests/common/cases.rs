//! Required controls per suite, independent of fixture order and total case count.
use serde_json::Value;
use std::collections::BTreeMap;

struct Cases<'a> {
    label: &'a str,
    remaining: BTreeMap<&'a str, &'a Value>,
}

impl<'a> Cases<'a> {
    fn new(data: &'a Value, label: &'a str) -> Self {
        let cases = data["references"]
            .as_array()
            .unwrap_or_else(|| panic!("missing references in {label}"));
        let mut remaining = BTreeMap::new();
        for case in cases {
            let name = case["name"]
                .as_str()
                .filter(|n| !n.trim().is_empty())
                .unwrap_or_else(|| panic!("missing case name in {label}"));
            assert!(
                remaining.insert(name, case).is_none(),
                "{label}: duplicate case {name}"
            );
            assert!(
                case["in"].is_object() && case["out"].is_object(),
                "{label}: {name}"
            );
        }
        Self { label, remaining }
    }

    fn take(&mut self, name: &str) -> &'a Value {
        self.remaining
            .remove(name)
            .unwrap_or_else(|| panic!("{}: missing {name}", self.label))
    }

    fn require(&mut self, names: &[&str]) {
        for name in names {
            self.take(name);
        }
    }

    fn alphas(&mut self, names: &[&str], alphas: &[f64]) {
        for name in names {
            for alpha in alphas {
                let name = format!("{name}_alpha_{alpha:.1}");
                let case = self.take(&name);
                assert_eq!(case["in"]["alpha"], *alpha, "{}: {name}", self.label);
            }
        }
    }

    fn vllm(&mut self, dual: bool) {
        let names = [
            "basic",
            "empty",
            "single_high_token",
            "long_repeated_deduplicated",
            "long_repeated_all_scored",
            "long_varied_high_key",
            "gumbel_like_positive",
            "width_one_zero_key",
            "max_key_width_five",
            "wrong_key",
            "relaxed_threshold",
            "max_context_width",
            "sequence_1024",
            "sequence_4096",
        ];
        if dual {
            let alphas = [0.0, 0.1, 0.2, 0.5, 0.8, 1.0];
            self.alphas(&names, &alphas);
            self.alphas(&["alternating_keys_positive"], &alphas);
        } else {
            self.require(&names);
        }
    }

    fn sglang(&mut self, dual: bool) {
        self.require(&[
            "basic",
            "empty",
            "shorter_than_window",
            "exact_window",
            "short_prompt",
            "full_prompt",
            "long_prompt",
            "repeated",
            "limit_after_repeat",
            "exact_limit",
            "zero_key",
            "max_key_token",
            "max_window",
            "default_limit",
        ]);
        for name in ["synthetic_positive", "wrong_key"] {
            if dual {
                for mix in [0.1, 0.5, 0.9] {
                    let name = format!("{name}_mix_{mix:.1}");
                    let case = self.take(&name);
                    assert_eq!(
                        case["in"]["mixing_probability"], mix,
                        "{}: {name}",
                        self.label
                    );
                }
            } else {
                self.take(name);
            }
        }
    }

    fn synthid(&mut self) {
        for name in [
            "basic",
            "empty",
            "reversed_keys",
            "signed_keys",
            "zero_padding",
            "skip_first",
            "short",
            "repeat_refresh",
            "eviction",
            "minimum",
            "maximum",
        ] {
            let case = self.take(name);
            let len = case["in"]["token_ids"].as_array().unwrap().len();
            for field in ["apply_mask", "g_values"] {
                assert_eq!(
                    case["out"][field].as_array().map(Vec::len),
                    Some(len),
                    "{}: {name} {field}",
                    self.label
                );
            }
        }
    }

    fn tensorrt(&mut self, dual: bool) {
        self.require(&[
            "basic",
            "empty",
            "shorter_than_window",
            "exact_window",
            "relaxed_threshold",
            "sequence_1024",
            "sequence_4096",
            "empty_prompt",
            "short_prompt",
            "full_prompt",
            "long_prompt",
            "no_deduplication",
            "unbounded_history",
            "history_boundary",
            "history_eviction",
            "all_without_prompt",
            "all_short_completion",
            "all_prompt_repeat",
            "all_prompt_evicted",
            "single_turn_prompt_repeat",
            "zero_key",
            "max_key_token",
            "max_width",
        ]);
        let controls = ["synthetic_positive", "wrong_key"];
        if dual {
            self.alphas(&["basic"], &[0.0, 1.0]);
            self.alphas(&controls, &[0.0, 0.1, 0.5, 0.9, 1.0]);
        } else {
            self.require(&controls);
        }
    }

    fn red_green(&mut self, controls: &[&str]) {
        for scheme in ["lefthash", "selfhash"] {
            for control in controls {
                let name = format!("{scheme}_{control}");
                let case = self.take(&name);
                assert_eq!(
                    case["in"]["seeding_scheme"], scheme,
                    "{}: {name}",
                    self.label
                );
            }
        }
    }

    fn generated_text(&mut self, wrong_key: &str) {
        let marked = self.take("generated_watermarked_essay");
        let unmarked = self.take("generated_unmarked_essay");
        assert_eq!(marked["generation"]["watermarking"], true, "{}", self.label);
        assert_eq!(
            unmarked["generation"]["watermarking"], false,
            "{}",
            self.label
        );
        let alternate = &marked["alternate_detections"];
        assert_eq!(
            alternate.as_array().map(Vec::len),
            Some(1),
            "{}",
            self.label
        );
        assert_eq!(alternate[0]["name"], wrong_key, "{}", self.label);
        assert!(
            unmarked.get("alternate_detections").is_none(),
            "{}",
            self.label
        );
    }
}

pub fn check(data: &Value, label: &str, kind: &str, engine: &str, stem: &str) {
    let mut cases = Cases::new(data, label);
    match (kind, engine, stem) {
        ("text", "transformers", _) => cases.red_green(&["marked", "wrong_key", "unmarked"]),
        ("text", "vllm", "gumbel_qwen3_0_6b") => cases.require(&[
            "first_text",
            "second_text",
            "leading_whitespace_and_newlines",
            "unicode_and_emoji",
            "longer_mixed_text",
        ]),
        (
            "text",
            "sglang",
            "dual_key_gumbel_qwen3_0_6b_generated" | "synthid_qwen3_0_6b_generated",
        ) => cases.generated_text("wrong_keys"),
        ("text", _, _) => cases.generated_text("wrong_key_43"),
        ("tokens", "vllm", _) => cases.vllm(stem == "dual_key_gumbel"),
        ("tokens", "sglang", "synthid") => cases.synthid(),
        ("tokens", "sglang", _) => cases.sglang(stem == "dual_key_gumbel"),
        ("tokens", "tensorrt_llm", "philox") => cases.require(&[
            "basic",
            "zero",
            "short_prompt",
            "empty_prompt",
            "high_key_bit",
            "max_key_token",
            "max_width",
        ]),
        ("tokens", "tensorrt_llm", _) => cases.tensorrt(stem == "gumbel_dual_key"),
        ("tokens", "transformers", "red_green_cuda") => cases.red_green(&[
            "leading_bos",
            "unique",
            "wide_key",
            "large_vocab",
            "positive",
        ]),
        ("tokens", "transformers", "red_green") => cases.red_green(&[
            "basic",
            "leading_bos",
            "interior_bos",
            "minimum_width_four",
            "repeated",
            "unique",
            "long_repeated",
            "long_unique",
            "zero_key",
            "wide_key",
            "fractional_size",
            "empty_greenlist",
            "large_vocab",
            "at_threshold",
            "above_threshold",
        ]),
        _ => panic!("missing case inventory for {label}"),
    }
    assert!(
        cases.remaining.is_empty(),
        "{label}: unexpected cases {:?}",
        cases.remaining.keys()
    );
}
