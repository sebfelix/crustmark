# Detecting watermarks

Start with the [quickstart](../README.md#quickstart) or choose a [profile for your engine](engines.md).
Reuse the detector for completions generated with the same settings.

## Cargo features

Choose one command to add Crustmark from crates.io to your project's `Cargo.toml`.

| Input | Command |
| --- | --- |
| Token IDs | `cargo add crustmark --no-default-features` |
| Text with a local tokenizer | `cargo add crustmark --no-default-features --features text` |
| Text with a tokenizer from the Hugging Face Hub | `cargo add crustmark` |

`WatermarkDetector` works in all three configurations.
With all features disabled, Crustmark skips the `tokenizers` dependency entirely.

The `text` feature adds `TextDetector::new` and `TextDetector::from_profile` for use with an existing `tokenizers::Tokenizer`.
The default `hub` feature includes `text` and enables `TextDetector::from_spec` for loading a pinned tokenizer revision.
Disable default features when selecting `text` alone because Cargo features are additive.

## Choose the engine release

Pass the exact version used during generation.
A patch release can be supported without a named constant.
For example, use `VllmRelease::parse("0.36.42")` for a hypothetical vLLM `0.36.42` deployment.
Parsing checks syntax.
`resolve(&profile)` checks that the release, algorithm and PRF work together.
`WatermarkDetector::from_profile` also performs this check and validates the settings.

`profile.commit()` returns the recorded upstream commit for the exact release.
An unverified patch returns `None` even when the profile resolves successfully.

## Pass the completion and prompt

Pass generated tokens to `detect(&completion)`.
Some engines use the prompt to initialize the context.
When you have the prompt, use `detect_with_prompt(&completion, &prompt)`.
Keep the two slices separate.

| Algorithm | How the prompt affects scoring |
| --- | --- |
| vLLM, SGLang SynthID, Transformers | The detector ignores the prompt. |
| SGLang Gumbel | A nonempty prompt can supply context for the first generated token. |
| TensorRT-LLM Gumbel | The [deduplication rules](compatibility.md#tensorrt-llm) distinguish an unknown prompt from an explicitly empty one. |

## Detect a watermark in text

Use `TextDetector::detect_text` with the same tokenizer and revision used for generation.
For SGLang Gumbel and TensorRT-LLM, call `detect_text_with_prompt(completion, prompt)` when the prompt is available.
The [text example](../examples/tokenize.rs) loads a pinned Hugging Face tokenizer with `TextDetector::from_spec`.
It accepts the same `Profile` as the token detector.
When the original token IDs are available, use them directly.
Re-encoding visible text can omit a terminal token or change token boundaries.

Run `cargo run --example tokenize` from the repository root with default features.
The first run may download the tokenizer.
Encoding adds no special tokens.

## Interpret the result

- `num_scored_tokens` counts positions left after context and repetition rules.
  When it is zero, the detector reports `p_value = 1` and `is_watermarked = false`.
  There was no evidence to score.
- `score` depends on the algorithm.
  Gumbel uses accumulated token scores, SGLang SynthID counts set bits and Transformers reports a z-score.
- `p_value` is the upper-tail probability under the unwatermarked model.
  It does not give the probability that a particular text is watermarked.
- `is_watermarked` applies the engine's threshold rule.
  vLLM and SGLang use `p_value <= threshold`.
  TensorRT-LLM and Transformers use `p_value < threshold`.
- `details` contains additional algorithm-specific information.
  For Transformers Red-Green, it includes the green token count and optional green fraction.

Choose a threshold strictly between zero and one.
For Transformers, convert the detector’s z-score cutoff with `p_value_from_z_score`.
Compare unrounded values, since rounding can change a decision near the threshold.

## Diagnose an invalid profile

`BuildError::Resolve` identifies compatibility problems.
Check the [release ranges](compatibility.md) first, then the algorithms available for that release.
For example, SGLang SynthID has a narrower support range than SGLang Gumbel.
`BuildError::Config` identifies invalid settings such as an out-of-range context width or threshold.
