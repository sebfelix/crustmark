//! Detect text watermarks from token IDs or text.
//!
//! Use [`WatermarkDetector`] when you already have token IDs.
#![cfg_attr(
    feature = "text",
    doc = "Use [`TextDetector`] with a matching tokenizer when you have text."
)]
//!
//! # Cargo features
//!
//! [`WatermarkDetector`] accepts token IDs with no optional features enabled.
//! Set `default-features = false` to omit the `tokenizers` dependency.
//!
//! - `text` enables `TextDetector` with a tokenizer supplied by the caller.
//!   For local tokenization only, set `default-features = false` and `features = ["text"]`.
//! - `hub` (enabled by default) includes `text` and adds `TokenizerSpec`,
//!   `TextBuildError` and `TextDetector::from_spec` for loading a pinned
//!   tokenizer from the Hugging Face Hub or its local cache.
//!
//! # Release compatibility
//!
//! Parse the exact upstream version, including its patch number. Parsing checks
//! syntax. [`resolve`] checks the release, algorithm and PRF together. Stable
//! patches in a supported range can resolve without a recorded [`Profile::commit`].
//! Release candidates require explicit support.
//!
//! ```
//! use crustmark::{Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, resolve};
//!
//! // A hypothetical patch in a supported minor series.
//! let release = VllmRelease::parse("0.36.42")?;
//! let profile = Profile::Vllm(VllmProfile {
//!     release,
//!     algorithm: VllmAlgorithm::Gumbel {
//!         prf: VllmPrf::Philox,
//!         key: 42,
//!         context_width: 2,
//!         deduplicate_contexts: true,
//!     },
//!     threshold: 0.01,
//! });
//! assert!(resolve(&profile).is_ok());
//! assert_eq!(profile.commit(), None);
//! # Ok::<(), crustmark::VersionParseError>(())
//! ```
//!
//! # vLLM dual-key Gumbel-max
//!
//! Supply the configured master key and the weight of key B. Crustmark
//! derives both Philox keys when building the detector.
//!
//! ```
//! use crustmark::{
//!     Profile, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, WatermarkDetector,
//! };
//!
//! let profile = Profile::Vllm(VllmProfile {
//!     release: VllmRelease::V0_35_0,
//!     algorithm: VllmAlgorithm::DualKeyGumbel {
//!         prf: VllmPrf::Philox,
//!         key: 42,
//!         alpha: 0.1,
//!         context_width: 2,
//!         deduplicate_contexts: true,
//!     },
//!     threshold: 0.01,
//! });
//! let detector = WatermarkDetector::from_profile(&profile)?;
//! let result = detector.detect(&[7, 11, 13, 7, 11, 17]);
//! assert_eq!(result.num_scored_tokens, 5);
//! assert!((result.p_value - 0.5110813219010863).abs() < 1e-12);
//! assert!(!result.is_watermarked);
//! # Ok::<(), crustmark::BuildError>(())
//! ```
//!
//! For single-key Gumbel-max, select [`VllmAlgorithm::Gumbel`].
//!
//! # SGLang single-key Aaronson-Gumbel
//!
//! Pass completion IDs first and prompt IDs second. With a nonempty prompt,
//! scoring starts at the first completion token.
#![cfg_attr(
    feature = "text",
    doc = "For text, use [`TextDetector::detect_text_with_prompt`] with the same argument order."
)]
//!
//! ```
//! use crustmark::{
//!     Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
//! };
//!
//! let profile = Profile::Sglang(SglangProfile {
//!     release: SglangRelease::V1_0_1,
//!     algorithm: SglangAlgorithm::Gumbel {
//!         prf: SglangPrf::MurmurHash3,
//!         key: 42,
//!         context_window: 2,
//!         max_contexts: 4096,
//!     },
//!     threshold: 0.01,
//! });
//!
//! let detector = WatermarkDetector::from_profile(&profile).unwrap();
//! let completion = [7, 11, 13, 7, 11, 17];
//! let result = detector.detect_with_prompt(&completion, &[8]);
//! assert_eq!(result.num_scored_tokens, 5);
//! assert!((result.p_value - 0.08710516218965689).abs() < 1e-12);
//! assert_eq!(detector.detect(&completion).num_scored_tokens, 3);
//! ```
//!
//! # SGLang dual-key Aaronson-Gumbel
//!
//! Supply both keys and the probability of
//! selecting key A in [`SglangAlgorithm::DualKeyGumbel`]. The detector returns
//! the combined result across both keys.
//!
//! ```
//! use crustmark::{
//!     Profile, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease, WatermarkDetector,
//! };
//!
//! let profile = Profile::Sglang(SglangProfile {
//!     release: SglangRelease::V1_0_1,
//!     algorithm: SglangAlgorithm::DualKeyGumbel {
//!         prf: SglangPrf::MurmurHash3,
//!         key_a: 42,
//!         key_b: 0x8000_0000_0000_002B,
//!         mixing_probability: 0.5,
//!         context_window: 2,
//!         max_contexts: 4096,
//!     },
//!     threshold: 0.01,
//! });
//!
//! let detector = WatermarkDetector::from_profile(&profile).unwrap();
//! let completion = [7, 11, 13, 7, 11, 17];
//! let result = detector.detect_with_prompt(&completion, &[8]);
//! assert_eq!(result.num_scored_tokens, 5);
//! assert!((result.p_value - 0.012278659659362416).abs() < 1e-12);
//! ```
//!
//! # SGLang SynthID
//!
//! Supply the layer keys in generation order. SynthID ignores the prompt.
//! In this example the final token repeats a recent context. The remaining
//! six positions yield six ones across twelve bits.
//!
//! ```rust
//! use crustmark::{Profile, SglangAlgorithm, SglangProfile, SglangRelease, WatermarkDetector};
//!
//! let profile = Profile::Sglang(SglangProfile {
//!     release: SglangRelease::V1_0_1,
//!     algorithm: SglangAlgorithm::SynthId {
//!         keys: vec![1, 2],
//!         ngram_len: 3,
//!         context_history_size: 4,
//!         skip_first_ngram_calls: false,
//!     },
//!     threshold: 0.01,
//! });
//! let detector = WatermarkDetector::from_profile(&profile).unwrap();
//! let result = detector.detect(&[2, 1, 7, 8, 7, 8, 9]);
//! assert_eq!(result.num_scored_tokens, 6);
//! assert_eq!(result.score, 6.0);
//! assert!((result.p_value - 2510.0 / 4096.0).abs() < 1e-12);
//! assert!(!result.is_watermarked);
//! ```
//!
//! # TensorRT-LLM dual-key Gumbel (WIP)
//!
//! Only the exact release candidate `1.4.0rc7` is enabled.
//!
//! The detector derives the secondary key. Use [`TensorRtLlmAlgorithm::Gumbel`]
//! with the same fields for single-key detection.
//!
//! ```rust
//! use crustmark::{
//!     Profile, TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf,
//!     TensorRtLlmProfile, TensorRtLlmRelease, WatermarkDetector,
//! };
//!
//! let profile = Profile::TensorRtLlm(TensorRtLlmProfile {
//!     release: TensorRtLlmRelease::V1_4_0_RC7,
//!     algorithm: TensorRtLlmAlgorithm::GumbelDualKey {
//!         prf: TensorRtLlmPrf::Philox,
//!         key: 42,
//!         context_width: 2,
//!         deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
//!         deduplicate_contexts_max_history: Some(8192),
//!     },
//!     threshold: 0.01,
//! });
//! let detector = WatermarkDetector::from_profile(&profile).unwrap();
//! let ids = [7, 11, 13, 7, 11, 17];
//! let result = detector.detect(&ids);
//! assert_eq!(result.num_scored_tokens, 3);
//! assert!((result.p_value - 0.5738796435271054).abs() < 1e-12);
//! assert_eq!(detector.detect_with_prompt(&ids, &[]).num_scored_tokens, 5);
//! ```

//! # Transformers Red-Green
//!
//! See [`TransformersProfile`] for a working example. Select [`TransformersPrf`]
//! to match PyTorch CPU or CUDA generation. Both run locally on the CPU.
//! LeftHash and SelfHash report the z-score in
//! [`Detection::score`] and green token statistics in [`Detection::details`].
//! Use [`p_value_from_z_score`] to convert the upstream threshold.

#![warn(missing_docs)]

mod config;
mod context;
mod detector;
mod key_derivation;
mod prf;
mod profiles;
mod statistics;
mod synthid;

#[cfg(feature = "text")]
mod text;

#[cfg(feature = "text")]
pub use text::TextDetector;

#[cfg(feature = "hub")]
pub use text::{TextBuildError, TokenizerSpec};

pub use profiles::{
    Engine, Profile, ResolveError, SchemeId, SglangAlgorithm, SglangPrf, SglangProfile,
    SglangRelease, SglangSchemeId, TensorRtLlmAlgorithm, TensorRtLlmDeduplication, TensorRtLlmPrf,
    TensorRtLlmProfile, TensorRtLlmRelease, TensorRtLlmSchemeId, TransformersAlgorithm,
    TransformersPrf, TransformersProfile, TransformersRelease, TransformersSchemeId,
    TransformersSeedingScheme, Version, VersionParseError, VllmAlgorithm, VllmPrf, VllmProfile,
    VllmRelease, VllmSchemeId, resolve,
};

pub use config::{ConfigError, ConfigParameter};
pub use detector::{BuildError, Detection, DetectionDetails, WatermarkDetector};
pub use statistics::p_value_from_z_score;
