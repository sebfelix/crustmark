//! Detect text watermarks from token IDs or text.
//!
//! Use [`WatermarkDetector`] when you already have token IDs. Use
//! [`TextDetector`] with a matching tokenizer when you have text.
//!
//! # Dual-key Gumbel-max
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
//!     algorithm: VllmAlgorithm::DualKeyGumbel { alpha: 0.1 },
//!     prf: VllmPrf::Philox,
//!     key: 42,
//!     context_width: 2,
//!     deduplicate_contexts: true,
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

#![warn(missing_docs)]

mod context;
mod detector;
mod key_derivation;
mod murmur3;
mod philox;
mod profiles;
mod statistics;
mod text;

pub use profiles::{
    Profile, ResolveError, SchemeId, SglangAlgorithm, SglangPrf, SglangProfile, SglangRelease,
    SglangSchemeId, VllmAlgorithm, VllmPrf, VllmProfile, VllmRelease, VllmSchemeId, resolve,
};

pub use text::{TextBuildError, TextDetector, TokenizerSpec};

pub use detector::{BuildError, ConfigError, Detection, WatermarkDetector};
