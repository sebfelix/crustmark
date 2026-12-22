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
//!     Prf, Profile, ProviderRelease, VllmAlgorithm, VllmPrf, VllmRelease,
//!     WatermarkDetector, WatermarkingAlgorithm,
//! };
//!
//! let profile = Profile {
//!     release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
//!     algorithm: WatermarkingAlgorithm::Vllm(VllmAlgorithm::DualKeyGumbel { alpha: 0.1 }),
//!     prf: Prf::Vllm(VllmPrf::Philox),
//!     key: 42,
//!     context_width: 2,
//!     deduplicate_contexts: true,
//!     threshold: 0.01,
//! };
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

mod detector;
mod key_derivation;
mod philox;
mod profiles;
mod statistics;
mod text;

pub use profiles::{
    Prf, Profile, ProviderRelease, ResolveError, SchemeId, VllmAlgorithm, VllmPrf, VllmRelease,
    WatermarkingAlgorithm, resolve,
};

pub use text::{TextBuildError, TextDetector, TokenizerSpec};

pub use detector::{BuildError, ConfigError, Detection, WatermarkDetector};
