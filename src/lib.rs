//! Detect text watermarks from token IDs or text.
//!
//! Use [`WatermarkDetector`] when you already have token IDs. Use
//! [`TextDetector`] with a matching tokenizer when you have text.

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
