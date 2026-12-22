use tokenizers::Tokenizer;

use crate::{
    Profile,
    detector::{BuildError, Detection, WatermarkDetector},
};

/// Hugging Face tokenizer repository and pinned commit.
///
/// Use the tokenizer from the model that produced the text.
pub struct TokenizerSpec {
    /// Hugging Face model or tokenizer repository ID.
    pub repo_id: String,
    /// Revision identifying the tokenizer used during generation.
    pub commit: String,
}

impl TokenizerSpec {
    /// Load the tokenizer at this revision from the Hugging Face Hub or cache.
    ///
    /// Returns an error if the tokenizer cannot be downloaded or parsed.
    pub fn load(&self) -> tokenizers::Result<Tokenizer> {
        let params =
            tokenizers::FromPretrainedParameters::default().with_revision(self.commit.as_str());
        tokenizers::from_pretrained(&self.repo_id, Some(params))
    }
}

/// Failure to build a text detector from a profile and tokenizer spec.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum TextBuildError {
    /// The watermark detector could not be built from the profile.
    #[error(transparent)]
    Detector(#[from] BuildError),
    /// The tokenizer could not be loaded.
    #[error(transparent)]
    Tokenizer(#[from] tokenizers::Error),
}

/// A watermark detector paired with the tokenizer used by the source model.
pub struct TextDetector {
    wm_detector: WatermarkDetector,
    tokenizer: Tokenizer,
}

impl TextDetector {
    /// Pair an existing watermark detector with a loaded tokenizer.
    pub fn new(wm_detector: WatermarkDetector, tokenizer: Tokenizer) -> Self {
        Self {
            wm_detector,
            tokenizer,
        }
    }

    /// Build a text detector from a profile and an already loaded tokenizer.
    ///
    /// Returns an error if the profile cannot build a watermark detector.
    pub fn from_profile(profile: &Profile, tokenizer: Tokenizer) -> Result<Self, BuildError> {
        Ok(Self {
            wm_detector: WatermarkDetector::from_profile(profile)?,
            tokenizer,
        })
    }

    /// Build a detector and load the tokenizer from a pinned Hub revision.
    ///
    /// Returns an error if the profile is invalid or the tokenizer cannot be loaded.
    pub fn from_spec(
        profile: &Profile,
        tokenizer_spec: &TokenizerSpec,
    ) -> Result<Self, TextBuildError> {
        let wm_detector = WatermarkDetector::from_profile(profile)?;
        let tokenizer = tokenizer_spec.load()?;
        Ok(Self::new(wm_detector, tokenizer))
    }

    /// Tokenize text and detect its watermark.
    ///
    /// No special tokens are added. Returns a tokenizer error if encoding fails.
    pub fn detect_text(&self, text: &str) -> tokenizers::Result<Detection> {
        let token_ids = self.token_ids(text)?;
        Ok(self.wm_detector.detect(&token_ids))
    }

    /// Encode text as content token IDs without adding special tokens.
    ///
    /// Returns a tokenizer error if encoding fails.
    pub fn token_ids(&self, text: &str) -> tokenizers::Result<Vec<u32>> {
        let options = tokenizers::EncodeOptions::default().with_add_special_tokens(false);
        let encodings = self.tokenizer.encode(text, &options).wait()?;
        Ok(encodings[0].ids().to_vec())
    }
}
