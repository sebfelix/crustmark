use tokenizers::Tokenizer;

use crate::{
    Profile,
    detector::{BuildError, Detection, WatermarkDetector},
};

pub struct TokenizerSpec {
    pub repo_id: String,
    pub commit: String,
}

impl TokenizerSpec {
    pub fn load(&self) -> tokenizers::Result<Tokenizer> {
        let params =
            tokenizers::FromPretrainedParameters::default().with_revision(self.commit.as_str());
        tokenizers::from_pretrained(&self.repo_id, Some(params))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TextBuildError {
    #[error(transparent)]
    Detector(#[from] BuildError),
    #[error(transparent)]
    Tokenizer(#[from] tokenizers::Error),
}

pub struct TextDetector {
    wm_detector: WatermarkDetector,
    tokenizer: Tokenizer,
}

impl TextDetector {
    pub fn new(wm_detector: WatermarkDetector, tokenizer: Tokenizer) -> Self {
        Self {
            wm_detector,
            tokenizer,
        }
    }

    pub fn from_profile(profile: &Profile, tokenizer: Tokenizer) -> Result<Self, BuildError> {
        Ok(Self {
            wm_detector: WatermarkDetector::from_profile(profile)?,
            tokenizer,
        })
    }

    pub fn from_spec(
        profile: &Profile,
        tokenizer_spec: &TokenizerSpec,
    ) -> Result<Self, TextBuildError> {
        let wm_detector = WatermarkDetector::from_profile(profile)?;
        let tokenizer = tokenizer_spec.load()?;
        Ok(Self::new(wm_detector, tokenizer))
    }

    pub fn detect_text(&self, text: &str) -> tokenizers::Result<Detection> {
        let token_ids = self.token_ids(text)?;
        Ok(self.wm_detector.detect(&token_ids))
    }

    pub fn token_ids(&self, text: &str) -> tokenizers::Result<Vec<u32>> {
        let options = tokenizers::EncodeOptions::default().with_add_special_tokens(false);
        let encodings = self.tokenizer.encode(text, &options).wait()?;
        Ok(encodings[0].ids().to_vec())
    }
}
