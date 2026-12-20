use tokenizers::Tokenizer;

use crate::{VllmAlgorithm::Gumbel, VllmPrf::Philox};

mod philox;

pub struct Detection {
    pub num_scored_tokens: usize,
    pub score: f64,
    pub p_value: f64,
    pub is_watermarked: bool,
}

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum ConfigError {
    #[error("Context width must not be 0.")]
    InvalidContextWidth,
    #[error("Threshold must be strictly in (0,1).")]
    InvalidThreshold,
}

#[derive(Debug, PartialEq, thiserror::Error)]
pub enum BuildError {
    #[error(transparent)]
    Resolve(#[from] ResolveError),
    #[error(transparent)]
    Config(#[from] ConfigError),
}

pub enum ProviderRelease {
    Vllm(VllmRelease),
}

// all currently supported vLLM releases
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmRelease {
    #[strum(serialize = "0.30.0")]
    V0_30_0,
    #[strum(serialize = "0.31.0")]
    V0_31_0,
    #[strum(serialize = "0.32.0")]
    V0_32_0,
    #[strum(serialize = "0.33.0")]
    V0_33_0,
    #[strum(serialize = "0.34.0")]
    V0_34_0,
    #[strum(serialize = "0.35.0")]
    V0_35_0,
}

pub enum WatermarkingAlgorithm {
    Vllm(VllmAlgorithm),
}

// all algorithms supported in any vLLM release
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmAlgorithm {
    #[strum(serialize = "gumbel")]
    Gumbel,
}

pub enum Prf {
    Vllm(VllmPrf),
}

// all PRF's implemented in any vLLM release
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum VllmPrf {
    #[strum(serialize = "philox")]
    Philox,
}

pub struct WatermarkDetector {
    deduplicate_contexts: bool,
    threshold: f64,
    key: u64,
    context_width: usize,
}

impl WatermarkDetector {
    fn new(
        deduplicate_contexts: bool,
        threshold: f64,
        key: u64,
        context_width: usize,
    ) -> Result<Self, ConfigError> {
        if context_width == 0 {
            return Err(ConfigError::InvalidContextWidth);
        }
        if threshold <= 0.0 || threshold >= 1.0 || threshold.is_nan() {
            return Err(ConfigError::InvalidThreshold);
        }
        Ok(Self {
            deduplicate_contexts,
            threshold,
            key,
            context_width,
        })
    }

    pub fn from_profile(profile: &Profile) -> Result<Self, BuildError> {
        match resolve(profile).map_err(BuildError::Resolve)? {
            SchemeId::VllmGumbelPhiloxV1 => Self::new(
                profile.deduplicate_contexts,
                profile.threshold,
                profile.key,
                profile.context_width,
            )
            .map_err(BuildError::Config),
        }
    }

    fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<(usize, Vec<i64>, u32)> {
        let mut prefix: Vec<i64> = vec![-1_i64; self.context_width];
        let mut seen_contexts: std::collections::HashSet<Vec<i64>> =
            std::collections::HashSet::<Vec<i64>>::new();
        let mut selected = Vec::new();

        for (position, &token_id) in token_ids.iter().enumerate() {
            let context: Vec<i64> = prefix[prefix.len() - self.context_width..].to_vec();

            if !self.deduplicate_contexts || seen_contexts.insert(context.clone()) {
                selected.push((position, context, token_id));
            }

            prefix.push(i64::from(token_id));
        }

        selected
    }

    pub(crate) fn score_token(&self, context: &[i64], token_id: u32) -> f64 {
        let philox_word = philox::philox_word(self.key, context, token_id);
        let mantissa = philox_word >> 8;
        // 2^24 + 1 = 16_777_217
        let philox_uniform: f32 = ((mantissa + 1) as f64 / 16_777_217.0) as f32;
        -f64::from(-philox_uniform).ln_1p()
    }

    fn collect_scores(&self, token_ids: &[u32]) -> (usize, f64) {
        let inputs: Vec<(usize, Vec<i64>, u32)> = self.prepare_inputs(token_ids);
        let mut total_score = 0.0;
        let len = inputs.len();
        for (_, context, token_id) in inputs {
            let score = self.score_token(&context, token_id);
            total_score += score;
        }
        (len, total_score)
    }

    fn gamma_survival_integer_shape(score: f64, shape: usize) -> f64 {
        if shape == 0 || score <= 0.0 {
            return 1.0;
        }
        let log_score = score.ln();
        let mut log_term: f64 = 0.0;
        let mut max_log_term: f64 = 0.0;
        let mut log_terms = Vec::with_capacity(shape);
        log_terms.push(log_term);
        for index in 1..shape {
            log_term += log_score - (index as f64).ln();
            log_terms.push(log_term);
            max_log_term = max_log_term.max(log_term);
        }
        let inner_sum: f64 = log_terms
            .iter()
            .map(|&term| (term - max_log_term).exp())
            .sum();
        let log_sum = max_log_term + inner_sum.ln();
        1_f64.min((0_f64.min(-score + log_sum)).exp())
    }

    pub fn detect(&self, token_ids: &[u32]) -> Detection {
        let (num_scored_tokens, score) = self.collect_scores(token_ids);
        let p_value = Self::gamma_survival_integer_shape(score, num_scored_tokens);
        Detection {
            num_scored_tokens,
            score,
            p_value,
            is_watermarked: p_value <= self.threshold,
        }
    }
}

// captures the watermarking scheme (by semantics, not by vLLM version)
#[derive(Debug, PartialEq, Eq)]
pub enum SchemeId {
    VllmGumbelPhiloxV1,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum ResolveError {
    #[error("Could not resolve a valid profile.")]
    UnsupportedProfile,
}

pub struct Profile {
    pub release: ProviderRelease,
    pub algorithm: WatermarkingAlgorithm,
    pub prf: Prf,
    pub key: u64,
    pub context_width: usize,
    pub deduplicate_contexts: bool,
    pub threshold: f64,
}

pub fn resolve(profile: &Profile) -> Result<SchemeId, ResolveError> {
    match profile.release {
        ProviderRelease::Vllm(
            VllmRelease::V0_30_0
            | VllmRelease::V0_31_0
            | VllmRelease::V0_32_0
            | VllmRelease::V0_33_0
            | VllmRelease::V0_34_0
            | VllmRelease::V0_35_0,
        ) => match (&profile.algorithm, &profile.prf) {
            (WatermarkingAlgorithm::Vllm(Gumbel), Prf::Vllm(Philox)) => {
                Ok(SchemeId::VllmGumbelPhiloxV1)
            }
        },
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    fn create_detector(deduplicate_contexts: bool) -> WatermarkDetector {
        WatermarkDetector::new(deduplicate_contexts, 0.01, 42, 2).unwrap()
    }

    #[test]
    fn repeated_context_is_scored_once() {
        let detector = create_detector(true);
        let selected = detector.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 5);
        assert_eq!(selected[0], (0, vec![-1, -1], 7));
        assert_eq!(selected[1], (1, vec![-1, 7], 11));
        assert_eq!(selected[2], (2, vec![7, 11], 13));
        assert_eq!(selected[3], (3, vec![11, 13], 7));
        assert_eq!(selected[4], (4, vec![13, 7], 11));
    }

    #[test]
    fn repeated_context_is_scored_multiple_times() {
        let detector = create_detector(false);
        let selected = detector.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 6);
    }

    #[test]
    fn test_invalid_context_width() {
        assert!(matches!(
            WatermarkDetector::new(true, 0.01, 42, 0),
            Err(ConfigError::InvalidContextWidth)
        ));
    }

    #[test]
    fn test_invalid_threshold() {
        assert!(matches!(
            WatermarkDetector::new(true, 0.0, 42, 2),
            Err(ConfigError::InvalidThreshold)
        ));
        assert!(matches!(
            WatermarkDetector::new(true, 1.0, 42, 2),
            Err(ConfigError::InvalidThreshold)
        ));
        assert!(matches!(
            WatermarkDetector::new(true, f64::NAN, 42, 2),
            Err(ConfigError::InvalidThreshold)
        ));
    }

    #[test]
    fn test_score_token() {
        let detector = create_detector(true);
        let score = detector.score_token(&[7, 11], 13);
        assert_eq!(score, 2.1376499409991303);
    }

    #[test]
    fn test_collect_scores() {
        let detector = create_detector(true);
        let output = detector.collect_scores(&[7, 11, 13, 7, 11, 17]);
        assert_eq!(output, (5, 3.6035536941461612));

        let empty_output = detector.collect_scores(&[]);
        assert_eq!(empty_output, (0, 0.0));
    }

    #[test]
    fn test_gamma_survival_integer_shape() {
        assert_eq!(
            WatermarkDetector::gamma_survival_integer_shape(3.555, 0),
            1.0
        );
        assert_eq!(
            WatermarkDetector::gamma_survival_integer_shape(-0.1, 5),
            1.0
        );
        let p_value = WatermarkDetector::gamma_survival_integer_shape(3.6035536941461612, 5);
        assert!((p_value - 0.7057587701966649).abs() < 1e-14);
    }

    #[test]
    fn test_detect() {
        let detector = create_detector(true);
        let detection = detector.detect(&[7, 11, 13, 7, 11, 17]);
        assert_eq!(detection.num_scored_tokens, 5);
        assert_eq!(detection.score, 3.6035536941461612);
        assert_eq!(detection.p_value, 0.7057587701966649);
        assert!(!detection.is_watermarked);

        let empty_detection = detector.detect(&[]);
        assert_eq!(empty_detection.num_scored_tokens, 0);
        assert_eq!(empty_detection.score, 0.0);
        assert_eq!(empty_detection.p_value, 1.0);
        assert!(!empty_detection.is_watermarked);

        let detector_2 = WatermarkDetector::new(true, 0.7057587701966649, 42, 2).unwrap();
        let detection_2 = detector_2.detect(&[7, 11, 13, 7, 11, 17]);
        assert!(detection_2.is_watermarked);
    }

    #[test]
    fn test_resolve_profiles() {
        let valid_vllm_gumbel_v1 = Profile {
            release: ProviderRelease::Vllm(VllmRelease::V0_35_0),
            algorithm: WatermarkingAlgorithm::Vllm(Gumbel),
            prf: Prf::Vllm(Philox),
            key: 42,
            context_width: 2,
            deduplicate_contexts: true,
            threshold: 0.01,
        };
        assert_eq!(
            resolve(&valid_vllm_gumbel_v1),
            Ok(SchemeId::VllmGumbelPhiloxV1)
        );

        let mut invalid_threshold = valid_vllm_gumbel_v1;
        invalid_threshold.threshold = 0.0;

        assert!(matches!(
            WatermarkDetector::from_profile(&invalid_threshold),
            Err(BuildError::Config(ConfigError::InvalidThreshold))
        ));
    }
}
