//! Token detection API exposed to Alef for language bindings.
use crustmark::{Profile, SglangAlgorithm, SglangPrf, SglangProfile, VllmAlgorithm, VllmPrf, VllmProfile};

pub struct Config {
    pub engine: String,
    pub release: String,
    pub algorithm: String,
    // Decimal strings preserve all 64 bits across Alef's JS number boundary.
    pub key: String,
    pub threshold: f64,
    pub context: usize,
    pub deduplicate: Option<bool>,
    pub max_contexts: Option<usize>,
    pub alpha: Option<f64>,
    pub key_b: Option<String>,
    pub mixing_probability: Option<f64>,
}

pub struct Detection {
    pub num_scored_tokens: usize,
    pub score: f64,
    pub p_value: f64,
    pub is_watermarked: bool,
}

pub struct WatermarkDetector {
    inner: crustmark::WatermarkDetector,
}

impl WatermarkDetector {
    pub fn new(config: Config) -> Result<Self, String> {
        let c = config;
        let key = c.key.parse::<u64>().map_err(|_| "Invalid key")?;
        let profile = match c.engine.as_str() {
            "vllm" if c.key_b.is_none() && c.mixing_probability.is_none() && c.max_contexts.is_none() => {
                let algorithm = match (c.algorithm.as_str(), c.alpha) {
                    ("gumbel", None) => VllmAlgorithm::Gumbel,
                    ("dual_key_gumbel", Some(alpha)) => VllmAlgorithm::DualKeyGumbel { alpha },
                    _ => return Err("Expected gumbel or dual_key_gumbel with alpha".into()),
                };
                Profile::Vllm(VllmProfile {
                    release: c.release.parse().map_err(|_| "Unsupported vLLM release")?,
                    algorithm,
                    prf: VllmPrf::Philox,
                    key,
                    context_width: c.context,
                    deduplicate_contexts: c.deduplicate.ok_or("Missing deduplicate_contexts")?,
                    threshold: c.threshold,
                })
            }
            "sglang" if c.alpha.is_none() && c.deduplicate.is_none() => {
                let algorithm = match (c.algorithm.as_str(), c.key_b, c.mixing_probability) {
                    ("gumbel", None, None) => SglangAlgorithm::Gumbel,
                    ("dual_key_gumbel", Some(key_b), Some(mixing_probability)) => SglangAlgorithm::DualKeyGumbel {
                        key_b: key_b.parse().map_err(|_| "Invalid key_b")?,
                        mixing_probability,
                    },
                    _ => return Err("Expected gumbel or dual_key_gumbel with key_b and mixing_probability".into()),
                };
                Profile::Sglang(SglangProfile {
                    release: c.release.parse().map_err(|_| "Unsupported SGLang release")?,
                    algorithm,
                    prf: SglangPrf::MurmurHash3,
                    key,
                    context_window: c.context,
                    max_contexts: c.max_contexts.ok_or("Missing max_contexts")?,
                    threshold: c.threshold,
                })
            }
            _ => return Err("Invalid engine or incompatible profile fields".into()),
        };
        let inner = crustmark::WatermarkDetector::from_profile(&profile).map_err(|e| e.to_string())?;
        Ok(Self { inner })
    }

    pub fn detect(&self, token_ids: Vec<u32>, prompt_token_ids: Vec<u32>) -> Detection {
        let d = self.inner.detect_with_prompt(&token_ids, &prompt_token_ids);
        Detection {
            num_scored_tokens: d.num_scored_tokens,
            score: d.score,
            p_value: d.p_value,
            is_watermarked: d.is_watermarked,
        }
    }
}
