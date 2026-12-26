use std::collections::HashSet;

use sha2::{Digest, Sha256};

use crate::ConfigError;

const HASH_MULTIPLIER: i64 = 6364136223846793005;
const HASH_INCREMENT: i64 = 1;
const HASH_ROUNDS: usize = 12;
const HASH_SHIFT: u32 = 5;
const G_VALUE_SHIFT: u32 = 30;

// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L46
pub(crate) fn compute_hash_iv(keys: &[i64]) -> Result<i64, ConfigError> {
    if !(1..=64).contains(&keys.len()) {
        return Err(ConfigError::InvalidNumberOfSynthIdKeys);
    }
    let mut seen = HashSet::with_capacity(keys.len());
    if keys.iter().any(|key| !seen.insert(key)) {
        return Err(ConfigError::DuplicateSynthIdKeys);
    }

    let mut hasher = Sha256::new();
    for key in keys {
        hasher.update(key.to_le_bytes());
    }
    let digest = hasher.finalize();
    Ok(digest.iter().fold(0_u128, |acc, &byte| {
        (acc * 256 + u128::from(byte)) % (i64::MAX as u128)
    }) as i64)
}

fn accumulate_hash(current_hash: i64, data: i64) -> i64 {
    current_hash
        .wrapping_add(data)
        .wrapping_mul(HASH_MULTIPLIER)
        .wrapping_add(HASH_INCREMENT)
}

// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L36
fn hash_context(context: &[u32], hash_iv: i64) -> i64 {
    context.iter().fold(hash_iv, |acc, &token_id| {
        accumulate_hash(acc, i64::from(token_id))
    })
}

//re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L112
fn compute_g_value(context_hash: i64, token_id: u32, key: i64) -> bool {
    let mut hash = accumulate_hash(context_hash, i64::from(token_id));
    hash = accumulate_hash(hash, key);
    for _ in 0..HASH_ROUNDS {
        hash = accumulate_hash(hash, 1) >> HASH_SHIFT;
    }
    (hash >> G_VALUE_SHIFT) & 1 != 0
}

struct ContextHistory {
    hashes: Vec<i64>,
    cursor: usize,
    filled: usize,
}

impl ContextHistory {
    fn new(capacity: usize) -> Self {
        ContextHistory {
            hashes: vec![0_i64; capacity],
            cursor: 0,
            filled: 0,
        }
    }

    fn record(&mut self, hash: i64) -> bool {
        // Unwritten slots in SGLang contain zero. Only scan the populated prefix.
        let is_new = (hash != 0 || self.filled == self.hashes.len())
            && !self.hashes[..self.filled].contains(&hash);
        self.filled = (self.filled + 1).min(self.hashes.len());
        self.hashes[self.cursor] = hash;
        self.cursor = (self.cursor + 1) % self.hashes.len();
        is_new
    }
}

pub(crate) struct SglangSynthIdContextPolicy {
    pub(crate) ngram_len: usize,
    pub(crate) context_history_size: usize,
    pub(crate) skip_first_ngram_calls: bool,
}

impl SglangSynthIdContextPolicy {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if !(2..=17).contains(&self.ngram_len) {
            return Err(ConfigError::InvalidSynthIdNgramLen);
        }
        if !(1..=2048).contains(&self.context_history_size) {
            return Err(ConfigError::InvalidSynthIdContextHistorySize);
        }
        Ok(())
    }

    pub(crate) fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<u32> {
        let mut tokens = vec![0_u32; self.ngram_len - 1];
        tokens.extend_from_slice(token_ids);
        tokens
    }

    pub(crate) fn scored_windows<'a>(
        &self,
        tokens: &'a [u32],
        hash_iv: i64,
    ) -> impl Iterator<Item = (usize, i64, u32)> + 'a {
        // Until eviction is possible, the generation mask already excludes all repeats.
        let positions = tokens.len().saturating_sub(self.ngram_len - 1);
        let can_repeat = positions > self.context_history_size + 1;
        let mut scored = HashSet::new();
        self.windows(tokens, hash_iv)
            .filter(move |&(_, hash, token)| !can_repeat || scored.insert((hash, token)))
    }

    // Reproduce SGLang's generation mask before any statistical filtering.
    fn windows<'a>(
        &self,
        tokens: &'a [u32],
        hash_iv: i64,
    ) -> impl Iterator<Item = (usize, i64, u32)> + 'a {
        let mut history = ContextHistory::new(self.context_history_size);
        let skip = if self.skip_first_ngram_calls {
            self.ngram_len - 1
        } else {
            0
        };

        tokens
            .windows(self.ngram_len)
            .enumerate()
            .skip(skip)
            .filter_map(move |(position, window)| {
                let (&token, context) = window.split_last().unwrap();
                let hash = hash_context(context, hash_iv);
                history.record(hash).then_some((position, hash, token))
            })
    }
}

pub(crate) fn synthid_score(context_hash: i64, token_id: u32, keys: &[i64]) -> f64 {
    keys.iter()
        .filter(|&&key| compute_g_value(context_hash, token_id, key))
        .count() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_starts_zero_filled() {
        let mut history = ContextHistory::new(1);
        assert!(!history.record(0));
        assert!(history.record(7));
        assert!(history.record(0));
    }

    #[test]
    fn zero_remains_in_history_until_all_zero_slots_are_overwritten() {
        let mut history = ContextHistory::new(3);
        assert!(history.record(1));
        assert!(!history.record(0));
        assert!(history.record(2));
        assert!(history.record(3));
        assert!(history.record(4));
        assert!(history.record(0));
    }

    #[test]
    fn scoring_filters_duplicates_after_updating_history() {
        let policy = SglangSynthIdContextPolicy {
            ngram_len: 2,
            context_history_size: 1,
            skip_first_ngram_calls: true,
        };
        let positions = |ids: &[u32]| {
            let padded = policy.prepare_inputs(ids);
            policy
                .scored_windows(&padded, 42)
                .map(|(i, _, _)| i)
                .collect::<Vec<_>>()
        };
        // The masked [7, 8] at position 2 can still score at position 4.
        assert_eq!(positions(&[7, 7, 8, 7, 8, 9]), [1, 3, 4, 5]);
        // The duplicate [7, 7] at position 4 still masks position 5.
        assert_eq!(positions(&[7, 7, 8, 7, 7, 9]), [1, 3]);
    }

    #[test]
    fn history_matches_sglang_for_repeats_and_eviction() {
        for case in references() {
            let input = &case["in"];
            if input["skip_first_ngram_calls"].as_bool().unwrap() {
                continue;
            }
            let capacity = input["context_history_size"].as_u64().unwrap() as usize;
            let mut history = ContextHistory::new(capacity);
            let hashes = case["out"]["context_hashes"].as_array().unwrap();
            let expected = case["out"]["apply_mask"].as_array().unwrap();
            assert_eq!(hashes.len(), expected.len());
            for (i, hash) in hashes.iter().enumerate() {
                assert_eq!(
                    history.record(hash.as_i64().unwrap()),
                    expected[i].as_bool().unwrap(),
                    "{} at token {i}",
                    case["name"]
                );
            }
        }
    }

    fn references() -> Vec<serde_json::Value> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../tests/fixtures/tokens/sglang/1.0.1/synthid.json"
        ))
        .unwrap();
        let cases = fixture["references"].as_array().unwrap();
        assert!(!cases.is_empty());
        cases.clone()
    }

    #[test]
    fn hash_iv_matches_sglang() {
        for case in references() {
            let keys: Vec<i64> = serde_json::from_value(case["in"]["keys"].clone()).unwrap();
            assert_eq!(
                compute_hash_iv(&keys).unwrap(),
                case["out"]["hash_iv"].as_i64().unwrap(),
                "{}",
                case["name"]
            );
        }
    }

    #[test]
    fn g_values_match_sglang() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let keys: Vec<i64> = serde_json::from_value(input["keys"].clone()).unwrap();
            let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
            let hashes = output["context_hashes"].as_array().unwrap();
            let expected = output["g_values"].as_array().unwrap();
            assert_eq!(tokens.len(), hashes.len());
            assert_eq!(tokens.len(), expected.len());
            for (i, &token) in tokens.iter().enumerate() {
                let hash = hashes[i].as_i64().unwrap();
                let bits = expected[i].as_str().unwrap();
                assert_eq!(keys.len(), bits.len());
                for (&key, bit) in keys.iter().zip(bits.bytes()) {
                    assert_eq!(
                        u8::from(compute_g_value(hash, token, key)),
                        bit - b'0',
                        "{} at token {i}, key {key}",
                        case["name"]
                    );
                }
            }
        }
    }

    fn policy_from_input(input: &serde_json::Value) -> SglangSynthIdContextPolicy {
        SglangSynthIdContextPolicy {
            ngram_len: input["ngram_len"].as_u64().unwrap() as usize,
            context_history_size: input["context_history_size"].as_u64().unwrap() as usize,
            skip_first_ngram_calls: input["skip_first_ngram_calls"].as_bool().unwrap(),
        }
    }

    #[test]
    fn windows_match_sglang_apply_mask() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let policy = policy_from_input(input);
            let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
            let hash_iv = output["hash_iv"].as_i64().unwrap();
            let mask = output["apply_mask"].as_array().unwrap();
            assert_eq!(tokens.len(), mask.len());
            let mut expected = Vec::new();
            for (i, apply) in mask.iter().enumerate() {
                if apply.as_bool().unwrap() {
                    let hash = output["context_hashes"][i].as_i64().unwrap();
                    expected.push((i, hash, tokens[i]));
                }
            }
            let padded = policy.prepare_inputs(&tokens);
            let actual: Vec<_> = policy.windows(&padded, hash_iv).collect();
            assert_eq!(actual, expected, "{}", case["name"]);
        }
    }

    #[test]
    fn context_hashes_match_sglang() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let hash_iv = output["hash_iv"].as_i64().unwrap();
            let policy = policy_from_input(input);
            let width = policy.ngram_len - 1;
            let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
            let expected = output["context_hashes"].as_array().unwrap();
            assert_eq!(tokens.len(), expected.len());
            let padded = policy.prepare_inputs(&tokens);
            assert_eq!(&padded[..width], vec![0; width]);
            assert_eq!(&padded[width..], tokens);
            for (i, hash) in expected.iter().enumerate() {
                assert_eq!(
                    hash_context(&padded[i..i + width], hash_iv),
                    hash.as_i64().unwrap(),
                    "{} at token {i}",
                    case["name"]
                );
            }
        }
    }
}
