use sha2::{Digest, Sha256};

use crate::statistics::binomial_survival;

const HASH_MULTIPLIER: i64 = 6364136223846793005;
const HASH_INCREMENT: i64 = 1;
const HASH_ROUNDS: usize = 12;
const HASH_SHIFT: u32 = 5;
const G_VALUE_SHIFT: u32 = 30;

// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/synthid/algorithm.py#L46
pub(crate) fn compute_hash_iv(keys: &[i64]) -> i64 {
    let mut hasher = Sha256::new();
    for key in keys {
        hasher.update(key.to_le_bytes());
    }
    let digest = hasher.finalize();
    digest.iter().fold(0_u128, |acc, &byte| {
        (acc * 256 + u128::from(byte)) % (i64::MAX as u128)
    }) as i64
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
}

impl ContextHistory {
    fn new(capacity: usize) -> Self {
        ContextHistory {
            hashes: vec![0_i64; capacity],
            cursor: 0,
        }
    }

    fn record(&mut self, hash: i64) -> bool {
        let is_new = !self.hashes.contains(&hash);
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
    pub(crate) fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<u32> {
        let mut tokens = vec![0_u32; self.ngram_len - 1];
        tokens.extend_from_slice(token_ids);
        tokens
    }

    pub(crate) fn windows<'a>(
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

pub(crate) fn collect_scores(
    windows: impl Iterator<Item = (usize, i64, u32)>,
    keys: &[i64],
) -> (usize, usize) {
    windows.fold((0, 0), |(count, score), (_, hash, token)| {
        let g_values = keys
            .iter()
            .filter(|&&key| compute_g_value(hash, token, key))
            .count();
        (count + 1, score + g_values)
    })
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
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/sglang/1.0.1/synthid.json"))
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
                compute_hash_iv(&keys),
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
    fn collected_scores_match_sglang_g_values_and_mask() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let policy = policy_from_input(input);
            let keys: Vec<i64> = serde_json::from_value(input["keys"].clone()).unwrap();
            let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
            let padded = policy.prepare_inputs(&tokens);
            let windows = policy.windows(&padded, compute_hash_iv(&keys));

            let mut expected = (0, 0);
            for (i, apply) in output["apply_mask"].as_array().unwrap().iter().enumerate() {
                if apply.as_bool().unwrap() {
                    expected.0 += 1;
                    expected.1 += output["g_values"][i].as_str().unwrap().matches('1').count();
                }
            }
            assert_eq!(collect_scores(windows, &keys), expected, "{}", case["name"]);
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
