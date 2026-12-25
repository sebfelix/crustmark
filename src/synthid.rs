use sha2::{Digest, Sha256};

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

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn context_hashes_match_sglang() {
        for case in references() {
            let input = &case["in"];
            let output = &case["out"];
            let hash_iv = output["hash_iv"].as_i64().unwrap();
            let width = input["ngram_len"].as_u64().unwrap() as usize - 1;
            let tokens: Vec<u32> = serde_json::from_value(input["token_ids"].clone()).unwrap();
            let expected = output["context_hashes"].as_array().unwrap();
            assert_eq!(tokens.len(), expected.len());
            let mut padded = vec![0; width];
            padded.extend(tokens);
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
