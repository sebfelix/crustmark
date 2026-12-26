/// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/gumbel/detector.py#L23
pub(crate) fn murmur3_words(words: &[u32]) -> u32 {
    let mut state = 0_u32;
    for &word in words {
        let mut value = word.wrapping_mul(0xCC9E2D51);
        value = value.rotate_left(15).wrapping_mul(0x1B873593);
        state = (state ^ value)
            .rotate_left(13)
            .wrapping_mul(5)
            .wrapping_add(0xE6546B64);
    }
    state ^= (words.len() as u32).wrapping_mul(4);
    state ^= state >> 16;
    state = state.wrapping_mul(0x85EBCA6B);
    state ^= state >> 13;
    state = state.wrapping_mul(0xC2B2AE35);
    state ^ (state >> 16)
}

/// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/gumbel/detector.py#L41
pub(crate) fn watermark_hash(key: u64, context_hash: u32, token_id: u32) -> u32 {
    murmur3_words(&[key as u32, (key >> 32) as u32, context_hash, token_id])
}

/// re-implementation of https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/sampling/watermarking/gumbel/detector.py#L47
pub(crate) fn position_coin(key_a: u64, key_b: u64, context_hash: u32) -> u32 {
    murmur3_words(&[
        key_a as u32,
        (key_a >> 32) as u32,
        key_b as u32,
        (key_b >> 32) as u32,
        context_hash,
    ])
}

#[cfg(test)]
mod tests {
    use super::{murmur3_words, position_coin, watermark_hash};

    #[test]
    fn position_coin_matches_sglang() {
        // SGLang 1.0.1 position_coin for context [7, 11].
        let b = 0x8000_0000_0000_002B;
        for (key_a, key_b, expected) in [
            (42, b, 0xF001_DBB7),
            (b, 42, 0xDD4E_3796),
            (42, 43, 0xB3A3_1690),
            (0, 0, 0xCC36_492C),
        ] {
            assert_eq!(position_coin(key_a, key_b, 0x27ED_2B40), expected);
        }
    }

    // Expected values from SGLang v1.0.1's _murmur3_words.
    #[test]
    fn empty_input() {
        assert_eq!(murmur3_words(&[]), 0);
    }

    #[test]
    fn single_word_extremes() {
        assert_eq!(murmur3_words(&[0]), 0x2362_F9DE);
        assert_eq!(murmur3_words(&[u32::MAX]), 0x7629_3B50);
    }

    #[test]
    fn word_order_matches_sglang() {
        assert_eq!(murmur3_words(&[7, 11]), 0x27ED_2B40);
        assert_eq!(murmur3_words(&[11, 7]), 0x906F_B72D);
    }

    #[test]
    fn watermark_hash_matches_sglang_for_64_bit_keys() {
        // SGLang v1.0.1, context [7, 11], token 13. The first two keys
        // differ only in the most significant bit.
        for (key, expected) in [
            (42, 0xC644_B25F),
            (0x8000_0000_0000_002A, 0xA0B9_85C6),
            (0x1234_5678_ABCD_EF01, 0x5899_4DDE),
        ] {
            assert_eq!(
                watermark_hash(key, 0x27ED_2B40, 13),
                expected,
                "key={key:#x}"
            );
        }
    }
}
