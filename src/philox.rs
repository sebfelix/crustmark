const PHILOX_M0: u32 = 0xD2511F53;
const PHILOX_M1: u32 = 0xCD9E8D57;
const PHILOX_W0: u32 = 0x9E3779B9;
const PHILOX_W1: u32 = 0xBB67AE85;
const CONTEXT_DOMAIN: u32 = 0x574D4358;
const TOKEN_DOMAIN: u32 = 0x574D544B;

fn mulhilo32(multiplier: u32, value: u32) -> (u32, u32) {
    let product = (multiplier as u64) * (value as u64);
    let low = product as u32;
    let high = (product >> 32) as u32;
    (high, low)
}

pub(crate) fn philox4x32_10(counter: [u32; 4], key: [u32; 2]) -> [u32; 4] {
    let [mut c0, mut c1, mut c2, mut c3] = counter;
    let [mut k0, mut k1] = key;

    for round_index in 0..10 {
        let (high_0, low_0) = mulhilo32(PHILOX_M0, c0);
        let (high_1, low_1) = mulhilo32(PHILOX_M1, c2);
        c0 = high_1 ^ c1 ^ k0;
        c1 = low_1;
        c2 = high_0 ^ c3 ^ k1;
        c3 = low_0;
        if round_index != 9 {
            k0 = k0.wrapping_add(PHILOX_W0);
            k1 = k1.wrapping_add(PHILOX_W1);
        }
    }
    [c0, c1, c2, c3]
}

pub(crate) fn philox_word(key: u64, context: &[i64], token_id: u32) -> u32 {
    let key_0 = key as u32;
    let key_1 = (key >> 32) as u32;
    let mut state = [CONTEXT_DOMAIN, context.len() as u32, 0, 0];

    for offset in (0..context.len()).step_by(4) {
        let block: [u32; 4] = std::array::from_fn(|index| {
            context
                .get(offset + index)
                .map_or(u32::MAX - index as u32, |&word| word as u32)
        });
        let counter = std::array::from_fn(|index| state[index] ^ block[index]);
        state = philox4x32_10(counter, [key_0 ^ offset as u32, key_1]);
    }

    let outputs = philox4x32_10(
        [token_id >> 2, state[0], state[1], state[2]],
        [key_0 ^ state[3], key_1 ^ TOKEN_DOMAIN],
    );
    outputs[(token_id & 3) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mulhilo32_test() {
        let (high, low) = mulhilo32(0xD251_1F53, 0xFFFF_FFFF);
        assert_eq!(high, 0xD251_1F52);
        assert_eq!(low, 0x2DAE_E0AD);
    }

    #[test]
    fn philox4x32_10_test() {
        let counter = [1, 2, 3, 4];
        let key = [5, 6];

        let result = philox4x32_10(counter, key);
        assert_eq!(result, [0xC0C8_39BC, 0x889C_87C5, 0x6198_6739, 0x2D46_23D0]);
    }

    #[test]
    fn philox_word_matches_vllm_0_35_0() {
        assert_eq!(philox_word(42, &[7, 11], 13), 3_788_454_878);
    }
}
