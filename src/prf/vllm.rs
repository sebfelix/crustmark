use super::philox::philox4x32_10;

const CONTEXT_DOMAIN: u32 = 0x574D4358;
const TOKEN_DOMAIN: u32 = 0x574D544B;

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
    use super::philox_word;

    #[test]
    fn philox_word_matches_vllm_0_35_0() {
        assert_eq!(philox_word(42, &[7, 11], 13), 3_788_454_878);
    }
}
