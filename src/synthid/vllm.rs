use crate::prf::vllm::philox_word;

pub(crate) fn score(key: u64, depth: u8, context: &[i64], token_id: u32) -> f64 {
    let word = philox_word(key, context, token_id);
    let layer_bits = word & (u32::MAX >> (32 - depth));
    f64::from(layer_bits.count_ones())
}
