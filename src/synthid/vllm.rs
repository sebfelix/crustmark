use crate::prf::vllm::philox_word;

pub(crate) fn score(key: u64, depth: u8, context: &[i64], token_id: u32) -> f64 {
    let word = philox_word(key, context, token_id);
    let layer_bits = word & (u32::MAX >> (32 - depth));
    f64::from(layer_bits.count_ones())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key_derivation::{SYNTHID_TEXT_DOMAIN, derive_domain_key};

    #[test]
    fn maximum_depth_counts_the_high_bit() {
        let key = derive_domain_key(SYNTHID_TEXT_DOMAIN, 42);
        let context = [-1; 4];
        assert_eq!(philox_word(key, &context, 10), 0x8e4d555b);
        assert_eq!(score(key, 31, &context, 10), 16.0);
        assert_eq!(score(key, 32, &context, 10), 17.0);
    }
}
