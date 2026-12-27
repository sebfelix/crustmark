/// Derives the Transformers `lefthash` seed from the last preceding token,
/// regardless of the configured context width.
pub(crate) fn lefthash_seed(hashing_key: u64, previous_token: u32) -> u64 {
    // Match Python's exact multiplication before reducing the 96-bit product.
    let product = u128::from(hashing_key) * u128::from(previous_token);
    let seed = product % u128::from(u64::MAX);
    // The remainder is strictly less than u64::MAX.
    seed as u64
}

#[cfg(test)]
mod tests {
    use super::lefthash_seed;

    #[test]
    fn lefthash_matches_transformers_5_27_1() {
        assert_eq!(lefthash_seed(15_485_863, 3), 46_457_589);
        assert_eq!(lefthash_seed((1 << 40) + 3, 13), 14_293_651_161_127);
    }

    #[test]
    fn lefthash_handles_zero_factors() {
        assert_eq!(lefthash_seed(0, u32::MAX), 0);
        assert_eq!(lefthash_seed(15_485_863, 0), 0);
    }

    #[test]
    fn lefthash_reduces_the_full_product_modulo_u64_max() {
        assert_eq!(lefthash_seed(u64::MAX, 1), 0);
        // 2^64 leaves a remainder of 1. Wrapping multiplication would yield 0.
        assert_eq!(lefthash_seed(1 << 63, 2), 1);
        assert_eq!(
            lefthash_seed(u64::MAX - 1, u32::MAX),
            u64::MAX - u64::from(u32::MAX)
        );
    }
}
