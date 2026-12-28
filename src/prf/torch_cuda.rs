/// Number of low bits used for the radix sort in PyTorch 2.13's CUDA randperm.
///
/// PyTorch targets a 90% probability of distinct keys and shuffles ties
/// separately. Widths above 32 bits require 64-bit sort keys.
fn key_bits(n: u32) -> u32 {
    let n = f64::from(n);
    let log_term = n - (6.0 * n.powi(2) + 1.0) / (12.0 * 0.9_f64.ln());
    64_u32.min(log_term.log2().ceil() as u32)
}

#[cfg(test)]
mod tests {
    use super::key_bits;

    #[test]
    fn matches_cuda_probe_key_widths() {
        // Distinct permutation sizes from the Transformers CUDA probe,
        // including the fixed SelfHash table.
        for (n, expected) in [
            (32, 13),
            (128, 17),
            (129, 17),
            (32_000, 33),
            (50_257, 34),
            (128_256, 37),
            (151_936, 37),
            (1_000_003, 43),
        ] {
            assert_eq!(key_bits(n), expected, "n = {n}");
        }
    }

    #[test]
    fn switches_to_64_bit_keys_after_30_083_elements() {
        assert_eq!(key_bits(30_083), 32);
        assert_eq!(key_bits(30_084), 33);
    }

    #[test]
    fn handles_empty_and_small_permutations() {
        assert_eq!(key_bits(0), 0);
        assert_eq!(key_bits(1), 3);
        assert_eq!(key_bits(2), 5);
    }

    #[test]
    fn caps_the_width_at_64_bits() {
        assert_eq!(key_bits(1_394_115_657), 63);
        assert_eq!(key_bits(1_394_115_658), 64);
        // The uncapped formula would require 67 bits.
        assert_eq!(key_bits(u32::MAX), 64);
    }
}
