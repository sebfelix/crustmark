use super::{torch_cpu, torch_cuda};

/// Derives the Transformers `lefthash` seed from the last preceding token,
/// regardless of the configured context width.
pub(crate) fn lefthash_seed(hashing_key: u64, previous_token: u32) -> u64 {
    // Match Python's exact multiplication before reducing the 96-bit product.
    let product = u128::from(hashing_key) * u128::from(previous_token);
    let seed = product % u128::from(u64::MAX);
    // The remainder is strictly less than u64::MAX.
    seed as u64
}

/// Length of the fixed permutation used by Transformers, independent of vocabulary size.
const TABLE_SIZE: u32 = 1_000_003;

/// Derives Transformers `selfhash` seeds from a key-specific lookup table.
/// The generating device determines the table permutation. All windows
/// scored with that table use the same seed calculation.
pub(crate) struct SelfHash {
    hashing_key: u64,
    fixed_table: Box<[u32]>,
}

impl SelfHash {
    /// Builds the lookup table using PyTorch's CPU permutation order.
    pub(crate) fn new_cpu(hashing_key: u64) -> Self {
        Self {
            hashing_key,
            fixed_table: torch_cpu::randperm(TABLE_SIZE, hashing_key).into_boxed_slice(),
        }
    }

    /// Reproduces PyTorch's CUDA lookup table on the CPU.
    ///
    /// `thread_capacity` must be positive and match the generating GPU's
    /// effective thread capacity for PyTorch random key generation.
    pub(crate) fn new_cuda(hashing_key: u64, thread_capacity: u32) -> Self {
        debug_assert!(thread_capacity > 0);
        Self {
            hashing_key,
            fixed_table: torch_cuda::randperm(TABLE_SIZE, hashing_key, thread_capacity)
                .into_boxed_slice(),
        }
    }

    /// Returns the greenlist seed for a window ending with the candidate token.
    /// The caller selects the last `context_width` tokens, including the candidate.
    ///
    /// # Panics
    ///
    /// Panics if `window` is empty.
    pub(crate) fn seed(&self, window: &[u32]) -> u64 {
        let lookup = |token: u32| i64::from(self.fixed_table[(token % TABLE_SIZE) as usize]) + 1;

        let key = self.hashing_key as i64;
        let b = lookup(*window.last().expect("Window must not be empty"));
        // PyTorch multiplies in signed int64 tensors and takes the minimum after overflow.
        let min = window
            .iter()
            .map(|&token| {
                let a = lookup(token);
                key.wrapping_mul(a).wrapping_mul(b)
            })
            .min()
            .expect("SelfHash requires a non-empty window");
        // Python's modulo returns a nonnegative remainder even for a negative minimum.
        let seed = i128::from(min).rem_euclid(i128::from(u64::MAX));
        seed as u64
    }
}

#[cfg(test)]
mod tests {
    use super::{SelfHash, lefthash_seed};
    use crate::prf::torch_cpu::{is_green, randperm};
    use crate::prf::torch_cuda;

    // Recorded by cuda_probe.py with Transformers 5.27.1 and PyTorch 2.13.0
    // on an RTX PRO 1000 Blackwell laptop GPU (20 SMs × 1,536 threads).
    const CUDA_CAPACITY: u32 = 30_720;

    #[test]
    fn cuda_selfhash_reuses_the_table_across_context_widths() {
        let hash = SelfHash::new_cuda(15_485_863, CUDA_CAPACITY);
        for (window, expected_seed, green) in [
            (
                &[3][..],
                24_835_641_853_151_367,
                [10, 25, 27, 2, 21, 8, 9, 23],
            ),
            (
                &[7, 11, 3],
                5_183_316_967_778_838,
                [7, 23, 15, 10, 30, 9, 24, 13],
            ),
        ] {
            let seed = hash.seed(window);
            assert_eq!(seed, expected_seed);
            assert_eq!(&torch_cuda::randperm(32, seed, CUDA_CAPACITY)[..8], &green);
        }
    }

    #[test]
    fn cuda_selfhash_matches_wide_key_and_large_context_token() {
        let hash = SelfHash::new_cuda((1 << 40) + 3, CUDA_CAPACITY);
        let seed = hash.seed(&[0, 31, 13]);
        assert_eq!(seed, 12_203_387_435_257_434_475);
        assert_eq!(hash.seed(&[0, 151_935, 13]), seed);
        assert_eq!(
            &torch_cuda::randperm(32, seed, CUDA_CAPACITY)[..8],
            &[1, 13, 29, 16, 23, 0, 18, 30]
        );
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "thread_capacity > 0")]
    fn cuda_selfhash_requires_positive_capacity() {
        SelfHash::new_cuda(42, 0);
    }

    #[test]
    fn seeds_and_ordered_greenlists_match_transformers_cpu() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/tokens/transformers/5.27.1/red_green.json"
        ))
        .unwrap();
        let vectors = fixture["greenlists"].as_array().unwrap();
        assert_eq!(vectors.len(), 6);
        for case in vectors {
            let key = case["hashing_key"].as_u64().unwrap();
            let ids: Vec<u32> = serde_json::from_value(case["token_ids"].clone()).unwrap();
            assert_eq!(case["context_width"], ids.len());
            // These are processor inputs. LeftHash has no target appended yet.
            let seed = match case["seeding_scheme"].as_str().unwrap() {
                "lefthash" => lefthash_seed(key, *ids.last().unwrap()),
                "selfhash" => SelfHash::new_cpu(key).seed(&ids),
                scheme => panic!("Unknown seeding scheme: {scheme}"),
            };
            assert_eq!(case["seed"], seed, "{case}");
            let vocab: u32 = serde_json::from_value(case["vocab_size"].clone()).unwrap();
            let size = (f64::from(vocab) * case["greenlist_ratio"].as_f64().unwrap()) as u32;
            let expected: Vec<u32> = serde_json::from_value(case["greenlist_ids"].clone()).unwrap();
            assert_eq!(&randperm(vocab, seed)[..size as usize], expected, "{case}");
            for token in 0..vocab {
                assert_eq!(
                    is_green(vocab, size, seed, token),
                    expected.contains(&token),
                    "token {token} in {case}"
                );
            }
        }
    }

    #[test]
    fn selfhash_matches_transformers_5_27_1() {
        let hash = SelfHash::new_cpu(15_485_863);
        assert_eq!(hash.seed(&[3]), 12_974_505_249_251_180_699);
        // This window produces both positive and negative signed products.
        assert_eq!(hash.seed(&[7, 11, 3]), 11_126_170_155_911_504_069);

        let wide_key = SelfHash::new_cpu((1 << 40) + 3);
        assert_eq!(wide_key.seed(&[0, 31, 13]), 13_602_847_781_738_140_942);
    }

    #[test]
    fn selfhash_wraps_context_and_candidate_indices_at_table_size() {
        let hash = SelfHash::new_cpu(42);
        let expected = 13_951_707_648_648;
        assert_eq!(hash.seed(&[7, 11, 3]), expected);
        assert_eq!(hash.seed(&[1_000_010, 11, 1_000_006]), expected);
    }

    #[test]
    #[should_panic(expected = "Window must not be empty")]
    fn selfhash_requires_a_candidate_token() {
        SelfHash::new_cpu(42).seed(&[]);
    }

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
