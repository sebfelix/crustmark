/// Number of low bits used for the radix sort in PyTorch 2.13's CUDA randperm.
///
/// PyTorch targets a 90% probability of distinct keys and shuffles ties
/// separately. Widths above 32 bits require 64-bit sort keys.
fn key_bits(n: u32) -> u32 {
    let n = f64::from(n);
    let log_term = n - (6.0 * n.powi(2) + 1.0) / (12.0 * 0.9_f64.ln());
    64_u32.min(log_term.log2().ceil() as u32)
}

/// Location of a token's sort key in PyTorch's CUDA Philox output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PhiloxPosition {
    /// CUDA thread index, used as the Philox subsequence.
    thread: u32,
    /// Zero-based index of the four-word draw within this thread.
    block: u32,
    /// Selects the first (0) or second (1) pair of 32-bit words.
    pair: usize,
}

impl PhiloxPosition {
    /// Maps a vocabulary index to its thread, draw and word pair.
    /// Each pass over the threads consumes one pair per thread.
    ///
    /// # Panics
    ///
    /// Panics if `thread_capacity` is zero.
    fn new(index: u32, thread_capacity: u32) -> Self {
        let lane = index / thread_capacity;
        Self {
            thread: index % thread_capacity,
            block: lane / 2,
            pair: (lane % 2) as usize,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{PhiloxPosition, key_bits};

    #[test]
    fn cycles_through_threads_before_advancing_the_pair_and_block() {
        for (index, thread, block, pair) in [
            (0, 0, 0, 0),
            (3, 3, 0, 0),
            (4, 0, 0, 1),
            (7, 3, 0, 1),
            (8, 0, 1, 0),
            (13, 1, 1, 1),
        ] {
            assert_eq!(
                PhiloxPosition::new(index, 4),
                PhiloxPosition {
                    thread,
                    block,
                    pair
                },
                "index = {index}"
            );
        }
    }

    #[test]
    fn last_selfhash_table_entry_uses_the_seventeenth_draw_on_the_probe_gpu() {
        // The recorded laptop GPU has 20 SMs with 1,536 threads each.
        assert_eq!(
            PhiloxPosition::new(1_000_002, 30_720),
            PhiloxPosition {
                thread: 16_962,
                block: 16,
                pair: 0
            }
        );
    }

    #[test]
    fn handles_full_width_indices_and_capacities() {
        assert_eq!(
            PhiloxPosition::new(u32::MAX, 1),
            PhiloxPosition {
                thread: 0,
                block: u32::MAX / 2,
                pair: 1
            }
        );
        assert_eq!(
            PhiloxPosition::new(u32::MAX, u32::MAX),
            PhiloxPosition {
                thread: 0,
                block: 0,
                pair: 1
            }
        );
    }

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
