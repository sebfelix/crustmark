use super::philox::philox4x32_10;

/// Number of low bits used for the radix sort in PyTorch 2.13's CUDA randperm.
///
/// PyTorch targets a 90% probability of distinct keys and shuffles ties
/// separately. Widths above 32 bits require 64-bit sort keys.
fn key_bits(n: u32) -> u32 {
    let n = f64::from(n);
    let log_term = n - (6.0 * n.powi(2) + 1.0) / (12.0 * 0.9_f64.ln());
    64_u32.min(log_term.log2().ceil() as u32)
}

/// Returns both raw 64-bit draws from one Philox block on a CUDA thread.
///
/// PyTorch packs each consecutive pair of words with the first word in the
/// high half. Range reduction and radix masking happen after this step.
fn philox_pairs(seed: u64, thread: u32, block: u32) -> [u64; 2] {
    let [x, y, z, w] = philox_words(seed, thread, block);
    [
        (u64::from(x) << 32) | u64::from(y),
        (u64::from(z) << 32) | u64::from(w),
    ]
}

/// Returns four consecutive 32-bit words in CUDA draw order.
///
/// The thread selects the Philox subsequence and the block selects a draw
/// within it. The tie shuffle consumes these words individually.
fn philox_words(seed: u64, thread: u32, block: u32) -> [u32; 4] {
    let key = [seed as u32, (seed >> 32) as u32];
    let counter = [block, 0, thread, 0];
    philox4x32_10(counter, key)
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

/// Range and radix mask shared by all keys of one CUDA permutation.
#[derive(Debug, Clone, Copy)]
struct SortKey {
    mask: u64,
    use_32bit: bool,
}

impl SortKey {
    /// Selects the smallest supported integer width for the required radix bits.
    fn new(n: u32) -> Self {
        let bits = key_bits(n);
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        };
        Self {
            mask,
            use_32bit: bits <= 32,
        }
    }

    /// Converts a raw Philox pair to its unsigned radix sort key.
    ///
    /// PyTorch's random_ excludes the signed maximum, leaving 2^width - 1
    /// possible values. The signed lower bound cancels out when CUB flips
    /// the sign bit before sorting, so only reduction and masking remain.
    fn apply(&self, raw: u64) -> u64 {
        let reduced = if self.use_32bit {
            raw % u64::from(u32::MAX)
        } else {
            raw % u64::MAX
        };
        reduced & self.mask
    }
}

/// Generates CUDA randperm keys in token ID order, before sorting or breaking ties.
///
/// Each Philox draw supplies two keys per thread. The first keys occupy one
/// pass over the threads, followed by the second keys in the same thread order.
/// The final draw may end partway through either pass.
///
/// Returns an empty vector if `n` or `thread_capacity` is zero.
fn sort_keys(n: u32, seed: u64, thread_capacity: u32) -> Vec<u64> {
    if thread_capacity == 0 {
        return [].to_vec();
    }

    let sort_key = SortKey::new(n);
    let mut keys = vec![0_u64; n as usize];
    let stride = thread_capacity as usize;

    for (block, chunk) in keys.chunks_mut(2 * stride).enumerate() {
        let (first, second) = chunk.split_at_mut(stride.min(chunk.len()));

        for (thread, slot) in first.iter_mut().enumerate() {
            let [a, b] = philox_pairs(seed, thread as u32, block as u32);
            *slot = sort_key.apply(a);
            if let Some(other) = second.get_mut(thread) {
                *other = sort_key.apply(b);
            }
        }
    }
    keys
}

/// Returns token IDs in ascending key order before CUDA shuffles ties.
/// Equal keys retain their original token ID order.
fn stable_order(keys: &[u64]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..keys.len() as u32).collect();
    order.sort_by_key(|token_id| keys[*token_id as usize]);
    order
}

/// Shuffles one group of equal keys in place using CUDA's Fisher-Yates order.
///
/// The group's start position in the sorted permutation selects the Philox
/// subsequence. Draws begin after the `blocks` consumed by key generation.
fn shuffle_group(group: &mut [u32], seed: u64, start: u32, blocks: u32) {
    let mut words = [0_u32; 4];
    for (draw, i) in (1..group.len()).rev().enumerate() {
        // Each block supplies four consecutive swaps.
        if draw % 4 == 0 {
            words = philox_words(seed, start, blocks + (draw / 4) as u32);
        }
        let word = words[draw % 4];
        let j = word as usize % (i + 1);
        group.swap(i, j);
    }
}

/// Shuffles runs of equal keys in the stable token order.
///
/// Each run starts a Philox subsequence at its absolute position in `order`,
/// so singleton runs also count towards the next group's start position.
fn shuffle_ties(keys: &[u64], order: &mut [u32], seed: u64, blocks: u32) {
    let mut start = 0_u32;

    for group in order.chunk_by_mut(|a, b| keys[*a as usize] == keys[*b as usize]) {
        if group.len() > 1 {
            shuffle_group(group, seed, start, blocks);
        }
        start += group.len() as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::{
        PhiloxPosition, SortKey, key_bits, philox_pairs, philox_words, shuffle_group, shuffle_ties,
        sort_keys, stable_order,
    };

    #[test]
    fn leaves_empty_and_distinct_key_orders_unchanged() {
        shuffle_ties(&[], &mut [], 58, 1);
        let keys = [42, 17, 73, 10];
        let mut order = stable_order(&keys);
        shuffle_ties(&keys, &mut order, 58, 1);
        assert_eq!(order, [3, 1, 0, 2]);
    }

    #[test]
    fn groups_tokens_by_key_in_sorted_order() {
        // Synthetic inputs and expected permutations from cuda_probe.py's permute.
        let keys = [42, 17, 42, 10, 73, 42, 73];
        let mut order = stable_order(&keys);
        shuffle_ties(&keys, &mut order, 4, 2);
        assert_eq!(order, [3, 1, 5, 0, 2, 6, 4]);
    }

    #[test]
    fn counts_singletons_between_ties_at_both_ends() {
        let keys = [1, 1, 2, 3, 3, 3, 4, 5, 5];
        let mut order = stable_order(&keys);
        shuffle_ties(&keys, &mut order, 1, 2);
        assert_eq!(order, [1, 0, 2, 4, 3, 5, 6, 8, 7]);
    }

    #[test]
    fn leaves_empty_and_singleton_groups_unchanged() {
        shuffle_group(&mut [], 58, 6, 1);
        let mut group = [42];
        shuffle_group(&mut group, 58, 6, 1);
        assert_eq!(group, [42]);
    }

    #[test]
    fn reproduces_the_recorded_cuda_tie_at_position_six() {
        let mut order = stable_order(&sort_keys(32, 58, 30_720));
        assert_eq!(&order[6..8], &[0, 5]);
        shuffle_group(&mut order[6..8], 58, 6, 1);
        assert_eq!(&order[..12], &[13, 25, 11, 3, 26, 6, 5, 0, 10, 20, 28, 31]);
    }

    #[test]
    fn advances_philox_after_every_four_swaps() {
        // Synthetic ties from cuda_probe.py's permute, with token IDs rebased
        // to zero. Groups of six and ten need the next block for the final swap.
        for expected in [
            &[4, 0, 1, 3, 2][..],
            &[2, 1, 3, 5, 0, 4],
            &[6, 5, 3, 2, 1, 0, 8, 7, 4],
            &[0, 8, 7, 3, 6, 5, 9, 4, 1, 2],
        ] {
            let mut group: Vec<u32> = (0..expected.len() as u32).collect();
            shuffle_group(&mut group, 58, 6, 1);
            assert_eq!(group, expected);
        }
    }

    #[test]
    fn matches_word_order_for_the_first_cuda_probe_tie() {
        // For n = 32 and seed = 58, tokens 0 and 5 tie at sorted position 6.
        // The probe model starts their shuffle after one block of key draws.
        assert_eq!(
            philox_words(58, 6, 1),
            [0x28e4_03f6, 0xbc24_dd87, 0xabad_02e4, 0x0f0b_2e8a]
        );
    }

    #[test]
    fn orders_empty_and_single_token_inputs() {
        assert!(stable_order(&[]).is_empty());
        assert_eq!(stable_order(&[u64::MAX]), [0]);
    }

    #[test]
    fn preserves_token_order_within_equal_keys() {
        assert_eq!(stable_order(&[42, 17, 42, 10]), [3, 1, 0, 2]);
        let keys: Vec<_> = (0..128).map(|id| id % 2).collect();
        let expected: Vec<u32> = (0..128).step_by(2).chain((1..128).step_by(2)).collect();
        assert_eq!(stable_order(&keys), expected);
    }

    #[test]
    fn compares_all_bits_of_unsigned_keys() {
        assert_eq!(stable_order(&[u64::MAX, 1 << 32, 1, 0]), [3, 2, 1, 0]);
    }

    #[test]
    fn matches_cuda_permutation_prefix_when_keys_are_distinct() {
        // The probe recorded no ties for this seed, so the stable order is final.
        let keys = sort_keys(32, 0, 30_720);
        assert_eq!(
            &stable_order(&keys)[..12],
            &[7, 3, 17, 1, 23, 27, 19, 9, 25, 15, 21, 0]
        );
    }

    #[test]
    fn returns_no_keys_for_empty_input_or_zero_capacity() {
        assert!(sort_keys(0, 58, 4).is_empty());
        assert!(sort_keys(8, 58, 0).is_empty());
    }

    #[test]
    fn matches_individual_draws_for_complete_and_partial_passes() {
        let seed = 58;
        for capacity in 1..=16 {
            // Cover every possible tail length after zero or more full blocks.
            for n in 1..=4 * capacity + 1 {
                let key = SortKey::new(n);
                let expected: Vec<_> = (0..n)
                    .map(|index| {
                        let pos = PhiloxPosition::new(index, capacity);
                        key.apply(philox_pairs(seed, pos.thread, pos.block)[pos.pair])
                    })
                    .collect();
                assert_eq!(
                    sort_keys(n, seed, capacity),
                    expected,
                    "n = {n}, capacity = {capacity}"
                );
            }
        }
    }

    #[test]
    fn matches_cuda_probe_across_multiple_philox_blocks() {
        use sha2::{Digest, Sha256};

        // PyTorch 2.13 on the RTX PRO 1000 laptop GPU, 20 SMs × 1,536 threads.
        // The probe hashes unsorted keys as little-endian 64-bit integers.
        let mut digest = Sha256::new();
        for key in sort_keys(128_256, (1 << 40) + 3, 30_720) {
            digest.update(key.to_le_bytes());
        }
        assert_eq!(
            digest.finalize().as_slice(),
            &[
                0x8d, 0x77, 0xac, 0x92, 0xfa, 0x8c, 0x5b, 0x32, 0x25, 0xa6, 0xa4, 0x94, 0x05, 0x04,
                0x83, 0x6e, 0x28, 0x13, 0x8a, 0x5a, 0xcb, 0x86, 0x33, 0x9d, 0x4a, 0x0a, 0xe2, 0x2e,
                0x09, 0x27, 0xba, 0x76,
            ]
        );
    }

    #[test]
    fn reduces_the_full_draw_before_masking_low_bits() {
        let key = SortKey::new(32);
        assert_eq!(key.apply(1 << 32), 1);
        assert_eq!(key.apply(0x3fff), 0x1fff);
        assert_eq!(SortKey::new(0).apply(1), 0);
    }

    #[test]
    fn switches_the_reduction_range_at_the_radix_boundary() {
        let max = u64::from(u32::MAX);
        assert_eq!(SortKey::new(30_083).apply(max), 0);
        let wide = SortKey::new(30_084);
        assert_eq!(wide.apply(max), max);
        assert_eq!(wide.apply(1 << 32), 1 << 32);
        assert_eq!(wide.apply(1 << 33), 0);
    }

    #[test]
    fn preserves_all_64_bits_except_the_excluded_endpoint() {
        let key = SortKey::new(u32::MAX);
        assert_eq!(key.apply(u64::MAX - 1), u64::MAX - 1);
        assert_eq!(key.apply(u64::MAX), 0);
    }

    // Each expected pair packs four successive outputs from PyTorch 2.13's
    // at::Philox4_32(seed, thread, block) in CUDA random_ order.
    #[test]
    fn packs_both_word_pairs_in_cuda_order() {
        assert_eq!(
            philox_pairs(0, 0, 0),
            [0x6627_e8d5_e169_c58d, 0xbc57_ac4c_9b00_dbd8]
        );
    }

    #[test]
    fn distinguishes_thread_and_block_counters() {
        let seed = 15_485_863;
        assert_eq!(
            philox_pairs(seed, 1, 0),
            [0x03ca_5159_7e9e_15f5, 0x7a1c_3e8c_b518_92e3]
        );
        assert_eq!(
            philox_pairs(seed, 0, 1),
            [0xa11c_4d58_0214_33f2, 0x3192_1617_29cc_2b38]
        );
    }

    #[test]
    fn uses_both_halves_of_wide_seeds() {
        assert_eq!(
            philox_pairs((1 << 40) + 3, 1024, 5),
            [0xc35e_70e8_ba92_2cf6, 0xe0dc_7660_7a0e_6cd0]
        );
        assert_eq!(
            philox_pairs(u64::MAX - 1, 151_935, 24),
            [0xde58_a68d_e335_c040, 0xf1ed_48ce_f40b_0359]
        );
    }

    #[test]
    fn selects_the_second_pair_before_drawing_another_block() {
        let draw = |index| {
            let pos = PhiloxPosition::new(index, 30_720);
            philox_pairs(15_485_863, pos.thread, pos.block)[pos.pair]
        };
        assert_eq!(draw(0), 0xe650_7aea_249e_4ed6);
        assert_eq!(draw(30_720), 0x091f_9a53_b96b_094a);
        assert_eq!(draw(61_440), 0xa11c_4d58_0214_33f2);
    }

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
