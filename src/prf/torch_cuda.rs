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

    /// Computes one token's sort key without generating the full permutation.
    ///
    /// # Panics
    ///
    /// Panics if `thread_capacity` is zero.
    fn at(&self, seed: u64, token_id: u32, thread_capacity: u32) -> u64 {
        let pos = PhiloxPosition::new(token_id, thread_capacity);
        let pairs = philox_pairs(seed, pos.thread, pos.block);
        self.apply(pairs[pos.pair])
    }

    /// Yields the valid sort keys of one Philox block in thread order.
    ///
    /// Each thread contributes its first key and, if present, its second.
    /// The caller supplies the number of valid keys in this block as
    /// `len`, at most twice the thread capacity.
    fn block_keys(
        &self,
        seed: u64,
        block: u32,
        thread_capacity: u32,
        len: u32,
    ) -> impl Iterator<Item = u64> {
        let first = len.min(thread_capacity);
        let second = len.saturating_sub(thread_capacity);

        (0..first).flat_map(move |thread| {
            let [a, b] = philox_pairs(seed, thread, block);
            [
                Some(self.apply(a)),
                (thread < second).then(|| self.apply(b)),
            ]
            .into_iter()
            .flatten()
        })
    }

    /// Lazily yields keys for token IDs `0..n` in Philox draw order.
    /// Each thread's keys are adjacent, so positions need not match token IDs.
    /// A shorter prefix retains the full vocabulary's key width from [`Self::new`].
    ///
    /// # Panics
    ///
    /// Panics if `thread_capacity` is zero.
    fn iter(&self, n: u32, seed: u64, thread_capacity: u32) -> impl Iterator<Item = u64> {
        let blocks = n.div_ceil(thread_capacity).div_ceil(2);
        // If twice the capacity exceeds u32::MAX, all n keys fit in one block.
        let block_size = thread_capacity.saturating_mul(2);
        (0..blocks).flat_map(move |block| {
            let remaining = n - block * block_size;
            let len = remaining.min(block_size);

            self.block_keys(seed, block, thread_capacity, len)
        })
    }

    /// Returns the token's zero-based position within its tie group before shuffling.
    ///
    /// Stable sorting puts exactly the smaller token IDs with the same key
    /// before this token in the group. `pivot` is the target token's key.
    ///
    /// # Panics
    ///
    /// Panics if `thread_capacity` is zero.
    fn tie_position(&self, seed: u64, token_id: u32, thread_capacity: u32, pivot: u64) -> usize {
        self.iter(token_id, seed, thread_capacity)
            .filter(|key| *key == pivot)
            .count()
    }
}

/// Checks whether `token_id` is in the first `greenlist_size` entries of
/// the CUDA permutation without allocating a vocabulary-sized buffer.
///
/// Requires `greenlist_size <= vocab_size`. Returns false for out-of-range
/// tokens or zero thread capacity. Uses constant space and linear worst-case time.
pub(crate) fn is_green(
    vocab_size: u32,
    greenlist_size: u32,
    seed: u64,
    token_id: u32,
    thread_capacity: u32,
) -> bool {
    debug_assert!(greenlist_size <= vocab_size);
    if thread_capacity == 0 || token_id >= vocab_size || greenlist_size == 0 {
        return false;
    }
    if greenlist_size == vocab_size {
        return true;
    }

    let key = SortKey::new(vocab_size);
    let pivot = key.at(seed, token_id, thread_capacity);
    let keys = key.iter(vocab_size, seed, thread_capacity);

    match green_by_rank(keys, pivot, vocab_size, greenlist_size) {
        RankDecision::Green => true,
        RankDecision::Red => false,
        RankDecision::Tie { start, len } => {
            // Only a tie spanning the cutoff requires replaying the shuffle.
            let position = key.tie_position(seed, token_id, thread_capacity, pivot);
            let blocks = vocab_size.div_ceil(thread_capacity).div_ceil(2);
            let shuffled = shuffled_position(position, len as usize, seed, start, blocks);

            (start + shuffled as u32) < greenlist_size
        }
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
        return Vec::new();
    }

    let sort_key = SortKey::new(n);
    let mut keys = vec![0_u64; n as usize];
    let stride = thread_capacity as usize;

    for (block, chunk) in keys.chunks_mut(stride.saturating_mul(2)).enumerate() {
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
    for (i, j) in shuffle_swaps(group.len(), seed, start, blocks) {
        group.swap(i, j);
    }
}

/// Yields CUDA's Fisher-Yates swaps for a tie group of `len` tokens.
///
/// Both indices are relative to the group. The first descends from `len - 1`
/// to 1, and the second ranges from 0 through the first, including self-swaps.
/// The group's absolute `start` selects the Philox subsequence, and `blocks`
/// skips the draws already consumed by key generation.
fn shuffle_swaps(
    len: usize,
    seed: u64,
    start: u32,
    blocks: u32,
) -> impl Iterator<Item = (usize, usize)> {
    let mut words = [0_u32; 4];
    (1..len).rev().enumerate().map(move |(draw, i)| {
        // Each block supplies four consecutive swaps.
        if draw % 4 == 0 {
            words = philox_words(seed, start, blocks + (draw / 4) as u32);
        }
        let word = words[draw % 4];
        let j = word as usize % (i + 1);
        (i, j)
    })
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

/// Reproduces PyTorch 2.13 CUDA `randperm` for a freshly seeded generator.
///
/// `thread_capacity` counts threads in complete 256-thread blocks across
/// the generating GPU's SMs. Returns an empty vector for zero size or capacity.
pub(super) fn randperm(n: u32, seed: u64, thread_capacity: u32) -> Vec<u32> {
    if thread_capacity == 0 || n == 0 {
        return Vec::new();
    }

    // Each Philox block supplies two passes over the threads. A partial
    // final pass still consumes the block before the tie shuffle starts.
    let blocks = n.div_ceil(thread_capacity).div_ceil(2);

    let keys = sort_keys(n, seed, thread_capacity);
    let mut order = stable_order(&keys);
    shuffle_ties(&keys, &mut order, seed, blocks);
    order
}

/// Greenlist membership before CUDA shuffles equal keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RankDecision {
    Green,
    Red,
    /// The boundary splits this run of equal keys in the sorted permutation.
    Tie {
        /// Zero-based position of the first matching key.
        start: u32,
        /// Number of matching keys, including the target.
        len: u32,
    },
}

/// Decides greenlist membership as soon as enough keys fall strictly on
/// either side of the target key. Returns [`RankDecision::Tie`] if the boundary
/// splits the target's tie group and the shuffle must decide membership.
///
/// The iterator must cover all `vocab_size` keys, including `pivot`.
/// Requires `0 < greenlist_size < vocab_size`.
fn green_by_rank(
    keys: impl Iterator<Item = u64>,
    pivot: u64,
    vocab_size: u32,
    greenlist_size: u32,
) -> RankDecision {
    let mut lower = 0_u32;
    let mut higher = 0_u32;

    for key in keys {
        lower += u32::from(key < pivot);
        higher += u32::from(key > pivot);

        if lower >= greenlist_size {
            return RankDecision::Red;
        }
        if higher >= vocab_size - greenlist_size {
            return RankDecision::Green;
        }
    }

    RankDecision::Tie {
        start: lower,
        len: vocab_size - lower - higher,
    }
}

/// Tracks one token through a tie shuffle without allocating the group.
///
/// Both the input and result are zero-based positions relative to the group.
/// Requires `position < len`. The absolute group start and the number of
/// blocks used for key generation select the same draws as [`shuffle_group`].
fn shuffled_position(mut position: usize, len: usize, seed: u64, start: u32, blocks: u32) -> usize {
    for (i, j) in shuffle_swaps(len, seed, start, blocks) {
        if position == j {
            // Future swaps touch only indices below i, even after a self-swap.
            return i;
        }
        if position == i {
            position = j;
        }
    }
    position
}

#[cfg(test)]
mod tests {
    use super::{
        PhiloxPosition, RankDecision, SortKey, green_by_rank, is_green, key_bits, philox_pairs,
        philox_words, randperm, shuffle_group, shuffle_swaps, shuffle_ties, shuffled_position,
        sort_keys, stable_order,
    };

    #[test]
    fn is_green_checks_token_and_capacity_before_accepting_a_full_list() {
        assert!(!is_green(0, 0, 58, 0, 4));
        assert!(!is_green(8, 8, 58, 8, 4));
        assert!(!is_green(8, 8, 58, 0, 0));
        assert!(!is_green(8, 0, 58, 0, 4));
        assert!(is_green(8, 8, 58, 7, 4));
    }

    #[test]
    fn is_green_matches_every_prefix_of_small_cuda_permutations() {
        // Include partial blocks, a three-way tie (seed 1267, capacity 4)
        // and a capacity larger than the entire vocabulary.
        for capacity in [1, 4, 30_720] {
            for n in [1, 2, 7, 8, 9, 17, 32] {
                for seed in [0, 58, 97, 1267, (1 << 40) + 3, u64::MAX] {
                    let order = randperm(n, seed, capacity);
                    for (rank, &id) in order.iter().enumerate() {
                        for size in 0..=n {
                            assert_eq!(
                                is_green(n, size, seed, id, capacity),
                                rank < size as usize,
                                "n={n}, size={size}, seed={seed}, id={id}, capacity={capacity}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn is_green_matches_recorded_transformers_cuda_greenlists() {
        // Complete 25% greenlists from LeftHash and SelfHash with the seeds
        // observed by cuda_probe.py after the processor seeded its generator.
        for (seed, green) in [
            (46_457_589, [10, 23, 14, 0, 6, 19, 5, 30]),
            (12_203_387_435_257_434_475, [1, 13, 29, 16, 23, 0, 18, 30]),
        ] {
            for id in 0..32 {
                assert_eq!(
                    is_green(32, 8, seed, id, 30_720),
                    green.contains(&id),
                    "seed={seed}, id={id}"
                );
            }
        }
    }

    #[test]
    fn is_green_resolves_recorded_ties_on_both_sides_of_the_key_width_switch() {
        for (n, seed, ids) in [
            (32, 58, [0, 5]),
            (30_083, 16, [1_014, 22_781]),
            (30_084, 13, [62, 20_183]),
        ] {
            let order = randperm(n, seed, 30_720);
            // All three recorded shuffles reverse the two tied tokens.
            let start = order
                .windows(2)
                .position(|pair| pair == [ids[1], ids[0]])
                .unwrap() as u32;
            assert!(is_green(n, start + 1, seed, ids[1], 30_720));
            assert!(!is_green(n, start + 1, seed, ids[0], 30_720));
        }
    }

    #[test]
    fn stops_as_soon_as_the_greenlist_is_full_of_smaller_keys() {
        let mut keys = [1, 5, 2, 8, 9].into_iter();
        assert_eq!(green_by_rank(&mut keys, 5, 5, 2), RankDecision::Red);
        assert_eq!(keys.as_slice(), &[8, 9]);
    }

    #[test]
    fn stops_as_soon_as_larger_keys_fill_the_suffix() {
        let mut keys = [9, 8, 7, 5, 1].into_iter();
        assert_eq!(green_by_rank(&mut keys, 5, 5, 2), RankDecision::Green);
        assert_eq!(keys.as_slice(), &[5, 1]);
    }

    #[test]
    fn defers_only_when_the_boundary_splits_the_target_tie() {
        let keys = [34, 7, 42, 34, 12, 56, 68, 91];
        let decide = |size| green_by_rank(keys.into_iter(), 34, 8, size);
        assert_eq!(decide(2), RankDecision::Red);
        assert_eq!(decide(3), RankDecision::Tie { start: 2, len: 2 });
        assert_eq!(decide(4), RankDecision::Green);
    }

    #[test]
    fn reports_the_full_tie_at_the_end_of_the_permutation() {
        let keys = [9, 2, 9, 1, 9];
        assert_eq!(
            green_by_rank(keys.into_iter(), 9, 5, 4),
            RankDecision::Tie { start: 2, len: 3 }
        );
    }

    #[test]
    fn rank_decisions_match_every_cut_of_small_sorted_inputs() {
        // Enumerate all sequences over three key values, including all-equal inputs.
        for n in 2..=8_u32 {
            for mut code in 0..3_u32.pow(n) {
                let keys: Vec<u64> = (0..n)
                    .map(|_| {
                        let key = code % 3;
                        code /= 3;
                        u64::from(key)
                    })
                    .collect();
                let mut sorted = keys.clone();
                sorted.sort_unstable();
                for size in 1..n {
                    let (green, red) = sorted.split_at(size as usize);
                    for pivot in 0..3 {
                        let expected = match (green.contains(&pivot), red.contains(&pivot)) {
                            (true, false) => RankDecision::Green,
                            (false, true) => RankDecision::Red,
                            (true, true) => {
                                let start = sorted.partition_point(|&key| key < pivot);
                                let end = sorted.partition_point(|&key| key <= pivot);
                                RankDecision::Tie {
                                    start: start as u32,
                                    len: (end - start) as u32,
                                }
                            }
                            (false, false) => continue,
                        };
                        assert_eq!(
                            green_by_rank(keys.iter().copied(), pivot, n, size),
                            expected,
                            "keys = {keys:?}, pivot = {pivot}, size = {size}"
                        );
                    }
                }
            }
        }
    }

    // cuda_probe.py fingerprints both keys and token IDs as little-endian
    // 64-bit integers. Stream the values to avoid a second full-size buffer.
    fn fingerprint(values: impl IntoIterator<Item = u64>) -> String {
        use sha2::{Digest, Sha256};
        use std::fmt::Write;

        let mut digest = Sha256::new();
        for value in values {
            digest.update(value.to_le_bytes());
        }
        let mut hex = String::with_capacity(64);
        for byte in digest.finalize() {
            write!(hex, "{byte:02x}").unwrap();
        }
        hex
    }

    #[test]
    fn randperm_handles_empty_inputs_and_zero_capacity() {
        assert!(randperm(0, 58, 4).is_empty());
        assert!(randperm(8, 58, 0).is_empty());
        assert!(randperm(0, 58, 0).is_empty());
        assert_eq!(randperm(1, 58, 4), [0]);
    }

    #[test]
    fn randperm_counts_partial_blocks_before_shuffling_ties() {
        // Synthetic probe cases with four threads. The last key starts
        // a new block in both cases, changing the order of the tied IDs.
        assert_eq!(randperm(9, 97, 4), [1, 3, 2, 8, 5, 7, 0, 6, 4]);
        assert_eq!(
            randperm(17, 41, 4),
            [8, 2, 14, 6, 4, 16, 1, 3, 15, 13, 11, 10, 0, 12, 7, 5, 9]
        );
    }

    #[test]
    fn randperm_matches_rtx_pro_1000_laptop() {
        check_cuda_report(
            include_str!("../../tests/reference_generators/transformers/cuda.rtx-pro-1000.json"),
            30_720,
        );
    }

    #[test]
    fn randperm_matches_quadro_rtx_6000() {
        check_cuda_report(
            include_str!("../../tests/reference_generators/transformers/cuda.quadro-rtx-6000.json"),
            73_728,
        );
    }

    fn check_cuda_report(json: &str, capacity: u32) {
        let report: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(report["mode"], "cuda");
        assert_eq!(report["torch"], "2.13.0+cu130");
        assert_eq!(report["transformers"], "5.27.1");
        assert_eq!(report["ok"], true);
        assert_eq!(report["capacity"], capacity);
        let cases = report["permutations"].as_array().unwrap();
        assert_eq!(cases.len(), 12);
        for case in cases {
            let n = serde_json::from_value(case["n"].clone()).unwrap();
            let seed = case["seed"].as_str().unwrap().parse().unwrap();
            let order = randperm(n, seed, capacity);
            assert_eq!(
                case["permutation"]["sha256"],
                fingerprint(order.into_iter().map(u64::from)),
                "n = {n}, seed = {seed}"
            );
        }

        // Compare the entire ordered greenlist from each observed generator seed.
        let windows = report["windows"].as_array().unwrap();
        assert_eq!(windows.len(), 12);
        for window in windows {
            let n: u32 = serde_json::from_value(window["n"].clone()).unwrap();
            let seed = window["actual_seed"].as_str().unwrap().parse().unwrap();
            let green = randperm(n, seed, capacity)
                .into_iter()
                .take((n / 4) as usize);
            assert_eq!(
                window["greenlist"]["sha256"],
                fingerprint(green.map(u64::from)),
                "n = {n}, seed = {seed}"
            );
        }
    }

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
    fn tracks_both_tokens_in_the_recorded_cuda_tie() {
        assert_eq!(shuffled_position(0, 2, 58, 6, 1), 1);
        assert_eq!(shuffled_position(1, 2, 58, 6, 1), 0);
    }

    #[test]
    fn tracks_repeated_moves_and_self_swaps() {
        // The probe model moves 9 to 2, then to 6. Position 5 swaps with itself.
        assert_eq!(shuffled_position(9, 10, 58, 6, 1), 6);
        assert_eq!(shuffled_position(5, 10, 58, 6, 1), 5);
    }

    #[test]
    fn tracked_positions_match_every_token_in_the_shuffled_group() {
        for (seed, start, blocks) in [(0, 0, 1), (58, 6, 1), ((1 << 40) + 3, 1024, 17)] {
            for len in 1..=64 {
                // Label each token by its original position.
                let mut group: Vec<u32> = (0..len as u32).collect();
                shuffle_group(&mut group, seed, start, blocks);
                for (expected, &original) in group.iter().enumerate() {
                    assert_eq!(
                        shuffled_position(original as usize, len, seed, start, blocks),
                        expected,
                        "seed = {seed}, len = {len}, original = {original}"
                    );
                }
            }
        }
    }

    #[test]
    fn yields_no_swaps_for_empty_or_singleton_groups() {
        for len in [0, 1] {
            assert_eq!(shuffle_swaps(len, 58, 6, 1).next(), None);
        }
    }

    #[test]
    fn yields_the_recorded_cuda_tie_as_one_relative_swap() {
        // Tokens 0 and 5 at positions 6 and 7 exchange places in the probe.
        assert!(shuffle_swaps(2, 58, 6, 1).eq([(1, 0)]));
    }

    #[test]
    fn yields_probe_swaps_across_three_philox_blocks() {
        // Synthetic group from cuda_probe.py's Philox model. Keep self-swaps
        // in the sequence even though they leave the permutation unchanged.
        let swaps: Vec<_> = shuffle_swaps(10, 58, 6, 1).collect();
        assert_eq!(
            swaps,
            [
                (9, 2),
                (8, 1),
                (7, 4),
                (6, 2),
                (5, 5),
                (4, 2),
                (3, 3),
                (2, 2),
                (1, 1),
            ]
        );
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
    fn tie_position_matches_stable_order_for_recorded_cuda_ties() {
        // The last case uses 64-bit keys even though both tied IDs are below
        // the size threshold for switching to the wider key type.
        for (n, seed, ids) in [
            (32, 58, [0, 5]),
            (30_083, 16, [1_014, 22_781]),
            (30_084, 13, [62, 20_183]),
        ] {
            let key = SortKey::new(n);
            let keys = sort_keys(n, seed, 30_720);
            let pivot = keys[ids[0] as usize];
            let group: Vec<_> = stable_order(&keys)
                .into_iter()
                .filter(|&id| keys[id as usize] == pivot)
                .collect();
            assert_eq!(group, ids);
            for (position, id) in group.into_iter().enumerate() {
                assert_eq!(
                    key.tie_position(seed, id, 30_720, pivot),
                    position,
                    "n = {n}, id = {id}"
                );
            }
        }
    }

    #[test]
    fn tie_position_counts_only_lower_ids_across_philox_blocks() {
        // The probe model gives IDs 7, 8 and 15 the same key. With four
        // threads, ID 8 starts the second block and ID 15 ends it.
        let key = SortKey::new(32);
        for (position, id) in [7, 8, 15].into_iter().enumerate() {
            assert_eq!(key.at(1267, id, 4), 7973);
            assert_eq!(key.tie_position(1267, id, 4, 7973), position);
        }
    }

    #[test]
    fn iter_matches_bulk_keys_across_block_boundaries() {
        let seed = (1 << 40) + 3;
        for capacity in [1, 4, 17] {
            for n in 0..=6 * capacity + 1 {
                let mut expected = sort_keys(n, seed, capacity);
                let mut actual: Vec<_> = SortKey::new(n).iter(n, seed, capacity).collect();
                // Rank comparisons require the same keys with the same multiplicities.
                expected.sort_unstable();
                actual.sort_unstable();
                assert_eq!(actual, expected, "n = {n}, capacity = {capacity}");
            }
        }
    }

    #[test]
    fn bulk_and_streamed_keys_handle_large_capacities() {
        let key = SortKey::new(9);
        // Doubling the first capacity would wrap to zero on 32-bit targets.
        for capacity in [1 << 31, u32::MAX] {
            let expected: Vec<_> = (0..9).map(|id| key.at(58, id, capacity)).collect();
            assert_eq!(sort_keys(9, 58, capacity), expected);
            assert_eq!(key.iter(9, 58, capacity).collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn rank_can_stop_between_two_keys_of_the_same_thread() {
        let key = SortKey::new(32);
        let seed = 15_485_863;
        // Thread zero yields token 0 (2497) then token 4 (925).
        // One larger key suffices to put token 4 in the first 31 positions.
        let pivot = key.at(seed, 4, 4);
        let mut keys = key.iter(32, seed, 4);
        assert_eq!(green_by_rank(&mut keys, pivot, 32, 31), RankDecision::Green);
        assert_eq!(keys.next(), Some(pivot));
    }

    #[test]
    fn rank_defers_the_recorded_cuda_tie_with_streamed_keys() {
        let key = SortKey::new(32);
        for id in [0, 5] {
            let pivot = key.at(58, id, 30_720);
            let decide = |size| green_by_rank(key.iter(32, 58, 30_720), pivot, 32, size);
            assert_eq!(decide(6), RankDecision::Red);
            assert_eq!(decide(7), RankDecision::Tie { start: 6, len: 2 });
            assert_eq!(decide(8), RankDecision::Green);
        }
    }

    #[test]
    fn block_keys_interleave_only_valid_pairs() {
        let key = SortKey::new(32);
        let seed = 15_485_863;
        // The second pass covers threads 0 and 1 only.
        let expected = [0, 4, 1, 5, 2, 3].map(|id| key.at(seed, id, 4));
        assert_eq!(key.block_keys(seed, 0, 4, 6).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn block_keys_match_individual_lookups_for_every_tail_length() {
        let seed = (1 << 40) + 3;
        for n in [30_083, 30_084] {
            let key = SortKey::new(n);
            for capacity in 1..=16 {
                for block in [0, 1, 5] {
                    let start = block * 2 * capacity;
                    for len in 0..=2 * capacity {
                        // Rank counting is independent of the order of the keys.
                        let mut expected: Vec<_> = (start..start + len)
                            .map(|id| key.at(seed, id, capacity))
                            .collect();
                        let mut actual: Vec<_> =
                            key.block_keys(seed, block, capacity, len).collect();
                        expected.sort_unstable();
                        actual.sort_unstable();
                        assert_eq!(
                            actual, expected,
                            "n = {n}, capacity = {capacity}, block = {block}, len = {len}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn direct_lookup_alternates_pairs_for_both_key_widths() {
        // Thread zero across four passes, from cuda_probe.py's random_keys.
        for (n, capacity, expected) in [
            (32, 4, [2_497, 925, 330, 335]),
            (
                128_256,
                30_720,
                [
                    43_564_027_606,
                    84_715_178_314,
                    103_114_093_554,
                    99_485_494_072,
                ],
            ),
        ] {
            let key = SortKey::new(n);
            let actual = [0, 1, 2, 3].map(|pass| key.at(15_485_863, pass * capacity, capacity));
            assert_eq!(actual, expected, "n = {n}");
        }
    }

    #[test]
    fn direct_lookup_matches_bulk_keys_across_the_width_boundary() {
        let seed = (1 << 40) + 3;
        for n in [30_083, 30_084] {
            let key = SortKey::new(n);
            for (id, expected) in sort_keys(n, seed, 1024).into_iter().enumerate() {
                assert_eq!(
                    key.at(seed, id as u32, 1024),
                    expected,
                    "n = {n}, id = {id}"
                );
            }
        }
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
        assert_eq!(
            fingerprint(sort_keys(128_256, (1 << 40) + 3, 30_720)),
            "8d77ac92fa8c5b3225a6a4940504836e28138a5acb86339d4a0ae22e0927ba76"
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
