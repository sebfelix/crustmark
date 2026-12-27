/// Reproduces PyTorch 2.13's CPU `torch.randperm(n)` for `n < u32::MAX / 20`.
///
/// Transformers uses this permutation to build the fixed table for `selfhash`.
/// PyTorch switches to a different shuffle with 64-bit draws at the size limit.
pub(crate) fn randperm(n: u32, seed: u64) -> Vec<u32> {
    if n == 0 {
        return Vec::new();
    }
    let mut permutation = Vec::from_iter(0..n);
    // PyTorch initializes the CPU MT19937 state from the low 32 bits of the seed.
    let mut rng = rand_mt::Mt::new(seed as u32);
    // Match PyTorch's forward shuffle and consume exactly one draw per swap.
    // Rejection sampling would change the sequence of subsequent draws.
    for i in 0..n - 1 {
        let j = i + rng.next_u32() % (n - i);
        permutation.swap(i as usize, j as usize);
    }
    permutation
}

/// Checks whether `token_id` occurs in the first `greenlist_size` entries of
/// [`randperm`] without allocating a vocabulary-sized permutation.
///
/// Requires `greenlist_size <= vocab_size` and `vocab_size < u32::MAX / 20`.
/// Tracks only the token's position, using constant space.
pub(crate) fn is_green(vocab_size: u32, greenlist_size: u32, seed: u64, token_id: u32) -> bool {
    debug_assert!(greenlist_size <= vocab_size);
    let mut rng = rand_mt::Mt::new(seed as u32);
    let mut position = token_id;
    for i in 0..greenlist_size {
        // Each swap can draw from the entire unshuffled suffix of the vocabulary.
        let j = i + rng.next_u32() % (vocab_size - i);
        // Position i is final after this swap, including when i == j.
        if position == j {
            return true;
        } else if position == i {
            position = j;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{is_green, randperm};

    #[test]
    fn matches_transformers_cpu_greenlist() {
        // Transformers 5.27.1, lefthash, key 15485863, preceding token 3.
        let green = [26, 31, 27, 23, 16, 17, 21, 25];
        for token in 0..32 {
            assert_eq!(
                is_green(32, 8, 46_457_589, token),
                green.contains(&token),
                "token {token}"
            );
        }
    }

    #[test]
    fn greenlist_matches_every_prefix_of_small_permutations() {
        for seed in (0..32).chain([1 << 40, u64::MAX]) {
            for n in [1, 2, 5, 11] {
                let permutation = randperm(n, seed);
                for size in 0..=n {
                    let green = &permutation[..size as usize];
                    for token in 0..n {
                        assert_eq!(
                            is_green(n, size, seed, token),
                            green.contains(&token),
                            "seed={seed}, n={n}, size={size}, token={token}"
                        );
                    }
                }
            }
        }
    }

    // PyTorch 2.13.0+cpu reference values:
    // torch.randperm(n, generator=torch.Generator(device="cpu").manual_seed(seed))
    #[test]
    fn empty_and_singleton_permutations() {
        assert!(randperm(0, 42).is_empty());
        assert_eq!(randperm(1, 42), [0]);
    }

    #[test]
    fn matches_pytorch_cpu_permutations() {
        assert_eq!(randperm(8, 0), [4, 0, 7, 3, 2, 5, 1, 6]);
        assert_eq!(randperm(10, 42), [2, 6, 1, 8, 4, 5, 0, 9, 3, 7]);
    }

    #[test]
    fn uses_only_the_low_32_seed_bits() {
        let expected = [10, 9, 1, 6, 4, 11, 3, 7, 2, 0, 8, 5];
        assert_eq!(randperm(12, 3), expected);
        assert_eq!(randperm(12, (1 << 40) + 3), expected);
        assert_eq!(
            randperm(12, u64::MAX),
            [3, 1, 8, 9, 2, 6, 10, 11, 0, 5, 7, 4]
        );
    }

    #[test]
    fn matches_transformers_selfhash_table_with_default_key() {
        let table = randperm(1_000_003, 15_485_863);
        assert_eq!(table.len(), 1_000_003);
        let indices = [0, 1, 2, 7, 11, 127, 151_935, 500_001, 1_000_002];
        assert_eq!(
            indices.map(|i| table[i]),
            [
                138_280, 994_103, 467_886, 784_932, 49_376, 63_943, 904_750, 453_143, 865_023
            ]
        );
    }
}
