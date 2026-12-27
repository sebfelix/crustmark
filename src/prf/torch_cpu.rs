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

#[cfg(test)]
mod tests {
    use super::randperm;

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
