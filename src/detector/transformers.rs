use crate::TransformersSeedingScheme;
use crate::prf::transformers::{SelfHash, lefthash_seed};

/// Key-specific state shared across all windows scored by a detector.
enum SeedGenerator {
    LeftHash(u64),
    SelfHash(SelfHash),
}

impl SeedGenerator {
    /// Builds the lookup table once for SelfHash. LeftHash only needs the key.
    fn new(scheme: TransformersSeedingScheme, hashing_key: u64) -> Self {
        match scheme {
            TransformersSeedingScheme::LeftHash => Self::LeftHash(hashing_key),
            TransformersSeedingScheme::SelfHash => Self::SelfHash(SelfHash::new(hashing_key)),
        }
    }

    /// Derives the greenlist seed for the target at the end of the window.
    /// LeftHash uses its immediate predecessor. SelfHash uses the entire window.
    ///
    /// # Panics
    ///
    /// Panics if LeftHash receives fewer than two tokens or SelfHash receives
    /// an empty window.
    fn seed(&self, window: &[u32]) -> u64 {
        match self {
            Self::LeftHash(key) => lefthash_seed(*key, window[window.len() - 2]),
            Self::SelfHash(generator) => generator.seed(window),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lefthash_uses_only_the_immediate_predecessor() {
        let generator = SeedGenerator::new(TransformersSeedingScheme::LeftHash, 15_485_863);
        assert_eq!(generator.seed(&[3, 7]), 46_457_589);
        assert_eq!(generator.seed(&[3, 11]), 46_457_589);
        assert_eq!(generator.seed(&[13, 3, 11]), 46_457_589);
    }

    #[test]
    fn selfhash_includes_the_target_in_the_window() {
        let generator = SeedGenerator::new(TransformersSeedingScheme::SelfHash, 15_485_863);
        // Reference seeds from Transformers 5.27.1.
        assert_eq!(generator.seed(&[3]), 12_974_505_249_251_180_699);
        assert_eq!(generator.seed(&[7, 11, 3]), 11_126_170_155_911_504_069);
    }
}
