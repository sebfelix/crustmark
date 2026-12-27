use crate::TransformersSeedingScheme;

use std::collections::HashSet;

/// Controls input preparation and n-gram selection for Transformers detection.
pub(crate) struct TransformersContextPolicy {
    /// N-gram width excluding the target for LeftHash and including it for SelfHash.
    pub(crate) context_width: usize,
    /// Determines whether the target token participates in seeding.
    pub(crate) seeding_scheme: TransformersSeedingScheme,
    /// If enabled, score each distinct n-gram including its target only once.
    pub(crate) ignore_repeated_ngrams: bool,
    /// Optional beginning-of-sequence token to skip before scoring.
    pub(crate) bos_token_id: Option<u32>,
}

impl TransformersContextPolicy {
    /// Borrows the input after skipping at most one leading BOS token.
    ///
    /// Returns the original slice if no BOS token is configured or the first
    /// token does not match. Later occurrences are preserved.
    pub(crate) fn prepare_inputs<'a>(&self, token_ids: &'a [u32]) -> &'a [u32] {
        let Some(bos) = self.bos_token_id else {
            return token_ids;
        };
        token_ids.strip_prefix(&[bos]).unwrap_or(token_ids)
    }

    /// Yields overlapping n-grams borrowed from the prepared input in token order.
    ///
    /// The last token is always the target. LeftHash seeds from the token
    /// immediately before it. SelfHash seeds from the entire window.
    ///
    /// Both schemes require more than `context_width` tokens after BOS
    /// removal. Shorter inputs yield no windows, even if a SelfHash window fits.
    ///
    /// With `ignore_repeated_ngrams` enabled, only the first occurrence of
    /// each complete window (including its target) is yielded per call.
    pub(crate) fn windows<'a>(&self, tokens: &'a [u32]) -> impl Iterator<Item = &'a [u32]> {
        let tokens = if tokens.len() <= self.context_width {
            &[]
        } else {
            tokens
        };

        let window_size = match self.seeding_scheme {
            TransformersSeedingScheme::LeftHash => self.context_width + 1,
            TransformersSeedingScheme::SelfHash => self.context_width,
        };

        let mut seen = HashSet::new();
        tokens
            .windows(window_size)
            .filter(move |window| !self.ignore_repeated_ngrams || seen.insert(*window))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(bos_token_id: Option<u32>) -> TransformersContextPolicy {
        TransformersContextPolicy {
            context_width: 1,
            seeding_scheme: TransformersSeedingScheme::LeftHash,
            ignore_repeated_ngrams: false,
            bos_token_id,
        }
    }

    #[test]
    fn skips_only_one_leading_bos() {
        let tokens = [7, 7, 11, 7];
        assert_eq!(policy(Some(7)).prepare_inputs(&tokens), &tokens[1..]);
    }

    #[test]
    fn preserves_input_without_configured_bos() {
        let tokens = [0, 7, 11];
        assert_eq!(policy(None).prepare_inputs(&tokens), &tokens);
    }

    #[test]
    fn preserves_non_leading_bos() {
        let tokens = [11, 7, 13];
        assert_eq!(policy(Some(7)).prepare_inputs(&tokens), &tokens);
    }

    #[test]
    fn empty_and_bos_only_inputs_yield_empty_slices() {
        let policy = policy(Some(7));
        assert!(policy.prepare_inputs(&[]).is_empty());
        assert!(policy.prepare_inputs(&[7]).is_empty());
    }

    #[test]
    fn both_schemes_require_more_than_context_width_tokens_after_bos_removal() {
        for seeding_scheme in [
            TransformersSeedingScheme::LeftHash,
            TransformersSeedingScheme::SelfHash,
        ] {
            let policy = TransformersContextPolicy {
                context_width: 3,
                seeding_scheme,
                ..policy(Some(7))
            };
            let tokens = policy.prepare_inputs(&[7, 10, 20, 30]);
            assert_eq!(policy.windows(tokens).next(), None);
        }
    }

    #[test]
    fn minimum_valid_input_keeps_both_selfhash_windows() {
        let policy = TransformersContextPolicy {
            context_width: 3,
            seeding_scheme: TransformersSeedingScheme::SelfHash,
            ..policy(Some(7))
        };
        let tokens = policy.prepare_inputs(&[7, 10, 20, 30, 40]);
        let windows: Vec<_> = policy.windows(tokens).collect();
        assert_eq!(windows, [[10, 20, 30], [20, 30, 40]]);
    }

    #[test]
    fn lefthash_windows_append_the_target_to_the_context() {
        let policy = TransformersContextPolicy {
            context_width: 2,
            ..policy(None)
        };
        let tokens = [10, 20, 30, 40, 50];
        let windows: Vec<_> = policy.windows(&tokens).collect();
        assert_eq!(windows, [&tokens[..3], &tokens[1..4], &tokens[2..]]);
    }

    #[test]
    fn selfhash_windows_include_the_target_in_the_context_width() {
        let policy = TransformersContextPolicy {
            context_width: 2,
            seeding_scheme: TransformersSeedingScheme::SelfHash,
            ..policy(None)
        };
        let tokens = [10, 20, 30, 40, 50];
        let windows: Vec<_> = policy.windows(&tokens).collect();
        assert_eq!(
            windows,
            [&tokens[..2], &tokens[1..3], &tokens[2..4], &tokens[3..]]
        );
    }

    #[test]
    fn selfhash_width_one_preserves_repeated_targets_by_default() {
        let policy = TransformersContextPolicy {
            seeding_scheme: TransformersSeedingScheme::SelfHash,
            ..policy(None)
        };
        let windows: Vec<_> = policy.windows(&[7, 7, 11]).collect();
        assert_eq!(windows, [[7], [7], [11]]);
    }

    #[test]
    fn lefthash_keeps_repeated_windows_by_default() {
        let policy = policy(None);
        let windows: Vec<_> = policy.windows(&[10, 20, 10, 20]).collect();
        assert_eq!(windows, [[10, 20], [20, 10], [10, 20]]);
    }

    #[test]
    fn lefthash_deduplicates_complete_windows_in_first_seen_order() {
        let policy = TransformersContextPolicy {
            ignore_repeated_ngrams: true,
            ..policy(None)
        };
        let tokens = [10, 20, 10, 20, 10, 30, 20];
        let windows: Vec<_> = policy.windows(&tokens).collect();
        assert_eq!(windows, [[10, 20], [20, 10], [10, 30], [30, 20]]);
    }

    #[test]
    fn selfhash_deduplicates_only_within_each_input() {
        let policy = TransformersContextPolicy {
            seeding_scheme: TransformersSeedingScheme::SelfHash,
            ignore_repeated_ngrams: true,
            ..policy(None)
        };
        let first: Vec<_> = policy.windows(&[7, 11, 7]).collect();
        let second: Vec<_> = policy.windows(&[11, 7, 11]).collect();
        assert_eq!(first, [[7], [11]]);
        assert_eq!(second, [[11], [7]]);
    }
}
