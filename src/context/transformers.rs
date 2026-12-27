use crate::TransformersSeedingScheme;

/// Controls input preparation and n-gram selection for Transformers detection.
pub(crate) struct TransformersContextPolicy {
    /// Number of tokens used to derive the seed.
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
}
