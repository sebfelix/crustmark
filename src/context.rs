use crate::ConfigError;

pub(crate) enum ContextPolicy {
    Vllm {
        context_width: usize,
        deduplicate_contexts: bool,
    },
}

impl ContextPolicy {
    pub(crate) fn prepare_inputs(&self, token_ids: &[u32]) -> PreparedInputs {
        match self {
            Self::Vllm {
                context_width,
                deduplicate_contexts,
            } => {
                let mut tokens = vec![-1_i64; *context_width];
                tokens.extend(token_ids.iter().copied().map(i64::from));

                PreparedInputs {
                    tokens,
                    context_width: *context_width,
                    deduplicate_contexts: *deduplicate_contexts,
                }
            }
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        match self {
            Self::Vllm { context_width, .. } => {
                if *context_width == 0 {
                    return Err(ConfigError::InvalidContextWidth);
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct PreparedInputs {
    tokens: Vec<i64>,
    context_width: usize,
    deduplicate_contexts: bool,
}

impl PreparedInputs {
    pub(crate) fn iter(&self) -> impl Iterator<Item = (usize, &[i64], u32)> {
        let mut seen_contexts = std::collections::HashSet::new();
        self.tokens
            .windows(self.context_width + 1)
            .enumerate()
            .filter_map(move |(position, window)| {
                let (&token, context) = window.split_last().unwrap();
                if self.deduplicate_contexts && !seen_contexts.insert(context) {
                    return None;
                };
                Some((position, context, token as u32))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_context_is_scored_once() {
        let policy = ContextPolicy::Vllm {
            context_width: 2,
            deduplicate_contexts: true,
        };
        let inputs = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);
        let mut selected = inputs.iter();

        assert_eq!(selected.next(), Some((0, &[-1, -1][..], 7)));
        assert_eq!(selected.next(), Some((1, &[-1, 7][..], 11)));
        assert_eq!(selected.next(), Some((2, &[7, 11][..], 13)));
        assert_eq!(selected.next(), Some((3, &[11, 13][..], 7)));
        assert_eq!(selected.next(), Some((4, &[13, 7][..], 11)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn repeated_context_is_scored_multiple_times() {
        let policy = ContextPolicy::Vllm {
            context_width: 2,
            deduplicate_contexts: false,
        };
        let inputs = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);
        let mut selected = inputs.iter();

        assert_eq!(selected.nth(5), Some((5, &[7, 11][..], 17)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn skipped_tokens_still_advance_the_context() {
        let policy = ContextPolicy::Vllm {
            context_width: 1,
            deduplicate_contexts: true,
        };
        let inputs = policy.prepare_inputs(&[7, 7, 11, 13]);
        let mut selected = inputs.iter();

        assert_eq!(selected.next(), Some((0, &[-1][..], 7)));
        assert_eq!(selected.next(), Some((1, &[7][..], 7)));
        assert_eq!(selected.next(), Some((3, &[11][..], 13)));
        assert_eq!(selected.next(), None);
    }
}
