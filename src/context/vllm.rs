use crate::{ConfigError, ConfigParameter};

pub(crate) struct VllmContextPolicy {
    pub(crate) context_width: usize,
    pub(crate) deduplicate_contexts: bool,
}

impl VllmContextPolicy {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        ConfigParameter::ContextWidth.validate_positive(self.context_width)
    }

    pub(crate) fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<i64> {
        let mut tokens = vec![-1_i64; self.context_width];
        tokens.extend(token_ids.iter().copied().map(i64::from));
        tokens
    }

    pub(crate) fn windows<'a>(
        &self,
        tokens: &'a [i64],
    ) -> impl Iterator<Item = (usize, &'a [i64], i64)> {
        context_windows(tokens, self.context_width, self.deduplicate_contexts)
    }
}

fn context_windows<T>(
    tokens: &[T],
    context_width: usize,
    deduplicate_contexts: bool,
) -> impl Iterator<Item = (usize, &[T], T)>
where
    T: Copy + Eq + std::hash::Hash,
{
    let mut seen_contexts = std::collections::HashSet::new();
    tokens
        .windows(context_width + 1)
        .enumerate()
        .filter_map(move |(position, window)| {
            let (&token, context) = window.split_last().unwrap();
            if deduplicate_contexts && !seen_contexts.insert(context) {
                return None;
            }
            Some((position, context, token))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_context_is_scored_once() {
        let policy = VllmContextPolicy {
            context_width: 2,
            deduplicate_contexts: true,
        };
        let tokens = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);
        let mut selected = policy.windows(&tokens);

        assert_eq!(selected.next(), Some((0, &[-1, -1][..], 7)));
        assert_eq!(selected.next(), Some((1, &[-1, 7][..], 11)));
        assert_eq!(selected.next(), Some((2, &[7, 11][..], 13)));
        assert_eq!(selected.next(), Some((3, &[11, 13][..], 7)));
        assert_eq!(selected.next(), Some((4, &[13, 7][..], 11)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn repeated_context_is_scored_multiple_times() {
        let policy = VllmContextPolicy {
            context_width: 2,
            deduplicate_contexts: false,
        };
        let tokens = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);
        let mut selected = policy.windows(&tokens);

        assert_eq!(selected.nth(5), Some((5, &[7, 11][..], 17)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn skipped_tokens_still_advance_the_context() {
        let policy = VllmContextPolicy {
            context_width: 1,
            deduplicate_contexts: true,
        };
        let tokens = policy.prepare_inputs(&[7, 7, 11, 13]);
        let mut selected = policy.windows(&tokens);

        assert_eq!(selected.next(), Some((0, &[-1][..], 7)));
        assert_eq!(selected.next(), Some((1, &[7][..], 7)));
        assert_eq!(selected.next(), Some((3, &[11][..], 13)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn vllm_context_policy_requires_valid_bounds() {
        let vllm = VllmContextPolicy {
            context_width: 0,
            deduplicate_contexts: true,
        };
        assert_eq!(
            vllm.validate(),
            Err(ConfigError::Zero {
                parameter: ConfigParameter::ContextWidth
            })
        );
    }
}
