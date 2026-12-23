use crate::ConfigError;

pub(crate) enum ContextPolicy {
    Vllm {
        context_width: usize,
        deduplicate_contexts: bool,
    },
    Sglang {
        context_window: usize,
        max_contexts: usize,
    },
}

impl ContextPolicy {
    pub(crate) fn prepare_inputs<'a>(&self, token_ids: &'a [u32]) -> PreparedInputs<'a> {
        match self {
            Self::Vllm {
                context_width,
                deduplicate_contexts,
            } => {
                let mut tokens = vec![-1_i64; *context_width];
                tokens.extend(token_ids.iter().copied().map(i64::from));

                PreparedInputs::Vllm {
                    tokens,
                    context_width: *context_width,
                    deduplicate_contexts: *deduplicate_contexts,
                }
            }
            Self::Sglang {
                context_window,
                max_contexts,
            } => PreparedInputs::Sglang {
                tokens: token_ids,
                context_window: *context_window,
                max_contexts: *max_contexts,
            },
        }
    }

    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        match self {
            Self::Vllm { context_width, .. } => {
                if *context_width == 0 {
                    return Err(ConfigError::InvalidContextWidth);
                }
            }
            Self::Sglang {
                context_window,
                max_contexts,
            } => {
                if !(1..=64).contains(context_window) {
                    return Err(ConfigError::InvalidContextWindow);
                }
                if !(1..=4096).contains(max_contexts) {
                    return Err(ConfigError::InvalidMaxContexts);
                }
            }
        }
        Ok(())
    }
}

pub(crate) enum PreparedInputs<'a> {
    Vllm {
        tokens: Vec<i64>,
        context_width: usize,
        deduplicate_contexts: bool,
    },
    Sglang {
        tokens: &'a [u32],
        context_window: usize,
        max_contexts: usize,
    },
}

pub(crate) fn context_windows<T>(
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
        let policy = ContextPolicy::Vllm {
            context_width: 2,
            deduplicate_contexts: true,
        };
        let inputs = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);
        let PreparedInputs::Vllm {
            tokens,
            context_width,
            deduplicate_contexts,
        } = inputs
        else {
            panic!("expected vLLM inputs")
        };
        let mut selected = context_windows(&tokens, context_width, deduplicate_contexts);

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
        let PreparedInputs::Vllm {
            tokens,
            context_width,
            deduplicate_contexts,
        } = inputs
        else {
            panic!("expected vLLM inputs")
        };
        let mut selected = context_windows(&tokens, context_width, deduplicate_contexts);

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
        let PreparedInputs::Vllm {
            tokens,
            context_width,
            deduplicate_contexts,
        } = inputs
        else {
            panic!("expected vLLM inputs")
        };
        let mut selected = context_windows(&tokens, context_width, deduplicate_contexts);

        assert_eq!(selected.next(), Some((0, &[-1][..], 7)));
        assert_eq!(selected.next(), Some((1, &[7][..], 7)));
        assert_eq!(selected.next(), Some((3, &[11][..], 13)));
        assert_eq!(selected.next(), None);
    }
}
