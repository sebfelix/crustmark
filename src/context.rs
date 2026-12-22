use crate::ConfigError;

pub(crate) enum ContextPolicy {
    Vllm {
        context_width: usize,
        deduplicate_contexts: bool,
    },
}

impl ContextPolicy {
    pub(crate) fn prepare_inputs(&self, token_ids: &[u32]) -> Vec<(usize, Vec<i64>, u32)> {
        match self {
            Self::Vllm {
                context_width,
                deduplicate_contexts,
            } => {
                let mut prefix: Vec<i64> = vec![-1_i64; *context_width];
                let mut seen_contexts: std::collections::HashSet<Vec<i64>> =
                    std::collections::HashSet::<Vec<i64>>::new();
                let mut selected = Vec::new();

                for (position, &token_id) in token_ids.iter().enumerate() {
                    let context: Vec<i64> = prefix[prefix.len() - context_width..].to_vec();

                    if !deduplicate_contexts || seen_contexts.insert(context.clone()) {
                        selected.push((position, context, token_id));
                    }

                    prefix.push(i64::from(token_id));
                }

                selected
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_context_is_scored_once() {
        let policy = ContextPolicy::Vllm {
            context_width: 2,
            deduplicate_contexts: true,
        };
        let selected = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 5);
        assert_eq!(selected[0], (0, vec![-1, -1], 7));
        assert_eq!(selected[1], (1, vec![-1, 7], 11));
        assert_eq!(selected[2], (2, vec![7, 11], 13));
        assert_eq!(selected[3], (3, vec![11, 13], 7));
        assert_eq!(selected[4], (4, vec![13, 7], 11));
    }

    #[test]
    fn repeated_context_is_scored_multiple_times() {
        let policy = ContextPolicy::Vllm {
            context_width: 2,
            deduplicate_contexts: false,
        };
        let selected = policy.prepare_inputs(&[7, 11, 13, 7, 11, 17]);

        assert_eq!(selected.len(), 6);
        assert_eq!(selected[5], (5, vec![7, 11], 17));
    }

    #[test]
    fn skipped_tokens_still_advance_the_context() {
        let policy = ContextPolicy::Vllm {
            context_width: 1,
            deduplicate_contexts: true,
        };
        let selected = policy.prepare_inputs(&[7, 7, 11, 13]);
        assert_eq!(
            selected,
            vec![(0, vec![-1], 7), (1, vec![7], 7), (3, vec![11], 13)]
        );
    }
}
