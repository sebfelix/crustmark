use std::borrow::Cow;
use std::collections::HashMap;

use crate::{ConfigError, ConfigParameter, TensorRtLlmDeduplication};

pub(crate) struct TensorRtLlmContextPolicy {
    pub(crate) context_width: usize,
    pub(crate) deduplicate_contexts: TensorRtLlmDeduplication,
    pub(crate) deduplicate_contexts_max_history: Option<usize>,
}

impl TensorRtLlmContextPolicy {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        ConfigParameter::ContextWidth.validate_range(self.context_width, 1, 64)?;
        if let Some(history) = self.deduplicate_contexts_max_history {
            ConfigParameter::DeduplicateContextsMaxHistory.validate_positive(history)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_inputs<'a>(
        &self,
        token_ids: &'a [u32],
        prompt_token_ids: Option<&[u32]>,
    ) -> (Cow<'a, [u32]>, usize) {
        let Some(prompt) = prompt_token_ids else {
            return (Cow::Borrowed(token_ids), self.context_width);
        };
        let prompt_len = prompt.len().min(self.context_width);
        let mut tokens = Vec::with_capacity(self.context_width + token_ids.len());
        tokens.resize(self.context_width - prompt_len, u32::MAX);
        tokens.extend_from_slice(&prompt[prompt.len() - prompt_len..]);
        tokens.extend_from_slice(token_ids);
        (Cow::Owned(tokens), 0)
    }

    fn prompt_windows<'a>(&self, prompt: &'a [u32]) -> impl ExactSizeIterator<Item = &'a [u32]> {
        // Keep enough leading tokens to form the oldest context still in scope.
        let start = match self.deduplicate_contexts_max_history {
            Some(limit) => prompt
                .len()
                .saturating_sub(limit.saturating_add(self.context_width)),
            None => 0,
        };
        prompt[start..].windows(self.context_width + 1)
    }

    pub(crate) fn windows<'a>(
        &self,
        tokens: &'a [u32],
        first_position: usize,
        prompt_token_ids: Option<&'a [u32]>,
    ) -> impl Iterator<Item = (usize, &'a [u32], u32)> {
        let mut last_seen = HashMap::new();
        let mut offset = 0;

        // initialize prompt history once
        if self.deduplicate_contexts == TensorRtLlmDeduplication::All
            && let Some(prompt) = prompt_token_ids
        {
            let windows = self.prompt_windows(prompt);
            offset = windows.len();

            for (position, window) in windows.enumerate() {
                let (_, context) = window.split_last().unwrap();
                last_seen.insert(context, position);
            }
        }

        // process completion
        tokens
            .windows(self.context_width + 1)
            .enumerate()
            .filter_map(move |(position, window)| {
                let (&token, context) = window.split_last().unwrap();
                let history_position = offset + position;
                if self.deduplicate_contexts != TensorRtLlmDeduplication::None
                    && let Some(previous) = last_seen.insert(context, history_position)
                    && self
                        .deduplicate_contexts_max_history
                        .is_none_or(|limit| history_position - previous <= limit)
                {
                    return None;
                }
                if self.deduplicate_contexts == TensorRtLlmDeduplication::All
                    && first_position + position < self.context_width
                {
                    return None;
                }
                Some((first_position + position, context, token))
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::from_value;

    #[test]
    fn scored_counts_match_tensorrt_llm() {
        for (json, count) in [
            (
                include_str!("../../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel.json"),
                22,
            ),
            (
                include_str!(
                    "../../tests/fixtures/tokens/tensorrt_llm/1.4.0rc7/gumbel_dual_key.json"
                ),
                32,
            ),
        ] {
            let fixture: serde_json::Value = serde_json::from_str(json).unwrap();
            let cases = fixture["references"].as_array().unwrap();
            assert_eq!(cases.len(), count);
            for case in cases {
                let input = &case["in"];
                let policy = TensorRtLlmContextPolicy {
                    context_width: from_value(input["context_width"].clone()).unwrap(),
                    deduplicate_contexts: input["deduplicate_contexts"]
                        .as_str()
                        .unwrap()
                        .parse()
                        .unwrap(),
                    deduplicate_contexts_max_history: from_value(
                        input["deduplicate_contexts_max_history"].clone(),
                    )
                    .unwrap(),
                };
                policy.validate().unwrap();
                let ids: Vec<u32> = from_value(input["token_ids"].clone()).unwrap();
                let prompt: Option<Vec<u32>> =
                    from_value(input["prompt_token_ids"].clone()).unwrap();
                let (tokens, first) = policy.prepare_inputs(&ids, prompt.as_deref());
                let scored = policy.windows(&tokens, first, prompt.as_deref()).count();
                assert_eq!(
                    scored as u64,
                    case["out"]["num_scored"].as_u64().unwrap(),
                    "{} / {}",
                    fixture["algorithm"],
                    case["name"]
                );
            }
        }
    }

    #[test]
    fn windows_preserve_completion_positions_with_and_without_padding() {
        let policy = TensorRtLlmContextPolicy {
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::None,
            deduplicate_contexts_max_history: None,
        };
        let ids = [7, 11, 13];
        let (tokens, first) = policy.prepare_inputs(&ids, None);
        assert!(matches!(tokens, Cow::Borrowed(_)));
        assert_eq!(
            policy.windows(&tokens, first, None).collect::<Vec<_>>(),
            [(2, &[7, 11][..], 13)]
        );

        for (prompt, prefix) in [
            (&[][..], [u32::MAX, u32::MAX]),
            (&[8], [u32::MAX, 8]),
            (&[8, 9], [8, 9]),
            (&[6, 8, 9], [8, 9]),
        ] {
            let (tokens, first) = policy.prepare_inputs(&ids, Some(prompt));
            let windows = policy
                .windows(&tokens, first, Some(prompt))
                .collect::<Vec<_>>();
            assert_eq!(
                windows,
                [
                    (0, &prefix[..], 7),
                    (1, &[prefix[1], 7], 11),
                    (2, &[7, 11], 13),
                ],
                "prompt {prompt:?}"
            );
        }
    }

    #[test]
    fn all_records_contexts_even_when_initial_positions_are_skipped() {
        let policy = TensorRtLlmContextPolicy {
            context_width: 2,
            deduplicate_contexts: TensorRtLlmDeduplication::All,
            deduplicate_contexts_max_history: None,
        };
        let prompt = Some(&[7, 11][..]);
        let (tokens, first) = policy.prepare_inputs(&[7, 11, 13, 17], prompt);
        // Position 0 is skipped, but its context [7, 11] masks position 2.
        assert_eq!(
            policy.windows(&tokens, first, prompt).collect::<Vec<_>>(),
            [(3, &[11, 13][..], 17)]
        );
    }

    #[test]
    fn prompt_history_only_visits_the_retained_suffix() {
        let prompt: Vec<u32> = (0..100_000).collect();
        let mut policy = TensorRtLlmContextPolicy {
            context_width: 4,
            deduplicate_contexts: TensorRtLlmDeduplication::All,
            deduplicate_contexts_max_history: Some(8192),
        };
        let mut windows = policy.prompt_windows(&prompt);
        assert_eq!(windows.len(), 8192);
        assert_eq!(windows.next(), Some(&prompt[91_804..91_809]));
        assert_eq!(windows.last(), Some(&prompt[99_995..]));
        assert_eq!(policy.prompt_windows(&prompt[..4]).len(), 0);

        for limit in [None, Some(usize::MAX)] {
            policy.deduplicate_contexts_max_history = limit;
            assert_eq!(policy.prompt_windows(&prompt).len(), 99_996);
        }
    }

    #[test]
    fn repeated_prompt_contexts_still_advance_history() {
        let prompt = Some(&[1, 1, 1, 2][..]);
        // Context [1] last occurred two positions before completion position 1.
        for (limit, expected) in [(1, &[1, 2][..]), (2, &[2][..])] {
            let policy = TensorRtLlmContextPolicy {
                context_width: 1,
                deduplicate_contexts: TensorRtLlmDeduplication::All,
                deduplicate_contexts_max_history: Some(limit),
            };
            let (tokens, first) = policy.prepare_inputs(&[1, 3, 4], prompt);
            let positions = policy
                .windows(&tokens, first, prompt)
                .map(|(position, _, _)| position)
                .collect::<Vec<_>>();
            assert_eq!(positions, expected, "history limit {limit}");
        }
    }

    fn validate(width: usize, history: Option<usize>) -> Result<(), ConfigError> {
        TensorRtLlmContextPolicy {
            context_width: width,
            deduplicate_contexts: TensorRtLlmDeduplication::SingleTurn,
            deduplicate_contexts_max_history: history,
        }
        .validate()
    }

    #[test]
    fn context_width_is_bounded() {
        for width in [0, 65] {
            assert_eq!(
                validate(width, None),
                Err(ConfigError::OutOfRange {
                    parameter: ConfigParameter::ContextWidth,
                    min: 1,
                    max: 64,
                })
            );
        }
        assert_eq!(validate(1, None), Ok(()));
        assert_eq!(validate(64, None), Ok(()));
    }

    #[test]
    fn history_is_unbounded_or_positive() {
        assert_eq!(validate(4, None), Ok(()));
        assert_eq!(validate(4, Some(1)), Ok(()));
        assert_eq!(
            validate(4, Some(0)),
            Err(ConfigError::Zero {
                parameter: ConfigParameter::DeduplicateContextsMaxHistory,
            })
        );
    }
}
