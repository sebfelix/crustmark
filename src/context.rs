use std::borrow::Cow;

use crate::ConfigError;

pub(crate) struct VllmContextPolicy {
    pub(crate) context_width: usize,
    pub(crate) deduplicate_contexts: bool,
}

impl VllmContextPolicy {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if self.context_width == 0 {
            return Err(ConfigError::InvalidContextWidth);
        }
        Ok(())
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

pub(crate) struct SglangGumbelContextPolicy {
    pub(crate) context_window: usize,
    pub(crate) max_contexts: usize,
}

impl SglangGumbelContextPolicy {
    pub(crate) fn validate(&self) -> Result<(), ConfigError> {
        if !(1..=64).contains(&self.context_window) {
            return Err(ConfigError::InvalidContextWindow);
        }
        if !(1..=4096).contains(&self.max_contexts) {
            return Err(ConfigError::InvalidMaxContexts);
        }
        Ok(())
    }

    pub(crate) fn prepare_inputs<'a>(
        &self,
        token_ids: &'a [u32],
        prompt_token_ids: &[u32],
    ) -> (Cow<'a, [u32]>, usize) {
        if prompt_token_ids.is_empty() {
            return (Cow::Borrowed(token_ids), 0);
        }
        let prompt_len = prompt_token_ids.len().min(self.context_window);
        let mut tokens = Vec::with_capacity(prompt_len + token_ids.len());
        tokens.extend_from_slice(&prompt_token_ids[prompt_token_ids.len() - prompt_len..]);
        tokens.extend_from_slice(token_ids);
        (Cow::Owned(tokens), prompt_len)
    }

    pub(crate) fn windows<'a>(
        &self,
        tokens: &'a [u32],
        prompt_len: usize,
    ) -> impl Iterator<Item = (usize, &'a [u32], u32)> {
        let first = if prompt_len == 0 {
            self.context_window.min(tokens.len())
        } else {
            prompt_len
        };
        let mut seen_contexts = std::collections::HashSet::new();

        (first..tokens.len())
            .filter_map(move |position| {
                let start = position.saturating_sub(self.context_window);
                let context = &tokens[start..position];
                if !seen_contexts.insert(context) {
                    return None;
                }
                Some((position - prompt_len, context, tokens[position]))
            })
            .take(self.max_contexts)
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

    // SGLang v1.0.1, WatermarkDetector.detect_tokens: compare tokens and start.
    // https://github.com/sgl-project/sglang/blob/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang/srt/sampling/watermarking/gumbel/detector.py#L170-L171
    const SGLANG: SglangGumbelContextPolicy = SglangGumbelContextPolicy {
        context_window: 2,
        max_contexts: 4096,
    };

    #[test]
    fn sglang_borrows_completion_without_prompt() {
        for completion in [&[][..], &[1], &[1, 2], &[7, 11, 13, 7, 11, 17]] {
            let (tokens, start) = SGLANG.prepare_inputs(completion, &[]);
            assert_eq!(start, 0);
            assert!(matches!(tokens, Cow::Borrowed(slice) if std::ptr::eq(slice, completion)));
        }
    }

    #[test]
    fn sglang_keeps_only_the_prompt_suffix_without_padding() {
        let completion = [7, 11, 13, 7, 11, 17];
        let cases: &[(&[u32], &[u32], usize)] = &[
            (&[8], &[8, 7, 11, 13, 7, 11, 17], 1),
            (&[2, 3], &[2, 3, 7, 11, 13, 7, 11, 17], 2),
            (&[0, 1, 2, 3], &[2, 3, 7, 11, 13, 7, 11, 17], 2),
        ];
        for &(prompt, expected, expected_start) in cases {
            let (tokens, start) = SGLANG.prepare_inputs(&completion, prompt);
            assert_eq!(tokens.as_ref(), expected, "prompt={prompt:?}");
            assert_eq!(start, expected_start, "prompt={prompt:?}");
            assert!(matches!(tokens, Cow::Owned(_)));
        }
    }

    #[test]
    fn sglang_empty_completion_starts_after_prompt_suffix() {
        let (tokens, start) = SGLANG.prepare_inputs(&[], &[1, 2, 3]);
        assert_eq!(tokens.as_ref(), &[2, 3]);
        assert_eq!(start, tokens.len());
    }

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
    fn sglang_short_prompt_grows_until_window_is_full() {
        let policy = SglangGumbelContextPolicy {
            context_window: 3,
            max_contexts: 4096,
        };
        let (tokens, start) = policy.prepare_inputs(&[7, 11, 13, 17], &[8]);
        let mut selected = policy.windows(&tokens, start);
        assert_eq!(selected.next(), Some((0, &[8][..], 7)));
        assert_eq!(selected.next(), Some((1, &[8, 7][..], 11)));
        assert_eq!(selected.next(), Some((2, &[8, 7, 11][..], 13)));
        assert_eq!(selected.next(), Some((3, &[7, 11, 13][..], 17)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn sglang_long_prompt_preserves_completion_positions_after_duplicates() {
        let (tokens, start) = SGLANG.prepare_inputs(&[7, 11, 13, 17], &[8, 7, 11]);
        let mut selected = SGLANG.windows(&tokens, start);
        assert_eq!(selected.next(), Some((0, &[7, 11][..], 7)));
        assert_eq!(selected.next(), Some((1, &[11, 7][..], 11)));
        assert_eq!(selected.next(), Some((3, &[11, 13][..], 17)));
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn sglang_requires_a_full_window_without_prompt() {
        let policy = SglangGumbelContextPolicy {
            context_window: 2,
            max_contexts: 4096,
        };
        assert_eq!(policy.windows(&[7, 11], 0).next(), None);
        let mut selected = policy.windows(&[7, 11, 13], 0);
        let (position, context, token) = selected.next().unwrap();
        assert_eq!(position, 2);
        assert_eq!(context, &[7, 11]);
        assert_eq!(token, 13);
        assert_eq!(selected.next(), None);
    }

    #[test]
    fn sglang_limits_distinct_contexts() {
        let policy = SglangGumbelContextPolicy {
            context_window: 1,
            max_contexts: 2,
        };
        let tokens: Vec<_> = policy
            .windows(&[1, 1, 2, 3, 4], 0)
            .map(|(_, _, token)| token)
            .collect();
        assert_eq!(tokens, [1, 3]);
    }

    #[test]
    fn context_settings_require_valid_bounds() {
        let vllm = VllmContextPolicy {
            context_width: 0,
            deduplicate_contexts: true,
        };
        assert_eq!(vllm.validate(), Err(ConfigError::InvalidContextWidth));
        let check = |context_window, max_contexts| {
            SglangGumbelContextPolicy {
                context_window,
                max_contexts,
            }
            .validate()
        };
        assert_eq!(check(1, 1), Ok(()));
        assert_eq!(check(64, 4096), Ok(()));
        for width in [0, 65] {
            assert_eq!(check(width, 1), Err(ConfigError::InvalidContextWindow));
        }
        for limit in [0, 4097] {
            assert_eq!(check(1, limit), Err(ConfigError::InvalidMaxContexts));
        }
    }
}
