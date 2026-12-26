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
}

#[cfg(test)]
mod tests {
    use super::*;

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
