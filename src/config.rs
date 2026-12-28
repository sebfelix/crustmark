/// A detector setting that failed validation.
///
/// The same parameter can have different bounds across engines.
/// Display uses snake_case, e.g. `context_width` or `num_keys`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display)]
#[strum(serialize_all = "snake_case")]
pub enum ConfigParameter {
    /// Detection p-value threshold.
    Threshold,
    /// Fixed context width, including the target for Transformers SelfHash.
    ContextWidth,
    /// Maximum number of preceding tokens in an SGLang Gumbel context.
    ContextWindow,
    /// Maximum number of distinct contexts to score.
    MaxContexts,
    /// Weight or selection probability of the second Gumbel key.
    Alpha,
    /// SGLang dual-key Gumbel mixing probability.
    MixingProbability,
    /// Number of SynthID keys.
    NumKeys,
    /// Length of a SynthID n-gram, including the current token.
    NgramLen,
    /// Number of recent context hashes retained by SynthID.
    ContextHistorySize,
    /// Number of preceding positions searched for duplicate contexts.
    DeduplicateContextsMaxHistory,
    /// Number of vocabulary entries permuted to select the greenlist.
    VocabSize,
    /// Expected fraction of green tokens under the unwatermarked model.
    GreenlistRatio,
    /// SM count times maximum resident threads per SM on the generating CUDA GPU.
    ThreadCapacity,
}

/// Invalid detector settings.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    /// A positive integer was required.
    #[error("{parameter} must be greater than zero.")]
    Zero {
        /// The setting that was zero.
        parameter: ConfigParameter,
    },
    /// An integer was outside the supported inclusive range.
    #[error("{parameter} must be between {min} and {max} inclusive.")]
    OutOfRange {
        /// The setting outside the range.
        parameter: ConfigParameter,
        /// Smallest permitted value.
        min: usize,
        /// Largest permitted value.
        max: usize,
    },
    /// A probability was NaN or outside the open interval (0, 1).
    #[error("{parameter} must be strictly between 0 and 1.")]
    InvalidOpenProbability {
        /// The setting that requires a probability strictly between zero and one.
        parameter: ConfigParameter,
    },
    /// A probability was NaN or outside the closed interval [0, 1].
    #[error("{parameter} must be between 0 and 1 inclusive.")]
    InvalidProbability {
        /// The setting that requires a probability.
        parameter: ConfigParameter,
    },
    /// The SynthID key list contained duplicates.
    #[error("SynthID key list must not contain duplicates.")]
    DuplicateSynthIdKeys,
}

impl ConfigParameter {
    pub(crate) fn validate_positive(self, value: usize) -> Result<(), ConfigError> {
        if value == 0 {
            return Err(ConfigError::Zero { parameter: self });
        }
        Ok(())
    }

    pub(crate) fn validate_range(
        self,
        value: usize,
        min: usize,
        max: usize,
    ) -> Result<(), ConfigError> {
        if !(min..=max).contains(&value) {
            return Err(ConfigError::OutOfRange {
                parameter: self,
                min,
                max,
            });
        }
        Ok(())
    }

    pub(crate) fn validate_open_probability(self, value: f64) -> Result<(), ConfigError> {
        if !(0.0 < value && value < 1.0) {
            return Err(ConfigError::InvalidOpenProbability { parameter: self });
        }
        Ok(())
    }

    pub(crate) fn validate_probability(self, value: f64) -> Result<(), ConfigError> {
        if !(0.0..=1.0).contains(&value) {
            return Err(ConfigError::InvalidProbability { parameter: self });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_intervals_differ_at_both_endpoints() {
        for value in [0.0, 1.0] {
            assert_eq!(ConfigParameter::Alpha.validate_probability(value), Ok(()));
            assert_eq!(
                ConfigParameter::Threshold.validate_open_probability(value),
                Err(ConfigError::InvalidOpenProbability {
                    parameter: ConfigParameter::Threshold
                })
            );
        }
        for value in [f64::NEG_INFINITY, -0.1, 1.1, f64::INFINITY, f64::NAN] {
            assert!(ConfigParameter::Alpha.validate_probability(value).is_err());
            assert!(
                ConfigParameter::Threshold
                    .validate_open_probability(value)
                    .is_err()
            );
        }
    }

    #[test]
    fn range_error_reports_field_and_bounds() {
        let error = ConfigParameter::NgramLen
            .validate_range(1, 2, 17)
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "ngram_len must be between 2 and 17 inclusive."
        );
    }
}
