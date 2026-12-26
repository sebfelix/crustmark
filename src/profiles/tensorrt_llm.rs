/// Which contexts TensorRT-LLM searches for repeated token sequences.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::Display, strum::EnumString)]
pub enum TensorRtLlmDeduplication {
    /// Score repeated contexts.
    #[strum(serialize = "none")]
    None,
    /// Search for repeated contexts within the current completion.
    #[strum(serialize = "single_turn")]
    SingleTurn,
    /// Also search the prompt and skip the first `context_width` completion tokens.
    #[strum(serialize = "all")]
    All,
}
