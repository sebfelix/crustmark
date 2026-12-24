"""Crustmark token detection for vLLM and SGLang."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from ._crustmark import Config as _Config
from ._crustmark import WatermarkDetector as _Detector

__all__ = ["Detection", "SglangProfile", "VllmProfile", "WatermarkDetector"]


def _key(value: int) -> str:
    if type(value) is not int:
        raise TypeError("Expected an integer key")
    if not 0 <= value < 2**64:
        raise OverflowError("Key must fit in an unsigned 64-bit integer")
    return str(value)


def _size(name: str, value: int) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an integer")
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True, slots=True)
class Detection:
    """Scores for one completion and the decision at the configured threshold."""

    num_scored_tokens: int
    score: float
    p_value: float
    is_watermarked: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class VllmProfile:
    """Supply the master key and, for dual-key Gumbel, alpha."""

    release: str
    algorithm: Literal["gumbel", "dual_key_gumbel"]
    key: int = field(repr=False)
    context_width: int
    deduplicate_contexts: bool
    threshold: float
    alpha: float | None = None

    def _config(self) -> _Config:
        return _Config(
            engine="vllm",
            release=self.release,
            algorithm=self.algorithm,
            key=_key(self.key),
            context=_size("context_width", self.context_width),
            threshold=self.threshold,
            deduplicate=self.deduplicate_contexts,
            alpha=self.alpha,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class SglangProfile:
    """For dual-key Gumbel, mixing_probability controls selection of key A."""

    release: str
    algorithm: Literal["gumbel", "dual_key_gumbel"]
    key: int = field(repr=False)
    context_window: int
    max_contexts: int
    threshold: float
    key_b: int | None = field(default=None, repr=False)
    mixing_probability: float | None = None

    def _config(self) -> _Config:
        return _Config(
            engine="sglang",
            release=self.release,
            algorithm=self.algorithm,
            key=_key(self.key),
            context=_size("context_window", self.context_window),
            threshold=self.threshold,
            max_contexts=_size("max_contexts", self.max_contexts),
            key_b=None if self.key_b is None else _key(self.key_b),
            mixing_probability=self.mixing_probability,
        )


class WatermarkDetector:
    """Build once and reuse for independent completions."""

    def __init__(self, profile: VllmProfile | SglangProfile) -> None:
        if not isinstance(profile, (VllmProfile, SglangProfile)):
            raise TypeError("Expected VllmProfile or SglangProfile")
        config = profile._config()
        try:
            self._detector = _Detector.new(config)
        except RuntimeError as err:
            # Alef maps Result<Self, String> errors to RuntimeError.
            raise ValueError(str(err)) from err

    def detect(
        self, token_ids: Sequence[int], *, prompt_token_ids: Sequence[int] | None = None
    ) -> Detection:
        """Score completion IDs. Only SGLang uses the optional initial context."""
        prompt = () if prompt_token_ids is None else prompt_token_ids
        # Alef annotates Vec<u32> as list[int]. PyO3 also accepts tuples and
        # other sequences, so avoid copying both into intermediate lists.
        result = self._detector.detect(cast(list[int], token_ids), cast(list[int], prompt))
        return Detection(
            num_scored_tokens=result.num_scored_tokens,
            score=result.score,
            p_value=result.p_value,
            is_watermarked=result.is_watermarked,
        )
