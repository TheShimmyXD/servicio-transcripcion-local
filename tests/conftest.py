"""Motor falso: faster_whisper y ctranslate2 se sustituyen para probar sin GPU ni modelo."""

from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field

import pytest


@dataclass
class FakeWord:
    start: float
    end: float
    word: str
    probability: float


@dataclass
class FakeSegment:
    start: float
    end: float
    text: str
    avg_logprob: float = -0.2
    words: list[FakeWord] | None = None


@dataclass
class FakeBackend:
    """Lo que ve el codigo como faster_whisper y ctranslate2, con lo que recibio."""

    gpu_count: int = 1
    segments: list[FakeSegment] = field(default_factory=list)
    load_error: Exception | None = None
    transcribe_error: Exception | None = None
    model_kwargs: dict = field(default_factory=dict)
    transcribe_kwargs: dict = field(default_factory=dict)
    # Tokenizador del modelo (hf_tokenizer); None, como un backend que no lo expone.
    tokenizer: object | None = None


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    state = FakeBackend(
        segments=[
            FakeSegment(0.0, 1.5, "  hola mundo ", words=[FakeWord(0.0, 0.6, " hola", 0.9)]),
            FakeSegment(1.5, 3.0, "segundo tramo"),
        ]
    )

    class WhisperModel:
        def __init__(self, model: str, **kwargs: object) -> None:
            if state.load_error is not None:
                raise state.load_error
            state.model_kwargs = {"model": model, **kwargs}
            self.hf_tokenizer = state.tokenizer

        def transcribe(self, audio: object, **kwargs: object):
            state.transcribe_kwargs = dict(kwargs)
            if state.transcribe_error is not None:
                raise state.transcribe_error
            return (iter(state.segments), object())

    def get_cuda_device_count() -> int:
        return state.gpu_count

    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=WhisperModel)
    )
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        types.SimpleNamespace(get_cuda_device_count=get_cuda_device_count),
    )
    return state


class WordTokenizer:
    """Tokenizador falso: un token por palabra, con la firma de tokenizers.Tokenizer."""

    def encode(self, text: str, add_special_tokens: bool = True) -> types.SimpleNamespace:
        return types.SimpleNamespace(ids=text.split())
