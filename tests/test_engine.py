from __future__ import annotations

import logging

import pytest

from transcripcion_local import (
    CudaUnavailableError,
    EngineConfig,
    ModelLoadError,
    Segment,
    TranscriptionError,
    Word,
    load_engine,
)
from transcripcion_local.engine import compute_type_for, engine_versions, resolve_device


def test_auto_uses_gpu_when_ctranslate2_sees_it(backend) -> None:
    engine = load_engine(EngineConfig(device="auto"))
    assert engine.device == "cuda"
    assert backend.model_kwargs["device"] == "cuda"
    assert backend.model_kwargs["compute_type"] == "int8"
    assert backend.model_kwargs["model"] == "large-v3-turbo"


def test_auto_without_gpu_falls_back_to_cpu_with_warning(backend, caplog) -> None:
    backend.gpu_count = 0
    with caplog.at_level(logging.WARNING):
        engine = load_engine(EngineConfig(device="auto", compute_type="int8_float16"))
    assert engine.device == "cpu"
    assert engine.compute_type == "int8"
    assert "CPU" in caplog.text


def test_cuda_without_gpu_raises(backend) -> None:
    backend.gpu_count = 0
    with pytest.raises(CudaUnavailableError):
        load_engine(EngineConfig(device="cuda"))


def test_missing_gpu_index_is_unavailable() -> None:
    with pytest.raises(CudaUnavailableError):
        resolve_device(EngineConfig(device="cuda", device_index=1), gpu_count=1)
    assert resolve_device(EngineConfig(device="cuda", device_index=1), gpu_count=2) == "cuda"


def test_cpu_never_asks_ctranslate2(backend) -> None:
    backend.gpu_count = 99
    engine = load_engine(EngineConfig(device="cpu"))
    assert engine.device == "cpu"


def test_device_index_and_local_files_reach_the_model(backend) -> None:
    backend.gpu_count = 2
    load_engine(EngineConfig(device="cuda", device_index=1, local_files_only=True))
    assert backend.model_kwargs["device_index"] == 1
    assert backend.model_kwargs["local_files_only"] is True


@pytest.mark.parametrize("error", [RuntimeError("cuBLAS"), OSError("sin cache"), ValueError("x")])
def test_load_failure_becomes_model_load_error(backend, error) -> None:
    backend.load_error = error
    with pytest.raises(ModelLoadError) as info:
        load_engine(EngineConfig(device="cpu"))
    assert info.value.__cause__ is error


def test_transcribe_returns_segments_with_words(backend) -> None:
    progress: list[float] = []
    engine = load_engine()
    segments = engine.transcribe(
        [0.0], language="es", words=True, hotwords="IvyBells", on_progress=progress.append
    )
    assert segments[0] == Segment(0.0, 1.5, "hola mundo", (Word(0.0, 0.6, " hola", 0.9),), -0.2)
    assert segments[1].words == ()
    assert progress == [1.5, 3.0]
    assert backend.transcribe_kwargs["word_timestamps"] is True
    assert backend.transcribe_kwargs["hotwords"] == "IvyBells"
    assert backend.transcribe_kwargs["beam_size"] == 1


def test_transcribe_failure_is_a_transcription_error(backend) -> None:
    backend.transcribe_error = RuntimeError("Library libcublas.so.12 is not found")
    engine = load_engine()
    with pytest.raises(TranscriptionError, match="libcublas"):
        engine.transcribe([0.0], language="es")


def test_compute_type_only_changes_on_cpu() -> None:
    assert compute_type_for("cpu", "float16") == "int8"
    assert compute_type_for("cuda", "float16") == "float16"
    assert compute_type_for("cpu", "int8") == "int8"


def test_engine_versions_lists_every_package() -> None:
    versions = engine_versions()
    assert set(versions) >= {"faster-whisper", "ctranslate2", "nvidia-cudnn-cu12"}
    assert all(isinstance(value, str) and value for value in versions.values())


@pytest.mark.parametrize("kwargs", [{"device": "gpu"}, {"device_index": -1}, {"model": "  "}])
def test_config_rejects_invalid_values(kwargs) -> None:
    with pytest.raises(ValueError):
        EngineConfig(**kwargs)
