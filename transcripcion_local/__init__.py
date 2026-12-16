"""
transcripcion_local: transcripcion de voz local con faster-whisper, en GPU NVIDIA o CPU.

    from transcripcion_local import EngineConfig, load_engine, load_audio

    engine = load_engine(EngineConfig(device="auto"))
    segments = engine.transcribe(load_audio(path), language="es", words=True)
"""

from __future__ import annotations

from transcripcion_local.audio import SAMPLE_RATE, audio_seconds, load_audio
from transcripcion_local.config import EngineConfig
from transcripcion_local.cuda import prepare_cuda_libraries
from transcripcion_local.engine import Engine, cuda_device_count, engine_versions, load_engine
from transcripcion_local.errors import (
    AudioError,
    CudaUnavailableError,
    ModelLoadError,
    TranscriptionError,
)
from transcripcion_local.gpu import VramSampler, gpu_identity, has_nvidia_smi, memory_used_mib
from transcripcion_local.results import Segment, Word

__version__ = "0.2.2"

__all__ = [
    "SAMPLE_RATE",
    "AudioError",
    "CudaUnavailableError",
    "Engine",
    "EngineConfig",
    "ModelLoadError",
    "Segment",
    "TranscriptionError",
    "VramSampler",
    "Word",
    "__version__",
    "audio_seconds",
    "cuda_device_count",
    "engine_versions",
    "gpu_identity",
    "has_nvidia_smi",
    "load_audio",
    "load_engine",
    "memory_used_mib",
    "prepare_cuda_libraries",
]
