from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from transcripcion_local import SAMPLE_RATE, AudioError, load_audio


def _write_wav(path: Path, samples: np.ndarray, rate: int = SAMPLE_RATE, channels: int = 1) -> Path:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype(np.int16).tobytes())
    return path


def test_reads_mono_16k_as_float32(tmp_path: Path) -> None:
    samples = np.array([0, 16384, -32768, 32767], dtype=np.int16)
    audio = load_audio(_write_wav(tmp_path / "ok.wav", samples))
    assert audio.dtype == np.float32
    assert audio.tolist() == pytest.approx([0.0, 0.5, -1.0, 32767 / 32768])


def test_rejects_other_rate(tmp_path: Path) -> None:
    path = _write_wav(tmp_path / "44k.wav", np.zeros(10), rate=44100)
    with pytest.raises(AudioError, match="16 kHz"):
        load_audio(path)


def test_missing_or_broken_file_is_audio_error(tmp_path: Path) -> None:
    with pytest.raises(AudioError):
        load_audio(tmp_path / "no_existe.wav")
    broken = tmp_path / "roto.wav"
    broken.write_bytes(b"no es un wav")
    with pytest.raises(AudioError):
        load_audio(broken)
