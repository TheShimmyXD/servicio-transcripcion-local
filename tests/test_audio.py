from __future__ import annotations

import wave
from pathlib import Path

import av
import numpy as np
import pytest

from transcripcion_local import SAMPLE_RATE, AudioError, audio_seconds, load_audio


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


def test_converts_stereo_44k_to_mono_16k(tmp_path: Path) -> None:
    # Un segundo de estereo a 44.1 kHz, como sale de muchas grabadoras.
    tone = (8000 * np.sin(np.linspace(0, 2 * np.pi * 440, 44100))).astype(np.int16)
    stereo = np.column_stack([tone, tone]).ravel()
    audio = load_audio(_write_wav(tmp_path / "44k.wav", stereo, rate=44100, channels=2))
    assert audio.dtype == np.float32
    assert audio_seconds(audio) == pytest.approx(1.0, abs=0.02)
    assert 0.1 < np.abs(audio).max() < 0.5


def _write_compressed(path: Path, codec: str, seconds: float = 1.0, rate: int = 44100) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    tone = (8000 * np.sin(2 * np.pi * 440 * t)).astype(np.int16)
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=rate, layout="stereo")
        frame = av.AudioFrame.from_ndarray(
            np.stack([tone, tone]).T.reshape(1, -1), format="s16", layout="stereo"
        )
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


@pytest.mark.parametrize("name", ["reunion.m4a", "reunion.mp4"])
def test_reads_compressed_formats_without_ffmpeg(tmp_path: Path, name: str) -> None:
    audio = load_audio(_write_compressed(tmp_path / name, "aac"))
    assert audio.dtype == np.float32
    assert audio_seconds(audio) == pytest.approx(1.0, abs=0.1)
    assert np.abs(audio).max() > 0.1


def test_missing_or_broken_file_is_audio_error(tmp_path: Path) -> None:
    with pytest.raises(AudioError):
        load_audio(tmp_path / "no_existe.wav")
    broken = tmp_path / "roto.wav"
    broken.write_bytes(b"no es un wav")
    with pytest.raises(AudioError):
        load_audio(broken)


def test_empty_wav_is_audio_error(tmp_path: Path) -> None:
    with pytest.raises(AudioError):
        load_audio(_write_wav(tmp_path / "vacio.wav", np.zeros(0)))
