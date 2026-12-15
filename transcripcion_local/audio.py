"""Lectura de audio en el formato que espera Whisper: float32 mono a 16 kHz."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from transcripcion_local.errors import AudioError

SAMPLE_RATE = 16000
_WAV_FORMAT = (SAMPLE_RATE, 1, 2)


def load_audio(path: Path) -> np.ndarray:
    """
    Lee un WAV PCM de 16 bits, mono y 16 kHz como float32 en [-1, 1].

    No usa faster_whisper.decode_audio: con PyAV 19 falla (metadata_errors). Para otro
    formato, convertirlo antes, por ejemplo:
    ffmpeg -i entrada -ac 1 -ar 16000 -c:a pcm_s16le salida.wav
    """
    try:
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != _WAV_FORMAT:
                raise AudioError(f"{path.name}: se espera WAV PCM de 16 bits, mono y 16 kHz")
            frames = wav.readframes(wav.getnframes())
    except (OSError, EOFError, wave.Error) as exc:
        raise AudioError(f"{path.name}: no se pudo leer como WAV ({exc})") from exc
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
