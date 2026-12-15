"""
Lectura de audio en el formato que espera Whisper: float32 mono a 16 kHz.

Decodifica con PyAV (lo instala faster-whisper y trae sus propias librerias de FFmpeg), asi
que no hace falta tener ffmpeg instalado: sirve en equipos donde no se pueden instalar
programas. Lee WAV, MP3, M4A, MP4, WEBM, OGG, FLAC y lo demas que entienda FFmpeg, con
cualquier frecuencia y numero de canales, y lo convierte a mono 16 kHz.
"""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

from transcripcion_local.errors import AudioError

SAMPLE_RATE = 16000
_INT16_SCALE = 32768.0
# Errores de PyAV al abrir o decodificar (FFmpegError) y de disco o datos (OSError, ValueError).
_DECODE_ERRORS = (av.FFmpegError, OSError, ValueError)


def load_audio(path: Path) -> np.ndarray:
    """
    Lee la primera pista de audio de un archivo como float32 mono a 16 kHz en [-1, 1].

    Toma la pista de audio de un video (MP4 de una grabacion de reunion, por ejemplo) y
    mezcla los canales a mono. No usa faster_whisper.decode_audio: con PyAV 19 falla
    (metadata_errors).
    """
    if not path.is_file():
        raise AudioError(f"{path.name}: el archivo no existe")
    try:
        chunks = _decode_mono_16k(path)
    except _DECODE_ERRORS as exc:
        raise AudioError(f"{path.name}: no se pudo leer como audio ({exc})") from exc
    if not chunks:
        raise AudioError(f"{path.name}: no trae muestras de audio")
    pcm = np.concatenate(chunks, axis=1).ravel()
    return pcm.astype(np.float32) / _INT16_SCALE


def _decode_mono_16k(path: Path) -> list[np.ndarray]:
    """Decodifica la primera pista de audio y la remuestrea a PCM de 16 bits, mono, 16 kHz."""
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise AudioError(f"{path.name}: no tiene pista de audio")
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            chunks.extend(out.to_ndarray() for out in resampler.resample(frame))
        chunks.extend(out.to_ndarray() for out in resampler.resample(None))
    return chunks


def audio_seconds(audio: np.ndarray) -> float:
    """Duracion en segundos de un audio ya cargado con load_audio."""
    return len(audio) / SAMPLE_RATE
