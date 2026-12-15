"""Lo que devuelve una transcripcion: tramos y, si se piden, sus palabras con tiempos."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Word:
    """Una palabra con sus tiempos dentro del audio (segundos) y la confianza del modelo."""

    start: float
    end: float
    text: str
    probability: float


@dataclass(frozen=True, slots=True)
class Segment:
    """
    Un tramo transcrito con sus tiempos dentro del audio, en segundos.

    words queda vacio salvo que se pida words=True; avg_logprob es la confianza media del
    tramo segun faster-whisper (sirve para descartar tramos dudosos).
    """

    start: float
    end: float
    text: str
    words: tuple[Word, ...] = ()
    avg_logprob: float | None = None
