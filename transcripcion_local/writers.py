"""
Salidas de una transcripcion: texto con marcas de tiempo y subtitulos SRT.

El texto es lo que se lee o se pega en otra herramienta para armar los flujos; el SRT se
carga junto al video de la reunion para ubicar cada frase.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from transcripcion_local.results import Segment


def _clock(seconds: float) -> tuple[int, int, int, int]:
    total_ms = max(0, round(seconds * 1000))
    hours, rest = divmod(total_ms, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    secs, ms = divmod(rest, 1000)
    return hours, minutes, secs, ms


def format_timestamp(seconds: float) -> str:
    """Segundos como hh:mm:ss, para el texto."""
    hours, minutes, secs, _ms = _clock(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Segundos como hh:mm:ss,mmm, el formato de tiempo de SRT."""
    hours, minutes, secs, ms = _clock(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def to_txt(segments: Sequence[Segment]) -> str:
    """Una linea por tramo: [hh:mm:ss] texto. Omite los tramos vacios."""
    lines = [f"[{format_timestamp(s.start)}] {s.text}" for s in segments if s.text]
    return "\n".join(lines) + "\n" if lines else ""


def to_srt(segments: Sequence[Segment]) -> str:
    """Subtitulos SRT numerados desde 1. Omite los tramos vacios."""
    blocks = [
        f"{number}\n{format_srt_timestamp(s.start)} --> {format_srt_timestamp(s.end)}\n{s.text}\n"
        for number, s in enumerate((s for s in segments if s.text), start=1)
    ]
    return "\n".join(blocks)


# Formato de salida -> funcion que lo escribe. Agregar un formato es agregar una linea aqui.
WRITERS: dict[str, Callable[[Sequence[Segment]], str]] = {
    "txt": to_txt,
    "srt": to_srt,
}
