from __future__ import annotations

from transcripcion_local import Segment
from transcripcion_local.writers import (
    WRITERS,
    format_srt_timestamp,
    format_timestamp,
    to_srt,
    to_txt,
)

SEGMENTS = [
    Segment(0.0, 3.8, "Primero el analista recibe la solicitud."),
    Segment(3.8, 4.0, ""),
    Segment(3725.25, 3727.5, "Luego la envía a aprobación."),
]


def test_timestamps() -> None:
    assert format_timestamp(3725.25) == "01:02:05"
    assert format_srt_timestamp(3725.25) == "01:02:05,250"
    assert format_srt_timestamp(-1) == "00:00:00,000"
    assert format_srt_timestamp(59.9996) == "00:01:00,000"


def test_txt_one_line_per_segment_without_empty_ones() -> None:
    assert to_txt(SEGMENTS) == (
        "[00:00:00] Primero el analista recibe la solicitud.\n"
        "[01:02:05] Luego la envía a aprobación.\n"
    )
    assert to_txt([]) == ""


def test_srt_numbers_from_one_and_skips_empty() -> None:
    assert to_srt(SEGMENTS) == (
        "1\n00:00:00,000 --> 00:00:03,800\nPrimero el analista recibe la solicitud.\n"
        "\n"
        "2\n01:02:05,250 --> 01:02:07,500\nLuego la envía a aprobación.\n"
    )


def test_registry_has_txt_and_srt() -> None:
    assert set(WRITERS) == {"txt", "srt"}
