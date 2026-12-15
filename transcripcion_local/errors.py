"""Errores del servicio: todos heredan de TranscriptionError para atraparlos juntos."""

from __future__ import annotations


class TranscriptionError(Exception):
    """Base de los errores de transcripcion_local."""


class CudaUnavailableError(TranscriptionError):
    """Se pidio device="cuda" (o un indice de GPU) y CTranslate2 no ve esa GPU NVIDIA."""


class ModelLoadError(TranscriptionError):
    """El modelo no se pudo descargar o cargar (nombre, cache, memoria o librerias CUDA)."""


class AudioError(TranscriptionError):
    """El archivo de audio no existe, no se puede leer o no tiene el formato esperado."""
