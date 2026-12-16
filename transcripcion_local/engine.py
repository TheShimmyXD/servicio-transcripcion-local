"""
Motor de transcripcion: faster-whisper (CTranslate2) en una GPU NVIDIA o en la CPU.

Se carga una vez con load_engine(config) y se reutiliza: cargar large-v3-turbo cuesta
segundos y cada copia ocupa VRAM. Lo propio de cada aplicacion (captura, VAD en vivo,
lotes) queda fuera; aqui solo se carga el modelo y se transcribe un audio ya en memoria.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from transcripcion_local.config import EngineConfig
from transcripcion_local.errors import CudaUnavailableError, ModelLoadError, TranscriptionError
from transcripcion_local.hotwords import MAX_HOTWORDS_TOKENS, fit_hotwords
from transcripcion_local.results import Segment, Word

logger = logging.getLogger(__name__)

ENGINE_PACKAGES = (
    "servicio-transcripcion-local",
    "faster-whisper",
    "ctranslate2",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12",
)
# Errores que faster-whisper y CTranslate2 lanzan al cargar o al transcribir: librerias
# CUDA que faltan o memoria agotada (RuntimeError), modelo o cache ausentes (OSError) y
# compute_type no soportado (ValueError).
_ENGINE_ERRORS = (RuntimeError, OSError, ValueError)


def engine_versions() -> dict[str, str]:
    """Versiones del paquete, del motor y de las librerias CUDA de pip, para cada corrida."""
    versions: dict[str, str] = {}
    for package in ENGINE_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "no instalado"
    return versions


def cuda_device_count() -> int:
    """Cuantas GPU NVIDIA ve CTranslate2 (0 sin driver, sin tarjeta o sin CUDA)."""
    import ctranslate2

    try:
        return ctranslate2.get_cuda_device_count()
    except RuntimeError as exc:
        logger.warning("CTranslate2 no pudo consultar CUDA: %s", exc)
        return 0


def resolve_device(config: EngineConfig, gpu_count: int) -> str:
    """
    Dispositivo real segun la configuracion y las GPU que ve CTranslate2.

    "auto" sin la GPU pedida pasa a CPU con un aviso; "cuda" sin ella es un error.
    """
    if config.device == "cpu":
        return "cpu"
    if config.device_index < gpu_count:
        return "cuda"
    reason = f"CTranslate2 ve {gpu_count} GPU NVIDIA y se pidió la {config.device_index}"
    if config.device == "cuda":
        raise CudaUnavailableError(reason)
    logger.warning("%s: el motor corre en CPU, mucho más lento", reason)
    return "cpu"


def compute_type_for(device: str, compute_type: str) -> str:
    """En CPU no hay float16: int8_float16 y float16 pasan a int8."""
    if device == "cpu" and "float16" in compute_type:
        logger.warning("%s no corre en CPU; se usa int8", compute_type)
        return "int8"
    return compute_type


def load_engine(config: EngineConfig | None = None) -> Engine:
    """
    Elige el dispositivo y carga el modelo. Lanza CudaUnavailableError o ModelLoadError.

    En Linux con GPU, prepare_cuda_libraries debe haberse llamado antes, en el punto de
    entrada: si no, cuBLAS no se encuentra al transcribir.
    """
    config = config or EngineConfig()
    device = resolve_device(config, 0 if config.device == "cpu" else cuda_device_count())
    compute_type = compute_type_for(device, config.compute_type)
    from faster_whisper import WhisperModel

    started = time.perf_counter()
    try:
        model = WhisperModel(
            config.model,
            device=device,
            device_index=config.device_index,
            compute_type=compute_type,
            local_files_only=config.local_files_only,
        )
    except _ENGINE_ERRORS as exc:
        raise ModelLoadError(f"No se pudo cargar {config.model} en {device}: {exc}") from exc
    load_seconds = time.perf_counter() - started
    logger.info("Modelo %s en %s (%s) en %.1f s", config.model, device, compute_type, load_seconds)
    return Engine(model, config, device, compute_type, load_seconds)


class Engine:
    """Un modelo cargado. device y compute_type son los reales, no los pedidos."""

    def __init__(
        self,
        model: Any,
        config: EngineConfig,
        device: str,
        compute_type: str,
        load_seconds: float,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.compute_type = compute_type
        self.load_seconds = load_seconds

    def transcribe(
        self,
        audio: Any,
        *,
        language: str | None,
        beam_size: int = 1,
        vad_filter: bool = False,
        words: bool = False,
        hotwords: str | None = None,
        initial_prompt: str | None = None,
        condition_on_previous_text: bool = True,
        hallucination_silence_threshold: float | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[Segment]:
        """
        Transcribe un audio (float32 mono a 16 kHz, o una ruta que faster-whisper lea).

        faster-whisper entrega un generador perezoso: el computo ocurre al recorrerlo, por
        eso se convierte a lista aqui y el tiempo medido por quien llama incluye todo.
        hotwords e initial_prompt son pistas de vocabulario; hotwords se recorta a los primeros
        terminos que caben en el prompt (ver hotwords.py). condition_on_previous_text y
        hallucination_silence_threshold frenan los bucles en audios largos (sus valores por
        defecto son los de faster-whisper 1.2.1). on_progress recibe el fin de cada tramo,
        en segundos de audio, a medida que avanza.
        """
        if hotwords:
            hotwords = self._fit_hotwords(hotwords)
        try:
            raw_segments, _info = self.model.transcribe(
                audio,
                language=language,
                beam_size=beam_size,
                vad_filter=vad_filter,
                word_timestamps=words,
                hotwords=hotwords,
                initial_prompt=initial_prompt,
                condition_on_previous_text=condition_on_previous_text,
                hallucination_silence_threshold=hallucination_silence_threshold,
            )
            return [_to_segment(raw, on_progress) for raw in raw_segments]
        except _ENGINE_ERRORS as exc:
            raise TranscriptionError(f"Falló la transcripción en {self.device}: {exc}") from exc

    def _fit_hotwords(self, hotwords: str) -> str | None:
        """
        El vocabulario que cabe en el prompt, con un aviso si se omite alguno.

        Sin el tokenizador del modelo (otro backend) se pasa tal cual.
        """
        tokenizer = getattr(self.model, "hf_tokenizer", None)
        if tokenizer is None:
            return hotwords

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

        kept, dropped = fit_hotwords(hotwords, count_tokens)
        if dropped:
            logger.warning(
                "El vocabulario pasa de %d tokens y no cabe en el prompt de Whisper: se usan %d "
                "términos y se omiten %d (%s). Pon primero los más importantes",
                MAX_HOTWORDS_TOKENS,
                len(kept.split(", ")) if kept else 0,
                len(dropped),
                ", ".join(dropped),
            )
        return kept or None


def _to_segment(raw: Any, on_progress: Callable[[float], None] | None) -> Segment:
    timed = tuple(Word(w.start, w.end, w.word, w.probability) for w in (raw.words or ()))
    segment = Segment(raw.start, raw.end, raw.text.strip(), timed, raw.avg_logprob)
    if on_progress is not None:
        on_progress(raw.end)
    return segment
