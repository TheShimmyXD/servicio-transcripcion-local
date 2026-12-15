"""
Comando `transcribir`: de una o varias grabaciones a texto con marcas de tiempo y SRT.

    transcribir reunion.mp4
    transcribir *.m4a --output-dir transcripciones --hotwords "SAP, radicado, PAC"
    python -m transcripcion_local reunion.mp4 --device cpu

Carga el modelo una sola vez y transcribe cada archivo; deja junto a cada uno (o en
--output-dir) un .txt y un .srt con el mismo nombre. Sale con 1 si algun archivo fallo.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from transcripcion_local.audio import audio_seconds, load_audio
from transcripcion_local.config import DEVICES, EngineConfig
from transcripcion_local.cuda import prepare_cuda_libraries
from transcripcion_local.engine import Engine, load_engine
from transcripcion_local.errors import TranscriptionError
from transcripcion_local.writers import WRITERS

logger = logging.getLogger("transcripcion_local.cli")

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FORMATS = "txt,srt"
# Cada cuanto avisa el progreso, en porcentaje del audio.
PROGRESS_STEP_PCT = 10


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribir",
        description="Transcribe grabaciones de voz en local con faster-whisper (GPU o CPU).",
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Archivos de audio o video")
    parser.add_argument(
        "--model", default="large-v3-turbo", help="Modelo (por defecto %(default)s)"
    )
    parser.add_argument("--device", choices=DEVICES, default="auto", help="Dispositivo")
    parser.add_argument("--compute-type", default="int8", help="Precision (por defecto int8)")
    parser.add_argument(
        "--language", default="es", help="Idioma del audio (es, en...) o 'auto' para detectarlo"
    )
    parser.add_argument(
        "--hotwords", default=None, help="Vocabulario propio del proceso, separado por comas"
    )
    parser.add_argument(
        "--formats",
        default=DEFAULT_FORMATS,
        help=f"Formatos de salida separados por comas: {', '.join(WRITERS)} (por defecto todos)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Carpeta de salida (por defecto, la del audio)",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="No saltar los silencios (por defecto se saltan: evita texto inventado en pausas)",
    )
    parser.add_argument(
        "--offline", action="store_true", help="No descargar: el modelo debe estar en el cache"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Log detallado")
    return parser


def parse_formats(raw: str) -> list[str]:
    """Lista de formatos validos a partir de 'txt,srt'. Lanza ValueError si alguno no existe."""
    formats = [item.strip().lower() for item in raw.split(",") if item.strip()]
    unknown = [item for item in formats if item not in WRITERS]
    if unknown or not formats:
        raise ValueError(f"formatos no validos: {raw!r}; se admiten {', '.join(WRITERS)}")
    return list(dict.fromkeys(formats))


def expand_inputs(inputs: Sequence[Path]) -> list[Path]:
    """
    Expande comodines como *.m4a, que PowerShell y cmd pasan sin expandir (bash ya lo hace).

    Una ruta que existe o que no tiene comodines se deja tal cual: si no existe, fallara al
    leerla con su nombre en el mensaje.
    """
    expanded: list[Path] = []
    for item in inputs:
        if item.exists() or not any(char in str(item) for char in "*?["):
            expanded.append(item)
            continue
        matches = sorted(item.parent.glob(item.name))
        if not matches:
            logger.warning("Ningun archivo coincide con %s", item)
        expanded.extend(matches)
    return expanded


def _output_folder(source: Path, output_dir: Path | None) -> Path:
    return output_dir if output_dir is not None else source.parent


def output_stems(sources: Sequence[Path], output_dir: Path | None) -> dict[Path, str]:
    """
    Nombre base de las salidas de cada audio: el del audio sin extension.

    Si dos audios irian al mismo nombre en la misma carpeta (reunion.mp4 y reunion.m4a), se
    les agrega la extension (reunion_mp4, reunion_m4a) para que uno no pise al otro. Se
    compara sin mayusculas, como Windows.
    """
    keys = {src: (_output_folder(src, output_dir), src.stem.lower()) for src in sources}
    counts = Counter(keys.values())
    return {
        src: f"{src.stem}_{src.suffix.lstrip('.')}" if counts[keys[src]] > 1 else src.stem
        for src in sources
    }


def output_paths(
    source: Path, stem: str, formats: Sequence[str], output_dir: Path | None
) -> dict[str, Path]:
    """Ruta de cada salida: stem con la extension del formato, en output_dir o junto al audio."""
    folder = _output_folder(source, output_dir)
    return {fmt: folder / f"{stem}.{fmt}" for fmt in formats}


def _progress_logger(name: str, total_s: float):
    """Callback de progreso que avisa cada PROGRESS_STEP_PCT por ciento del audio."""
    next_pct = PROGRESS_STEP_PCT

    def report(end_s: float) -> None:
        nonlocal next_pct
        if total_s <= 0:
            return
        pct = min(100, int(100 * end_s / total_s))
        if pct >= next_pct:
            logger.info("%s: %d %%", name, pct)
            next_pct = (pct // PROGRESS_STEP_PCT + 1) * PROGRESS_STEP_PCT

    return report


def transcribe_file(engine: Engine, source: Path, stem: str, args: argparse.Namespace) -> None:
    """
    Transcribe un archivo y escribe sus salidas.

    Lanza TranscriptionError si falla el audio o el motor, y OSError si no puede escribir
    (por ejemplo, el .txt esta abierto en otro programa).
    """
    audio = load_audio(source)
    total_s = audio_seconds(audio)
    logger.info("%s: %.1f min de audio", source.name, total_s / 60)
    started = time.perf_counter()
    segments = engine.transcribe(
        audio,
        language=None if args.language == "auto" else args.language,
        vad_filter=not args.no_vad,
        hotwords=args.hotwords,
        on_progress=_progress_logger(source.name, total_s),
    )
    elapsed = time.perf_counter() - started
    for fmt, target in output_paths(source, stem, args.formats, args.output_dir).items():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(WRITERS[fmt](segments), encoding="utf-8")
        logger.info("Escrito %s", target)
    rtf = elapsed / total_s if total_s else 0.0
    logger.info("%s: %d tramos en %.0f s (RTF %.2f)", source.name, len(segments), elapsed, rtf)


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("transcripcion_local").setLevel(logging.DEBUG if verbose else logging.INFO)
    if not verbose:
        # Sin token de Hugging Face avisa en cada descarga; no cambia nada para un modelo publico.
        logging.getLogger("huggingface_hub").setLevel(logging.ERROR)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.formats = parse_formats(args.formats)
    except ValueError as exc:
        parser.error(str(exc))
    _configure_logging(args.verbose)
    sources = expand_inputs(args.inputs)
    if not sources:
        logger.error("No hay archivos para transcribir")
        return 1
    # En Windows sin modo desarrollador el cache de Hugging Face copia en vez de enlazar y
    # avisa en cada archivo; funciona igual.
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    prepare_cuda_libraries("transcripcion_local", project_root=PACKAGE_ROOT)

    config = EngineConfig(
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=args.offline,
    )
    logger.info("Cargando %s (la primera vez lo descarga)...", config.model)
    try:
        engine = load_engine(config)
    except TranscriptionError as exc:
        logger.error("%s", exc)
        return 1

    stems = output_stems(sources, args.output_dir)
    failed = 0
    for source in sources:
        try:
            transcribe_file(engine, source, stems[source], args)
        except (TranscriptionError, OSError) as exc:
            logger.error("%s", exc)
            failed += 1
    if failed:
        logger.error("%d de %d archivos fallaron", failed, len(sources))
    return 1 if failed else 0
