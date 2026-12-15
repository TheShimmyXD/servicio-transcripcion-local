"""VRAM y datos de la GPU con nvidia-smi; un hilo muestrea la VRAM durante una corrida."""

from __future__ import annotations

import logging
import shutil
import subprocess
import threading

logger = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT_S = 10
SAMPLE_PERIOD_S = 0.2
_QUERY_ERRORS = (OSError, subprocess.SubprocessError, ValueError, IndexError)


def _query(field: str, gpu_index: int) -> str:
    done = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu_index}",
            f"--query-gpu={field}",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=NVIDIA_SMI_TIMEOUT_S,
    )
    return done.stdout.strip().splitlines()[0].strip()


def has_nvidia_smi(gpu_index: int = 0) -> bool:
    """
    True si nvidia-smi existe y responde.

    Sin driver de NVIDIA no existe; tras actualizar el driver sin reiniciar, existe pero falla.
    """
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        _query("memory.used", gpu_index)
    except _QUERY_ERRORS as exc:
        logger.warning("nvidia-smi no responde (si se actualizó el driver, reinicia): %s", exc)
        return False
    return True


def memory_used_mib(gpu_index: int = 0) -> int:
    """VRAM ocupada ahora en la GPU indicada, en MiB."""
    return int(_query("memory.used", gpu_index))


def gpu_identity(gpu_index: int = 0) -> dict[str, str]:
    """Nombre de la GPU y version del driver, para fechar cada corrida."""
    if not has_nvidia_smi(gpu_index):
        return {"gpu": "sin nvidia-smi", "driver": "sin nvidia-smi"}
    try:
        return {"gpu": _query("name", gpu_index), "driver": _query("driver_version", gpu_index)}
    except _QUERY_ERRORS as exc:
        logger.error("No se pudo consultar nvidia-smi: %s", exc)
        return {"gpu": "desconocida", "driver": "desconocido"}


class VramSampler:
    """
    Muestrea la VRAM ocupada en un hilo mientras corre un bloque with.

    Las muestras quedan en samples_mib y el maximo en peak_mib; el pico propio de una
    corrida se obtiene restando la linea base medida antes de cargar el modelo. Sin
    nvidia-smi no mide nada y lo deja en el log.
    """

    def __init__(self, period_s: float = SAMPLE_PERIOD_S, gpu_index: int = 0) -> None:
        self.period_s = period_s
        self.gpu_index = gpu_index
        self.samples_mib: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="vram-sampler", daemon=True)

    @property
    def peak_mib(self) -> int:
        """Mayor VRAM vista, en MiB (0 si no hubo muestras)."""
        return max(self.samples_mib, default=0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples_mib.append(memory_used_mib(self.gpu_index))
            except _QUERY_ERRORS as exc:
                logger.warning("Muestra de VRAM perdida: %s", exc)
            self._stop.wait(self.period_s)

    def __enter__(self) -> VramSampler:
        if not has_nvidia_smi(self.gpu_index):
            logger.warning("Sin nvidia-smi: la VRAM no se mide")
            return self
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
