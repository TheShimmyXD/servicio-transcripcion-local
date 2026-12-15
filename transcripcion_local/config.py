"""Configuracion del motor: que modelo, en que dispositivo y con que precision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Device = Literal["auto", "cuda", "cpu"]
DEVICES: tuple[str, ...] = ("auto", "cuda", "cpu")


@dataclass(frozen=True, slots=True)
class EngineConfig:
    """
    Como se carga el motor.

    - model: nombre de faster-whisper (large-v3-turbo, small...) o carpeta de un modelo
      convertido a CTranslate2.
    - device: "auto" usa la GPU NVIDIA si CTranslate2 la ve y si no la CPU (con aviso en el
      log); "cuda" exige la GPU; "cpu" no la toca.
    - device_index: que GPU usar cuando hay varias (0 es la primera).
    - compute_type: precision de CTranslate2; int8 es lo medido como mejor en la GTX 1660.
      En CPU, las variantes con float16 pasan a int8.
    - local_files_only: True no descarga nada; el modelo debe estar ya en el cache.
    """

    model: str = "large-v3-turbo"
    device: Device = "auto"
    device_index: int = 0
    compute_type: str = "int8"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.device not in DEVICES:
            raise ValueError(f"device debe ser uno de {DEVICES}, no {self.device!r}")
        if self.device_index < 0:
            raise ValueError(f"device_index no puede ser negativo: {self.device_index}")
        if not self.model.strip():
            raise ValueError("model no puede estar vacio")
