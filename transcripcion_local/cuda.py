"""
cuBLAS y cuDNN instalados por pip al alcance de CTranslate2, sin CUDA Toolkit ni sudo.

Se llama en el punto de entrada, antes de importar faster_whisper o ctranslate2:

    from transcripcion_local import prepare_cuda_libraries
    prepare_cuda_libraries("main", project_root=ROOT)

En Windows anade las carpetas de las DLL al proceso; en Linux relanza `python -m <module>`
con LD_LIBRARY_PATH, que el cargador del sistema solo lee al arrancar.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# Paquetes pip que traen cuBLAS y cuDNN (extra [cuda]).
CUDA_LIB_PACKAGES = ("nvidia.cublas", "nvidia.cudnn")
# En Windows las DLL vienen en bin/; en Linux los .so, en lib/.
CUDA_LIB_SUBDIR = "bin" if sys.platform == "win32" else "lib"
# Cada os.add_dll_directory vale mientras su objeto siga vivo: se guarda por carpeta.
_dll_directories: dict[str, object] = {}


def cuda_library_dirs() -> list[str]:
    """Carpetas de cuBLAS y cuDNN instaladas por pip en el entorno (lib/ o bin/)."""
    dirs: list[str] = []
    for package in CUDA_LIB_PACKAGES:
        try:
            spec = importlib.util.find_spec(package)
        except ModuleNotFoundError:
            spec = None
        if spec is None or not spec.submodule_search_locations:
            logger.warning("No está instalado %s; la GPU puede fallar al cargar", package)
            continue
        lib_dir = Path(next(iter(spec.submodule_search_locations))) / CUDA_LIB_SUBDIR
        if lib_dir.is_dir():
            dirs.append(str(lib_dir))
    return dirs


def prepare_cuda_libraries(module: str, project_root: Path) -> None:
    """
    Deja cuBLAS y cuDNN al alcance de CTranslate2 antes de cargar el motor.

    module es lo que se relanza con `python -m` en Linux; project_root va a PYTHONPATH
    para que ese modulo se encuentre aunque se arranque desde otra carpeta.
    """
    if sys.platform == "win32":
        add_windows_dll_directories(cuda_library_dirs())
    else:
        reexec_with_cuda_libraries(module, project_root)


def add_windows_dll_directories(dirs: list[str]) -> None:
    """
    Anade cada carpeta a la busqueda de DLL del proceso y al PATH, una sola vez.

    El PATH no basta: CTranslate2 no encuentra cuBLAS por el PATH, solo por las carpetas
    de os.add_dll_directory. Un proceso hijo hereda el PATH de un padre ya preparado (un
    banco que lanza la consola), pero no esas carpetas: se registran aunque ya esten en
    el PATH.
    """
    path = os.environ.get("PATH", "")
    for lib_dir in dirs:
        if lib_dir not in _dll_directories:
            _dll_directories[lib_dir] = os.add_dll_directory(lib_dir)
        if lib_dir not in path.split(os.pathsep):
            path = os.pathsep.join([lib_dir, path]).rstrip(os.pathsep)
    os.environ["PATH"] = path


def needs_reexec(dirs: list[str], current: str) -> bool:
    """True si hay carpetas de CUDA y alguna falta en el LD_LIBRARY_PATH actual."""
    present = current.split(os.pathsep)
    return bool(dirs) and not all(lib_dir in present for lib_dir in dirs)


def reexec_with_cuda_libraries(module: str, project_root: Path) -> None:
    """
    Relanza `python -m <module>` con LD_LIBRARY_PATH hacia cuBLAS y cuDNN si aun no esta.

    Si ya esta puesta (o no hay librerias de pip), no hace nada y el proceso sigue.
    """
    dirs = cuda_library_dirs()
    if not needs_reexec(dirs, os.environ.get("LD_LIBRARY_PATH", "")):
        return
    argv = [sys.executable, "-m", module, *sys.argv[1:]]
    os.execve(sys.executable, argv, reexec_env(dirs, project_root))


def reexec_env(dirs: list[str], project_root: Path) -> dict[str, str]:
    """Entorno del proceso relanzado: CUDA en LD_LIBRARY_PATH y la raiz en PYTHONPATH."""
    current = os.environ.get("LD_LIBRARY_PATH", "")
    python_path = os.environ.get("PYTHONPATH", "")
    return {
        **os.environ,
        "LD_LIBRARY_PATH": os.pathsep.join([*dirs, current]).rstrip(os.pathsep),
        "PYTHONPATH": os.pathsep.join([str(project_root), python_path]).rstrip(os.pathsep),
    }
