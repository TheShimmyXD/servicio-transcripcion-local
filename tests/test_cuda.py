from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from transcripcion_local import cuda


def test_needs_reexec_only_when_a_dir_is_missing() -> None:
    dirs = ["/a/lib", "/b/lib"]
    assert cuda.needs_reexec(dirs, "") is True
    assert cuda.needs_reexec(dirs, os.pathsep.join(["/a/lib", "/x"])) is True
    assert cuda.needs_reexec(dirs, os.pathsep.join(["/b/lib", "/a/lib"])) is False
    assert cuda.needs_reexec([], "") is False


def test_reexec_env_prepends_libraries_and_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LD_LIBRARY_PATH", "/previo")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    env = cuda.reexec_env(["/a/lib"], Path("/proyecto"))
    assert env["LD_LIBRARY_PATH"] == os.pathsep.join(["/a/lib", "/previo"])
    assert env["PYTHONPATH"] == str(Path("/proyecto"))


def test_no_reexec_without_pip_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda, "cuda_library_dirs", lambda: [])
    monkeypatch.setattr(cuda.os, "execve", lambda *a: pytest.fail("no debia relanzar"))
    cuda.reexec_with_cuda_libraries("main", Path("."))


def test_reexec_relaunches_module_with_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple] = []
    monkeypatch.setattr(cuda, "cuda_library_dirs", lambda: ["/a/lib"])
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    monkeypatch.setattr(sys, "argv", ["main.py", "--cli"])
    monkeypatch.setattr(cuda.os, "execve", lambda *args: calls.append(args))
    cuda.reexec_with_cuda_libraries("main", Path("/proyecto"))
    executable, argv, env = calls[0]
    assert argv == [sys.executable, "-m", "main", "--cli"]
    assert env["LD_LIBRARY_PATH"].startswith("/a/lib")


def test_missing_packages_give_no_dirs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cuda.importlib.util, "find_spec", lambda name: None)
    assert cuda.cuda_library_dirs() == []


def test_library_dir_comes_from_package_location(monkeypatch, tmp_path: Path) -> None:
    lib_dir = tmp_path / "cublas" / cuda.CUDA_LIB_SUBDIR
    lib_dir.mkdir(parents=True)

    class Spec:
        submodule_search_locations = [str(tmp_path / "cublas")]

    monkeypatch.setattr(cuda, "CUDA_LIB_PACKAGES", ("nvidia.cublas",))
    monkeypatch.setattr(cuda.importlib.util, "find_spec", lambda name: Spec())
    assert cuda.cuda_library_dirs() == [str(lib_dir)]


@pytest.mark.skipif(sys.platform != "win32", reason="os.add_dll_directory solo existe en Windows")
def test_windows_adds_each_dir_once(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", "C:\\previo")
    cuda.add_windows_dll_directories([str(tmp_path), str(tmp_path)])
    assert os.environ["PATH"].split(os.pathsep).count(str(tmp_path)) == 1


def test_windows_registers_dirs_already_in_inherited_path(monkeypatch, tmp_path: Path) -> None:
    # Un hijo hereda el PATH de un padre preparado, pero no sus carpetas de DLL.
    added: list[str] = []
    monkeypatch.setattr(cuda.os, "add_dll_directory", added.append, raising=False)
    monkeypatch.setattr(cuda, "_dll_directories", {})
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path), "C:\\previo"]))
    cuda.add_windows_dll_directories([str(tmp_path)])
    cuda.add_windows_dll_directories([str(tmp_path)])
    assert added == [str(tmp_path)]
    assert os.environ["PATH"].split(os.pathsep).count(str(tmp_path)) == 1
