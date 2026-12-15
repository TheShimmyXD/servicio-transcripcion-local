from __future__ import annotations

import subprocess
import time

import pytest

from transcripcion_local import gpu


def _fake_run(outputs: dict[str, str], seen: list[list[str]]):
    def run(cmd, **kwargs):
        seen.append(cmd)
        field = cmd[2].split("=", 1)[1]
        return subprocess.CompletedProcess(cmd, 0, stdout=outputs[field] + "\n", stderr="")

    return run


def test_without_nvidia_smi_nothing_is_queried(monkeypatch) -> None:
    monkeypatch.setattr(gpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(gpu.subprocess, "run", lambda *a, **k: pytest.fail("no debia consultar"))
    assert gpu.has_nvidia_smi() is False
    assert gpu.gpu_identity() == {"gpu": "sin nvidia-smi", "driver": "sin nvidia-smi"}


def test_nvidia_smi_that_fails_counts_as_missing(monkeypatch) -> None:
    def fail(cmd, **kwargs):
        raise subprocess.CalledProcessError(9, cmd)

    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", fail)
    assert gpu.has_nvidia_smi() is False


def test_identity_and_memory_use_the_gpu_index(monkeypatch) -> None:
    seen: list[list[str]] = []
    outputs = {
        "memory.used": "1234",
        "name": "NVIDIA GeForce GTX 1660 SUPER",
        "driver_version": "580.1",
    }
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", _fake_run(outputs, seen))
    assert gpu.memory_used_mib(gpu_index=1) == 1234
    assert gpu.gpu_identity(1) == {"gpu": "NVIDIA GeForce GTX 1660 SUPER", "driver": "580.1"}
    assert all(cmd[1] == "--id=1" for cmd in seen)


def test_sampler_keeps_samples_and_peak(monkeypatch) -> None:
    values = iter([100, 300, 200])
    monkeypatch.setattr(gpu, "has_nvidia_smi", lambda index=0: True)
    monkeypatch.setattr(gpu, "memory_used_mib", lambda index=0: next(values, 200))
    sampler = gpu.VramSampler(period_s=0.001)
    deadline = time.monotonic() + 5
    with sampler:
        while len(sampler.samples_mib) < 3 and time.monotonic() < deadline:
            time.sleep(0.001)
    assert sampler.samples_mib[:3] == [100, 300, 200]
    assert sampler.peak_mib == 300


def test_sampler_without_nvidia_smi_measures_nothing(monkeypatch) -> None:
    monkeypatch.setattr(gpu, "has_nvidia_smi", lambda index=0: False)
    with gpu.VramSampler() as sampler:
        pass
    assert sampler.samples_mib == []
    assert sampler.peak_mib == 0
