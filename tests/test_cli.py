from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from transcripcion_local import cli


@pytest.fixture
def no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    # Las pruebas no tocan las DLL ni relanzan el proceso.
    monkeypatch.setattr(cli, "prepare_cuda_libraries", lambda *_args, **_kwargs: None)


def _wav(path: Path, seconds: float = 3.0) -> Path:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(np.zeros(int(16000 * seconds), dtype=np.int16).tobytes())
    return path


def test_writes_txt_and_srt_next_to_audio(tmp_path: Path, backend, no_cuda) -> None:
    source = _wav(tmp_path / "reunion.wav")
    assert cli.main([str(source)]) == 0
    assert (tmp_path / "reunion.txt").read_text(encoding="utf-8") == (
        "[00:00:00] hola mundo\n[00:00:01] segundo tramo\n"
    )
    assert (tmp_path / "reunion.srt").read_text(encoding="utf-8").startswith("1\n00:00:00,000")
    assert backend.transcribe_kwargs["language"] == "es"
    assert backend.transcribe_kwargs["vad_filter"] is True


def test_options_reach_the_engine(tmp_path: Path, backend, no_cuda) -> None:
    source = _wav(tmp_path / "reunion.wav")
    out = tmp_path / "salida"
    args = [str(source), "--output-dir", str(out), "--formats", "txt", "--language", "auto"]
    args += ["--hotwords", "SAP, radicado", "--no-vad", "--device", "cpu", "--offline"]
    assert cli.main(args) == 0
    assert (out / "reunion.txt").is_file()
    assert not (out / "reunion.srt").exists()
    assert backend.transcribe_kwargs["language"] is None
    assert backend.transcribe_kwargs["hotwords"] == "SAP, radicado"
    assert backend.transcribe_kwargs["vad_filter"] is False
    assert backend.model_kwargs["device"] == "cpu"
    assert backend.model_kwargs["local_files_only"] is True


def test_expands_wildcards_like_powershell_needs(tmp_path: Path, backend, no_cuda) -> None:
    _wav(tmp_path / "a.wav")
    _wav(tmp_path / "b.wav")
    assert cli.main([str(tmp_path / "*.wav")]) == 0
    assert (tmp_path / "a.txt").is_file()
    assert (tmp_path / "b.txt").is_file()


def test_same_name_different_extension_does_not_overwrite(tmp_path: Path, backend, no_cuda) -> None:
    _wav(tmp_path / "reunion.wav")
    stems = cli.output_stems([tmp_path / "reunion.wav", tmp_path / "Reunion.mp4"], None)
    assert stems == {
        tmp_path / "reunion.wav": "reunion_wav",
        tmp_path / "Reunion.mp4": "Reunion_mp4",
    }
    other = tmp_path / "otra"
    stems = cli.output_stems([tmp_path / "reunion.wav", other / "reunion.mp4"], None)
    assert set(stems.values()) == {"reunion"}
    assert set(cli.output_stems([tmp_path / "a.wav", other / "a.mp4"], tmp_path).values()) == {
        "a_wav",
        "a_mp4",
    }


def test_one_bad_file_does_not_stop_the_rest(tmp_path: Path, backend, no_cuda) -> None:
    good = _wav(tmp_path / "bueno.wav")
    bad = tmp_path / "roto.mp3"
    bad.write_bytes(b"no es audio")
    assert cli.main([str(bad), str(good)]) == 1
    assert (tmp_path / "bueno.txt").is_file()


def test_no_matching_files_fails_before_loading_model(tmp_path: Path, backend, no_cuda) -> None:
    assert cli.main([str(tmp_path / "*.m4a")]) == 1
    assert backend.model_kwargs == {}


def test_model_load_error_returns_1(tmp_path: Path, backend, no_cuda) -> None:
    backend.load_error = OSError("sin red")
    assert cli.main([str(_wav(tmp_path / "x.wav"))]) == 1


def test_parse_formats() -> None:
    assert cli.parse_formats(" SRT , txt,srt") == ["srt", "txt"]
    with pytest.raises(ValueError):
        cli.parse_formats("docx")
    with pytest.raises(ValueError):
        cli.parse_formats(",")


def test_unknown_format_is_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main([str(tmp_path / "x.wav"), "--formats", "docx"])
    assert exc.value.code == 2
