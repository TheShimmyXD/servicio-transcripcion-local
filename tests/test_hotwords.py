from __future__ import annotations

import logging

from tests.conftest import WordTokenizer
from transcripcion_local import load_engine
from transcripcion_local.hotwords import MAX_HOTWORDS_TOKENS, fit_hotwords, split_terms


def _words(text: str) -> int:
    return len(text.split())


def test_split_terms_drops_blanks_and_spaces() -> None:
    assert split_terms(" SAP,  radicado ,, PAC ,") == ["SAP", "radicado", "PAC"]


def test_short_list_passes_untouched() -> None:
    assert fit_hotwords("SAP, radicado, PAC", _words) == ("SAP, radicado, PAC", [])


def test_long_list_keeps_the_first_terms_that_fit() -> None:
    kept, dropped = fit_hotwords("uno dos, tres, cuatro cinco, seis", _words, max_tokens=4)
    assert kept == "uno dos, tres"
    assert dropped == ["cuatro cinco", "seis"]


def test_cut_at_first_term_that_does_not_fit_keeps_the_order() -> None:
    # "c" cabria despues, pero se corta en "b b b" para respetar la prioridad de la lista.
    kept, dropped = fit_hotwords("a, b b b, c", _words, max_tokens=2)
    assert kept == "a"
    assert dropped == ["b b b", "c"]


def test_nothing_fits() -> None:
    assert fit_hotwords("uno dos tres", _words, max_tokens=2) == ("", ["uno dos tres"])


def test_counts_the_text_as_faster_whisper_encodes_it() -> None:
    seen: list[str] = []
    fit_hotwords("SAP, PAC", lambda text: seen.append(text) or 1)
    assert seen == [" SAP", " SAP, PAC"]


def test_engine_trims_long_vocabulary_and_warns(backend, caplog) -> None:
    backend.tokenizer = WordTokenizer()
    terms = [f"termino{index}" for index in range(MAX_HOTWORDS_TOKENS + 5)]
    with caplog.at_level(logging.WARNING):
        load_engine().transcribe([0.0], language="es", hotwords=", ".join(terms))
    assert backend.transcribe_kwargs["hotwords"] == ", ".join(terms[:MAX_HOTWORDS_TOKENS])
    assert "se omiten 5" in caplog.text
    assert terms[-1] in caplog.text


def test_engine_keeps_short_vocabulary_without_warning(backend, caplog) -> None:
    backend.tokenizer = WordTokenizer()
    with caplog.at_level(logging.WARNING):
        load_engine().transcribe([0.0], language="es", hotwords=" SAP ,radicado")
    assert backend.transcribe_kwargs["hotwords"] == "SAP, radicado"
    assert caplog.text == ""


def test_engine_sends_none_when_nothing_fits(backend) -> None:
    backend.tokenizer = WordTokenizer()
    load_engine().transcribe([0.0], language="es", hotwords=" ".join(["x"] * 200))
    assert backend.transcribe_kwargs["hotwords"] is None
