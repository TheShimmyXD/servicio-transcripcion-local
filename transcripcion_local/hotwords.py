"""
Recorte del vocabulario (hotwords) al espacio que deja el prompt de Whisper.

Whisper admite 448 tokens por ventana de 30 s, entre prompt y texto nuevo. faster-whisper
1.2.1 arma el prompt con 1 token de control, hasta 223 de vocabulario, hasta 223 del texto
anterior y 3 de inicio, y no descuenta el vocabulario del texto anterior. Con un vocabulario
largo, en cuanto el texto anterior se llena (a los pocos minutos de audio) no queda espacio y
CTranslate2 falla con "The maximum decoding length must be > 0"; con uno algo menor no falla,
pero cada ventana se corta.

MAX_HOTWORDS_TOKENS deja 448 - 1 - 223 - 3 - 40 = 181 tokens de texto por ventana. Medido el
2026-12-16 en una T550 con 22 min de voz en espanol y los 94 terminos de una lista real:
con 80 tokens se cortaban ventanas enteras (tramos de 30 s, huecos de 20-30 s y 86 % de las
palabras que salen sin vocabulario); con 40, 97 % y sin huecos. Con 326 tokens fallaba.
"""

from __future__ import annotations

from collections.abc import Callable

MAX_HOTWORDS_TOKENS = 40


def split_terms(hotwords: str) -> list[str]:
    """Terminos de una lista separada por comas, sin espacios sobrantes ni vacios."""
    return [term.strip() for term in hotwords.split(",") if term.strip()]


def fit_hotwords(
    hotwords: str,
    count_tokens: Callable[[str], int],
    max_tokens: int = MAX_HOTWORDS_TOKENS,
) -> tuple[str, list[str]]:
    """
    Los primeros terminos que caben en max_tokens, y los que se omiten.

    El orden es la prioridad: se corta en el primer termino que no cabe, para que quien
    escribe la lista sepa cuales entran. count_tokens recibe el texto tal como faster-whisper
    lo codifica (un espacio delante). Si ni el primero cabe, devuelve "" y todos omitidos.
    """
    terms = split_terms(hotwords)
    kept: list[str] = []
    for index, term in enumerate(terms):
        if count_tokens(" " + ", ".join([*kept, term])) > max_tokens:
            return ", ".join(kept), terms[index:]
        kept.append(term)
    return ", ".join(kept), []
