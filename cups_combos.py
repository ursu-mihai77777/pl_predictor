"""
cups_combos.py -- combinații «în același meci» (same-game) calculate din matricea de scor.

De ce din matrice: două evenimente din ACELAȘI meci nu sunt independente (dacă gazdele nu pierd, «Peste 1.5» devine mai probabil sau mai puțin probabil
decât singur, după caz), deci probabilitatea comună NU e produsul celor două.  Matricea de scor 9×9 a meciului (cea din pagină: piața ca bază, când există cote) dă
probabilitatea comună exactă după model: suma celulelor în care ambele evenimente sunt adevărate.

Ce NU face: nu știe cota pe care o oferă o casă pentru combinația respectivă (casele cer de obicei marjă mai mare pe combinațiile din același meci și
unele nu le oferă deloc), deci «cota minimă» e un prag de comparat, nu o afirmație că ai valoare.  Probabilitățile comune sunt ale MODELULUI (sau ale pieței ca bază
pentru 1X2 și Peste/Sub 2.5; corelația dintre ele vine din modelul Poisson / Dixon-Coles, nu din date de piață).
"""
from __future__ import annotations

import numpy as np

MAX_GOALS = 8

# cod -> (șablon de text, predicat pe (goluri gazde, goluri oaspeți), vectorizat)
SGP_DEFS = {
    "1X&O15": ("{h} nu pierde + Peste 1.5 goluri", lambda h, a: (h >= a) & (h + a >= 2)),
    "X2&O15": ("{a} nu pierde + Peste 1.5 goluri", lambda h, a: (a >= h) & (h + a >= 2)),
    "1&O15": ("{h} câștigă + Peste 1.5 goluri", lambda h, a: (h > a) & (h + a >= 2)),
    "2&O15": ("{a} câștigă + Peste 1.5 goluri", lambda h, a: (a > h) & (h + a >= 2)),
    "O25&BTTS": ("Peste 2.5 goluri + ambele marchează", lambda h, a: (h + a >= 3) & (h > 0) & (a > 0)),
    "1X&U35": ("{h} nu pierde + Sub 3.5 goluri", lambda h, a: (h >= a) & (h + a <= 3)),
    "X2&U35": ("{a} nu pierde + Sub 3.5 goluri", lambda h, a: (a >= h) & (h + a <= 3)),
}
SGP_CODES = list(SGP_DEFS)
_I, _J = np.meshgrid(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1), indexing="ij")
_MASKS = {k: np.asarray(fn(_I, _J), dtype=float) for k, (_t, fn) in SGP_DEFS.items()}


def sgp_text(code: str, home: str, away: str) -> str:
    return SGP_DEFS[code][0].format(h=home, a=away)


def sgp_probs(mat) -> dict[str, float]:
    """Probabilitatea comună a fiecărei combinații, din matricea de scor a meciului (DataFrame sau array 9×9; sumă ≈ 1)."""
    m = np.asarray(mat.to_numpy() if hasattr(mat, "to_numpy") else mat, float)
    if m.shape != (MAX_GOALS + 1, MAX_GOALS + 1):
        raise ValueError(f"matricea de scor trebuie să fie {(MAX_GOALS + 1, MAX_GOALS + 1)}, nu {m.shape}")
    return {k: float((m * mk).sum()) for k, mk in _MASKS.items()}


def sgp_hit(code: str, hg: int, ag: int) -> bool:
    """Combinația a ieșit? (scor la 90 de minute)"""
    return bool(SGP_DEFS[code][1](np.asarray(int(hg)), np.asarray(int(ag))))
