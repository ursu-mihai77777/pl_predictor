"""
market_base.py -- cotele casei ca BAZĂ a probabilităților (când există), modelul pentru restul.

De ce: în testul din README 8.15 (23 092 de meciuri, 5 campionate, cote Bet365 de dinaintea meciului) probabilitățile pieței (fără marjă) au
fost mai bune decât ale modelului pe toate metricile, iar cel mai bun amestec model + piață, ales pe sezoanele vechi, a avut ponderea modelului 0.
Ponderea vine din `odds_benchmark.json` (câmpul `blend_w`), nu e scrisă aici; fără etalon, valoarea implicită e 0 (piața singură).
Pentru Champions / Europa / Conference League n-am cote istorice: ponderea din campionate e doar EXTRAPOLATĂ acolo (se vede în pagină și se
verifică în timp pe predicțiile reale, vezi `odds_benchmark.forward_vs_market`).

Ce face `apply_market`: schimbă probabilitățile 1X2 (și Peste/Sub 2.5, când piața are cotă) ale unui meci cu cele ale pieței, iar matricea de
scor a modelului e re-ponderată (IPF, cât mai puțin) ca scorul cel mai probabil, Peste 1.5 / 3.5, ambele marchează, evenimentele neobișnuite și
marcatorii să rămână coerente cu ele. Probabilitățile BRUTE ale modelului se păstrează (`raw`), ca să se poată măsura mai departe modelul față de piață.
Ce NU face: nu face modelul mai bun decât piața și nu creează «valoare»; a pune piața ca bază înseamnă tocmai că nu mai caut diferențe față de ea.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import cups_inference as ci
from poisson_model import market_probabilities, most_likely_score_for_outcome

OUTS = ["H", "D", "A"]
DEFAULT_MODEL_W = 0.0            # ponderea modelului când nu există etalon: piața singură


def model_weight(benchmark: dict | None, override: float | None = None) -> float:
    """Ponderea modelului (0 = doar piața, 1 = doar modelul). `override` bate etalonul; altfel `benchmark["blend_w"]` (alegerea făcută pe sezoanele vechi)."""
    w = override if override is not None else (benchmark or {}).get("blend_w")
    if w is None:
        w = DEFAULT_MODEL_W
    return float(min(1.0, max(0.0, w)))


def ipf_market(M: np.ndarray, q: np.ndarray, q_o25: float | None = None, iters: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Re-ponderează matricea de scor (cât mai puțin, în sensul KL) ca 1X2 = `q` și, dacă e dat, P(peste 2.5) = `q_o25`. Celelalte piețe (ambele
    marchează etc.) nu sunt forțate: urmează din forma matricei."""
    M = np.asarray(M, float).copy()
    M /= M.sum()
    i, j = np.indices(M.shape)
    classes = [i > j, i == j, i < j]
    over = (i + j) >= 3
    sets = [(classes, list(q))]
    if q_o25 is not None:
        sets.append(([over, ~over], [q_o25, 1.0 - q_o25]))
    for _ in range(iters):
        for masks, targets in sets:
            for mk, t in zip(masks, targets):
                cur = M[mk].sum()
                if cur > 0:
                    M[mk] *= t / cur
            M /= M.sum()
        err = max(abs(M[classes[k]].sum() - q[k]) for k in range(3))
        if q_o25 is not None:
            err += abs(M[over].sum() - q_o25)
        if err < tol:
            break
    return M


def rebuild_row(row: pd.Series, new: pd.DataFrame, q: np.ndarray) -> pd.Series:
    """Rândul de predicție recalculat din probabilitățile 1X2 `q` și matricea nouă `new` (aceleași câmpuri ca la recalibrare + golurile așteptate)."""
    M = new.to_numpy()
    r = row.copy()
    r["ProbHome"], r["ProbDraw"], r["ProbAway"] = (float(x) for x in q)
    k = int(np.argmax(q))
    r["PredictedResult"] = OUTS[k]
    r["Confidence"] = float(q.max())
    r["ConfidenceLabel"] = ci.confidence_label(float(q.max()), ci.confidence_kind(r["Competition"]))
    r["P_1X"], r["P_X2"], r["P_12"] = float(q[0] + q[1]), float(q[1] + q[2]), float(q[0] + q[2])
    for col, fair in (("FairOddsHome", q[0]), ("FairOddsDraw", q[1]), ("FairOddsAway", q[2])):
        if col in r.index:
            r[col] = round(1.0 / fair, 2)
    h, a = most_likely_score_for_outcome(new, r["PredictedResult"])
    r["PredictedScore"], r["ScoreProb"] = f"{h}-{a}", float(M[h, a])
    r["ProbOver1.5"] = market_probabilities(new, 1.5)["over_1.5"]
    r["ProbOver2.5"], r["ProbBTTS"] = market_probabilities(new, 2.5)["over_2.5"], market_probabilities(new, 2.5)["btts_yes"]
    r["ProbOver3.5"] = market_probabilities(new, 3.5)["over_3.5"]
    gi = np.arange(M.shape[0])
    r["ExpHomeGoals"], r["ExpAwayGoals"] = float((M.sum(axis=1) * gi).sum()), float((M.sum(axis=0) * gi).sum())
    return r


def apply_market(row: pd.Series, mat: pd.DataFrame, mkt: dict | None, w_model: float = DEFAULT_MODEL_W) -> tuple[pd.Series, pd.DataFrame, dict | None]:
    """Întoarce (rând nou, matrice nouă, brut). `mkt` = {p:[1,X,2 fără marjă], po: Peste 2.5 fără marjă | None} (formatul lui `odds_data.match_odds`).
    Fără `mkt` valid: (rând, matrice, None), neschimbate. `brut` = probabilitățile modelului dinainte: {p, o25, btts}."""
    if not mkt or not mkt.get("p") or len(mkt["p"]) != 3:
        return row, mat, None
    pk = np.asarray(mkt["p"], float)
    if not np.all(np.isfinite(pk)) or pk.min() <= 0 or abs(pk.sum() - 1.0) > 1e-6:
        return row, mat, None
    pm = np.array([row["ProbHome"], row["ProbDraw"], row["ProbAway"]], float)
    o0, b0 = float(row["ProbOver2.5"]), float(row["ProbBTTS"])
    q = (1.0 - w_model) * pk + w_model * pm
    q = q / q.sum()
    po = mkt.get("po")
    q_o25 = None if po is None or not np.isfinite(po) or not (0.0 < po < 1.0) else float((1.0 - w_model) * po + w_model * o0)
    M = ipf_market(mat.to_numpy(), q, q_o25)
    new = mat.copy()
    new.iloc[:, :] = M
    return rebuild_row(row, new, q), new, dict(p=[float(x) for x in pm], o25=o0, btts=b0)
