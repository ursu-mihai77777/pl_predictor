"""
backtesting.py
==============
Simularea profitabilității folosind pariuri de valoare (Value Bets), la
miză fixă (flat stake): pentru fiecare rezultat posibil (H/D/A) al unui
meci, pariem o sumă fixă DOAR dacă probabilitatea modelului depășește
probabilitatea implicită din cote cu cel puțin `min_edge` puncte
procentuale — diferența (edge) e presupusul avantaj față de piață.

De ce simulăm la miză fixă și nu la Kelly/proporțional: cu un model încă
netestat "în piață reală", flat-stake e simularea cea mai puțin optimistă
și cel mai ușor de interpretat (ROI-ul e direct profitul împărțit la banii
puși în joc, fără să depindă de o presupunere suplimentară despre cât de
încredere ai în probabilitățile modelului).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger("pl_predictor.backtesting")

# Coloanele de cote candidate pentru fiecare "sursă" de preț de execuție —
# vezi config.BACKTEST_ODDS_SOURCE. "primary"/"fallback" sunt cele mai
# realiste (media pieței, respectiv Bet365 dacă media lipsește); "optimistic"
# (Max*) e util doar ca scenariu de plafon superior, NU ca preț implicit de
# execuție (nu poți garanta mereu cel mai bun preț din piață).
_ODDS_COLS_BY_SOURCE = {
    "primary": config.ODDS_COLS_PRIMARY,
    "fallback": config.ODDS_COLS_FALLBACK,
    "optimistic": config.ODDS_COLS_OPTIMISTIC,
}

_OUTCOME_IMPLIED_COL = {
    "H": "ImpliedProbHome",
    "D": "ImpliedProbDraw",
    "A": "ImpliedProbAway",
}


def simulate_flat_stake_backtest(
    proba_df: pd.DataFrame,
    meta: pd.DataFrame,
    y_true: pd.Series,
    min_edge: float = config.VALUE_BET_MIN_EDGE,
    stake: float = config.FLAT_STAKE,
    odds_source: str = config.BACKTEST_ODDS_SOURCE,
) -> dict:
    """
    Rulează un backtest la miză fixă pe un set de meciuri (de regulă setul
    de TEST, niciodată cel de antrenare — altfel "value bets" găsite ar fi
    doar supra-potrivire a modelului pe date deja văzute).

    Parametri
    ---------
    proba_df : DataFrame indexat identic cu `meta`/`y_true`, cu EXACT
        coloanele ["H", "D", "A"] — probabilitățile modelului per rezultat.
        (`pd.DataFrame(model.predict_proba(X), index=X.index,
        columns=model.classes_)[["H", "D", "A"]]` — vezi evaluation.py
        pentru același tipar de reordonare sigură după `model.classes_`,
        în loc să presupunem o ordine fixă a claselor.)
    meta : DataFrame cu coloanele ImpliedProbHome/Draw/Away (adăugate de
        feature_engineering.add_odds_features) ȘI coloanele brute de cote
        din `config.ODDS_COLS_ALL_CANDIDATES` (AvgH/D/A, B365H/D/A, MaxH/D/A)
        — acestea din urmă sunt prețul REAL de execuție folosit la calculul
        profitului, distinct de probabilitatea implicită folosită la
        detectarea marginii (edge).
    y_true : rezultatele reale ("H"/"D"/"A"), aliniate la același index.
    min_edge : prag minim (probabilitate model - probabilitate implicită)
        pentru a considera un pariu "de valoare". Implicit din config.
    stake : miza fixă per pariu. Implicit din config.
    odds_source : "primary" (Avg), "fallback" (B365) sau "optimistic" (Max)
        — care coloană de cote se folosește ca preț REAL de execuție.
        Implicit din config.BACKTEST_ODDS_SOURCE.

    Returnează
    ----------
    dict cu:
        n_matches_considered — câte meciuri au intrat în evaluare
        n_bets               — câte pariuri individuale au fost plasate
                                (un meci poate genera 0, 1 sau (rar) mai
                                multe pariuri, câte unul per rezultat H/D/A
                                cu margine suficientă)
        roi                  — profit / total investit (fracție, ex. 0.12 = 12%)
        hit_rate             — fracția de pariuri câștigate
        total_profit         — profit net, în unități de miză
        bets                 — DataFrame cu un rând per pariu plasat,
                                sortat cronologic, incluzând "CumulativeProfit"
    """
    if odds_source not in _ODDS_COLS_BY_SOURCE:
        raise ValueError(
            f"odds_source necunoscut: {odds_source!r}. Folosește 'primary', "
            "'fallback' sau 'optimistic' (vezi config.BACKTEST_ODDS_SOURCE)."
        )
    odds_cols = _ODDS_COLS_BY_SOURCE[odds_source]

    required_proba_cols = {"H", "D", "A"}
    if not required_proba_cols.issubset(proba_df.columns):
        raise ValueError(
            f"proba_df trebuie să aibă coloanele {sorted(required_proba_cols)}, "
            f"are doar {list(proba_df.columns)}."
        )

    needed_meta_cols = set(_OUTCOME_IMPLIED_COL.values())
    if not needed_meta_cols.issubset(meta.columns):
        raise ValueError(
            "meta nu are ImpliedProbHome/Draw/Away — rulează întâi "
            "feature_engineering.add_odds_features(meta) înainte de backtest."
        )

    # Aliniem toate cele trei intrări pe același index, ca un meci din
    # `meta`/`y_true` fără o predicție corespunzătoare (sau invers) să nu
    # producă rânduri fantomă cu NaN peste tot.
    aligned = meta.join(
        proba_df[["H", "D", "A"]].add_prefix("_ModelProb_"), how="inner"
    )
    aligned["_ActualResult"] = y_true.reindex(aligned.index)
    aligned = aligned.dropna(subset=["_ActualResult"])
    n_matches_considered = len(aligned)

    bet_frames: list[pd.DataFrame] = []
    for outcome, implied_col in _OUTCOME_IMPLIED_COL.items():
        odds_col = odds_cols[outcome]
        if odds_col not in aligned.columns:
            logger.warning(
                "Coloana de cote '%s' (sursă=%s, rezultat=%s) lipsește din meta — "
                "sar peste acest rezultat la backtest.", odds_col, odds_source, outcome,
            )
            continue

        model_prob = aligned[f"_ModelProb_{outcome}"]
        implied_prob = aligned[implied_col]
        odds = aligned[odds_col]
        edge = model_prob - implied_prob

        is_bet = (edge >= min_edge) & odds.notna() & implied_prob.notna()
        if not is_bet.any():
            continue

        sub = pd.DataFrame(index=aligned.index[is_bet])
        for col in ("Date", "HomeTeam", "AwayTeam"):
            if col in aligned.columns:
                sub[col] = aligned.loc[is_bet, col]
        sub["Outcome"] = outcome
        sub["ModelProb"] = model_prob[is_bet]
        sub["ImpliedProb"] = implied_prob[is_bet]
        sub["Edge"] = edge[is_bet]
        sub["Odds"] = odds[is_bet]
        sub["ActualResult"] = aligned.loc[is_bet, "_ActualResult"]
        sub["Won"] = sub["ActualResult"] == outcome
        sub["Profit"] = np.where(sub["Won"], stake * (sub["Odds"] - 1.0), -stake)
        bet_frames.append(sub)

    if not bet_frames:
        bets = pd.DataFrame(
            columns=["Date", "HomeTeam", "AwayTeam", "Outcome", "ModelProb",
                     "ImpliedProb", "Edge", "Odds", "ActualResult", "Won",
                     "Profit", "CumulativeProfit"]
        )
        logger.info(
            "Backtest: 0 pariuri de valoare găsite din %d meciuri (min_edge=%.1f%%, sursă=%s).",
            n_matches_considered, min_edge * 100, odds_source,
        )
        return {
            "n_matches_considered": n_matches_considered,
            "n_bets": 0,
            "roi": 0.0,
            "hit_rate": 0.0,
            "total_profit": 0.0,
            "bets": bets,
        }

    bets = pd.concat(bet_frames, ignore_index=False)
    if "Date" in bets.columns:
        bets = bets.sort_values("Date")
    bets = bets.reset_index(drop=True)
    bets["CumulativeProfit"] = bets["Profit"].cumsum()

    n_bets = len(bets)
    total_profit = float(bets["Profit"].sum())
    total_staked = n_bets * stake
    roi = total_profit / total_staked if total_staked > 0 else 0.0
    hit_rate = float(bets["Won"].mean())

    logger.info("--- REZULTATE BACKTESTING ---")
    logger.info("Meciuri evaluate: %d", n_matches_considered)
    logger.info("Total pariuri plasate: %d", n_bets)
    logger.info("Rată succes: %.1f%%", 100 * hit_rate)
    logger.info("Profit net: %.2f unități", total_profit)
    logger.info("ROI total: %.1f%%", 100 * roi)

    return {
        "n_matches_considered": n_matches_considered,
        "n_bets": n_bets,
        "roi": roi,
        "hit_rate": hit_rate,
        "total_profit": total_profit,
        "bets": bets,
    }
