"""
cups_picks.py -- «Pronostic»: reguli FIXE care transformă probabilitățile modelului într-o recomandare, plus backtest-ul lor.

Ce face și ce NU face
---------------------
* Regulile (pragurile de mai jos) au fost scrise ÎNAINTE de a le măsura pe istoric și nu sunt reglate ca să arate bine:
  backtest-ul doar spune cât de des a ieșit pronosticul, în trecut, pe meciuri pe care modelul nu le văzuse.
* Un pronostic NU e o recomandație de pariu cu avantaj demonstrat. Nu am cote istorice pentru aceste competiții, deci nu pot
  arăta că ar bate piața (și nu cred că o bate). «A ieșit în X% din cazuri» ≠ «pe termen lung câștigi bani».
  Ca să câștigi, rata de succes trebuie să depășească 1/cotă a casei, iar cotele casei includ marja.

Funcțiile sunt pure (fără rețea, fără interfață): le folosesc și interfața (cups_gui) și backtest-ul (_check_real_cups_data.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import cups_model as cm
from poisson_model import market_probabilities

# --- pragurile (fixe) -------------------------------------------------------------------------------------------------
MAIN_MIN_P = 0.55        # «1» sau «2» doar dacă modelul îi dă cel puțin 55%
DOUBLE_MIN_P = 0.70      # altfel, dubla șansă a favoritului (1X / X2), dacă are cel puțin 70%
OU25_MIN_P = 0.60        # Peste/Sub 2.5 doar dacă una din părți are cel puțin 60%
O15_MIN_P = 0.80         # altfel Peste 1.5, dacă are cel puțin 80%
VALUE_MIN_EV = 0.05      # «valoare» (față de cotele introduse de tine): EV de cel puțin +5% ...
VALUE_MIN_P = 0.35       # ... și probabilitatea modelului de cel puțin 35% (sub asta modelul e prost calibrat pe «ghinioane»)

CODE_TEXT = {"1": "victorie gazde", "2": "victorie oaspeți", "1X": "gazdele nu pierd (1X)", "X2": "oaspeții nu pierd (X2)",
             "Peste 2.5": "peste 2.5 goluri", "Sub 2.5": "sub 2.5 goluri", "Peste 1.5": "peste 1.5 goluri"}


def pick_markets(ph: float, pdr: float, pa: float, p_o15: float, p_o25: float) -> dict:
    """Probabilități -> pronostic. Întoarce `main` (1X2 sau dublă șansă), `safer` (dubla șansă, când main e 1/2), `goals`.
    Orice cheie poate fi None: «nu am un pronostic cu probabilitate peste prag» e un răspuns valid și frecvent."""
    top = "1" if ph >= pa else "2"
    p_top = max(ph, pa)
    if pdr > p_top:                         # egalul ar fi favoritul (aproape niciodată): nu forțez un 1/2
        return dict(main=None, safer=None, goals=_goals(p_o15, p_o25), top_outcome=None)
    dc = ("1X", ph + pdr) if top == "1" else ("X2", pa + pdr)
    main, safer = None, None
    if p_top >= MAIN_MIN_P:
        main = dict(code=top, prob=float(p_top))
        safer = dict(code=dc[0], prob=float(dc[1]))
    elif dc[1] >= DOUBLE_MIN_P:
        main = dict(code=dc[0], prob=float(dc[1]))
    return dict(main=main, safer=safer, goals=_goals(p_o15, p_o25), top_outcome=top)


def _goals(p_o15: float, p_o25: float) -> dict | None:
    p_u25 = 1.0 - p_o25
    if max(p_o25, p_u25) >= OU25_MIN_P:
        return dict(code="Peste 2.5", prob=float(p_o25)) if p_o25 >= p_u25 else dict(code="Sub 2.5", prob=float(p_u25))
    if p_o15 >= O15_MIN_P:
        return dict(code="Peste 1.5", prob=float(p_o15))
    return None


def pick_hit(code: str, hg: int, ag: int) -> bool:
    """Pronosticul a ieșit? (scor la 90 de minute)"""
    tot = hg + ag
    return {"1": hg > ag, "2": ag > hg, "1X": hg >= ag, "X2": ag >= hg,
            "Peste 2.5": tot > 2.5, "Sub 2.5": tot < 2.5, "Peste 1.5": tot > 1.5}[code]


def value_picks(probs: tuple[float, float, float], odds: tuple[float, float, float]) -> dict:
    """EV = P(model)·cotă − 1 pe fiecare rezultat; `best` = cel mai mare EV care trece pragurile (sau None)."""
    names = ("1", "X", "2")
    rows = [dict(code=names[i], prob=float(probs[i]), odds=float(odds[i]), ev=float(probs[i] * odds[i] - 1.0)) for i in range(3)]
    ok = [r for r in rows if r["ev"] >= VALUE_MIN_EV and r["prob"] >= VALUE_MIN_P]
    return dict(rows=rows, best=max(ok, key=lambda r: r["ev"]) if ok else None)


def recommend(row: pd.Series, tab_home: pd.DataFrame | None, tab_away: pd.DataFrame | None, odds: tuple | None = None) -> dict:
    """Rezumatul pentru un meci: scor, câștigător, marcatori, pronostic (+ valoare dacă ai dat cote).
    `row` = rând de CupEngine.predict; `tab_*` = tabelele de marcatori (cups_players.scorer_table) sau None/gol."""
    pr = row["PredictedResult"]
    probs = (float(row["ProbHome"]), float(row["ProbDraw"]), float(row["ProbAway"]))
    picks = pick_markets(*probs, float(row["ProbOver1.5"]), float(row["ProbOver2.5"]))

    def top_scorer(tab):
        if tab is None or len(tab) == 0:
            return None
        r = tab.iloc[0]
        return dict(player=str(r["Player"]), prob=float(r["P_score"]), pen=bool(r.get("Pen_taker", False)))

    out = dict(
        winner=dict(code=pr, team={"H": row["Home"], "D": None, "A": row["Away"]}[pr], prob=float(max(probs)),
                    p_draw=probs[1], label=str(row.get("ConfidenceLabel", ""))),
        score=str(row["PredictedScore"]), score_prob=(None if "ScoreProb" not in row or pd.isna(row["ScoreProb"]) else float(row["ScoreProb"])),
        scorer_home=top_scorer(tab_home), scorer_away=top_scorer(tab_away),
        main=picks["main"], safer=picks["safer"], goals=picks["goals"], top_outcome=picks["top_outcome"],
        btts=float(row["ProbBTTS"]),
    )
    valid = odds is not None and len(odds) == 3 and all(o and o > 1.0 for o in odds)
    out["value"] = value_picks(probs, odds) if valid else None
    return out


def pick_text(code: str | None, home: str, away: str) -> str:
    """«1» -> «1 (victorie Arsenal)» etc."""
    if code is None:
        return ""
    return {"1": f"1 (victorie {home})", "2": f"2 (victorie {away})", "1X": f"1X ({home} nu pierde)", "X2": f"X2 ({away} nu pierde)"}.get(code, code)


def pick_summary(rec: dict, home: str, away: str) -> str:
    """O singură linie pentru tabel/CSV: «1 (victorie Arsenal) + Peste 2.5» sau «fără pronostic clar»."""
    bits = []
    if rec["main"]:
        bits.append(pick_text(rec["main"]["code"], home, away))
    if rec["goals"]:
        bits.append(rec["goals"]["code"])
    return " + ".join(bits) if bits else "fără pronostic clar"


# ---------------------------------------------------------------------------
# Backtest walk-forward al pronosticului
# ---------------------------------------------------------------------------
def market_frame(feat: pd.DataFrame, test_seasons: list[str], comps: tuple) -> pd.DataFrame:
    """Pentru fiecare meci de test (antrenare doar pe trecutul sezonului): probabilitățile FINALE (amestec LR + Poisson/DC)
    1X2 + Peste 1.5 / Peste 2.5 / BTTS din aceeași matrice de scor, exact ca în producție."""
    chunks = []
    for s in test_seasons:
        test = feat[feat["Competition"].isin(comps) & (feat["Season"] == s)]
        if test.empty:
            continue
        train = feat[feat["Date"] < test["Date"].min()]
        if len(train) < 200:
            continue
        om = cm.fit_outcome_model(train, features=cm.FINAL_OUTCOME_FEATURES, C=cm.FINAL_C)
        gm = cm.fit_goal_model(train)
        p_lr = om.predict_proba(test)
        mats = gm.matrices(test)
        rows = []
        for m in mats:
            mk = market_probabilities(m, 2.5)
            rows.append((mk["home_win"], mk["draw"], mk["away_win"], market_probabilities(m, 1.5)["over_1.5"], mk["over_2.5"], mk["btts_yes"]))
        mk_arr = np.array(rows)
        w = cm.FINAL_BLEND_W
        p = w * p_lr + (1 - w) * mk_arr[:, :3]
        p = p / p.sum(axis=1, keepdims=True)
        d = test[["Date", "Season", "Competition", "HomeId", "AwayId", "FTHG", "FTAG"]].copy()
        d["pH"], d["pD"], d["pA"] = p[:, 0], p[:, 1], p[:, 2]
        d["pO15"], d["pO25"], d["pBTTS"] = mk_arr[:, 3], mk_arr[:, 4], mk_arr[:, 5]
        chunks.append(d)
    return pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()


def evaluate_picks(frame: pd.DataFrame) -> dict:
    """Cât de des a ieșit fiecare tip de pronostic și cu ce probabilitate medie îl dădea modelul."""
    n = len(frame)
    buckets: dict[str, list] = {}
    any_pick = 0
    both = 0
    for r in frame.itertuples(index=False):
        pk = pick_markets(r.pH, r.pD, r.pA, r.pO15, r.pO25)
        got = False
        for slot in ("main", "goals"):
            c = pk[slot]
            if c:
                key = {"1": "main_1_2", "2": "main_1_2", "1X": "main_double", "X2": "main_double"}.get(c["code"], c["code"])
                buckets.setdefault(key, []).append((c["prob"], pick_hit(c["code"], int(r.FTHG), int(r.FTAG))))
                got = True
        any_pick += got
        both += bool(pk["main"]) and bool(pk["goals"])
        if pk["safer"]:
            buckets.setdefault("safer_double", []).append((pk["safer"]["prob"], pick_hit(pk["safer"]["code"], int(r.FTHG), int(r.FTAG))))
    out = dict(n=int(n), share_with_any_pick=float(any_pick / n) if n else 0.0, share_main=float(sum(len(buckets.get(k, [])) for k in ("main_1_2", "main_double")) / n) if n else 0.0)
    for k, lst in buckets.items():
        a = np.array(lst, float)
        out[k] = dict(n=len(lst), avg_prob=float(a[:, 0].mean()), hit=float(a[:, 1].mean()))
    return out
