"""
cups_history.py -- registrul de predicții («ce am prezis» vs «ce s-a întâmplat»), evaluarea lui și învățarea din el.

Ce face
-------
1. **Registru (ledger)** = un CSV care CREȘTE, în care fiecare rulare adaugă predicțiile pentru meciurile încă nejucate
   (`kind="forward"`: făcute ÎNAINTE de meci, cu rezultatul necunoscut) și, o singură dată, reconstituirea «ca din trecut» a meciurilor
   deja jucate din fereastră (`kind="retro"`: model antrenat doar pe trecutul ferestrei; NU e o predicție făcută live).
   Un rând «forward» nu se rescrie niciodată: se adaugă doar rânduri noi.
2. **Regula anti-scurgere**: un rând e «forward» doar dacă a fost scris înainte de ziua meciului, sau în ziua meciului cu cel puțin
   `KICKOFF_GUARD_H` ore înainte de ora afișată (fusurile orare ale surselor diferă: ora poate fi locală sau UTC). Meciul fără oră se
   înregistrează «forward» doar în zilele dinainte.
3. **Evaluare**: fiecare rând e legat de rezultatul real (același club-gazdă/oaspete, dată ±3 zile); rezumate pe zi, pe piață, pe competiție,
   tabel de calibrare. «forward» și «retro» se raportează MEREU separat.
4. **Învățare**: o recalibrare mică (3 parametri pentru 1X2, 2 pentru Peste 2.5 și pentru ambele marchează), învățată din registru
   (din probabilitățile BRUTE ale modelului), cu o POARTĂ: se aplică doar dacă, validată cronologic (antrenare pe trecut, test pe viitor),
   îmbunătățește log-loss-ul cu interval de încredere 95% strict peste zero și are destule meciuri. Altfel NU se aplică și raportul spune de ce.
   Când se aplică, matricea de scor se re-ponderează (IPF) ca toate cifrele afișate (scor, evenimente neobișnuite, Peste/Sub) să rămână coerente.

Ce NU face: nu are cote istorice, deci nu poate spune dacă pronosticurile câștigă bani; nu «știe» titulari/accidentări. Funcțiile sunt pure
(fără rețea, fără interfață); doar `load_ledger` / `append_ledger` ating discul.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import cups_inference as ci
from poisson_model import market_probabilities, most_likely_score_for_outcome

KICKOFF_GUARD_H = 3          # ore de siguranță față de ora afișată a meciului (fusuri orare diferite între surse)
RESULT_DAYS_TOL = 3          # un rezultat se leagă de un rând dacă data diferă cu cel mult atât
MIN_N_LEARN = 300            # sub atâtea meciuri cu rezultat (per tip de competiție) nu se încearcă nicio învățare
MIN_N_EVAL = 150             # și cel puțin atâtea meciuri în partea de TEST cronologic
RIDGE = 20.0                 # cât de tare trag parametrii spre «nicio schimbare»
OUTS = ["H", "D", "A"]

# `cal`: 0 = probabilitățile modelului, 1 = modelul recalibrat (învățare, cu poartă), 2 = probabilitățile PIEȚEI (cote înainte de meci; modelul brut e în r_*)
LEDGER_COLUMNS = ["mid", "date", "t", "comp", "hid", "aid", "home", "away", "made_at", "kind", "cal",
                  "p_h", "p_d", "p_a", "r_h", "r_d", "r_a", "o15", "o25", "o35", "btts", "r_o25", "r_btts",
                  "pred", "score", "pick_main", "pick_main_p", "pick_goals", "pick_goals_p"]


# ---------------------------------------------------------------------------
# regula anti-scurgere
# ---------------------------------------------------------------------------
def is_prematch(made_at, date: str, t: str | None) -> bool:
    """Predicția scrisă la `made_at` (UTC, fără fus) a fost făcută ÎNAINTE de meci?  Conservator: vezi docstring-ul modulului."""
    made_at = pd.Timestamp(made_at)
    d, md = pd.Timestamp(date).normalize(), made_at.normalize()
    if md < d:
        return True
    if md > d:
        return False
    if not t:
        return False
    try:
        hh, mm = (int(x) for x in str(t).split(":")[:2])
    except Exception:
        return False
    return made_at.hour * 60 + made_at.minute + KICKOFF_GUARD_H * 60 <= hh * 60 + mm


# ---------------------------------------------------------------------------
# registru: citire / scriere / rânduri din payload
# ---------------------------------------------------------------------------
def load_ledger(path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in LEDGER_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    num = ["p_h", "p_d", "p_a", "r_h", "r_d", "r_a", "o15", "o25", "o35", "btts", "r_o25", "r_btts", "pick_main_p", "pick_goals_p"]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["cal"] = pd.to_numeric(df["cal"], errors="coerce").fillna(0).astype(int)
    return df[LEDGER_COLUMNS]


def append_ledger(path, rows: list[dict]) -> int:
    """Adaugă rânduri la sfârșit (nu rescrie nimic existent). Întoarce numărul de rânduri adăugate."""
    if not rows:
        return 0
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)[LEDGER_COLUMNS]
    new.to_csv(p, mode="a", header=not (p.exists() and p.stat().st_size > 0), index=False)
    return len(new)


def _row_from_match(m: dict, made_at: pd.Timestamp, kind: str) -> dict:
    d, comp, hid, aid = m["id"].split("|")[:4]
    raw = m.get("raw") or {}
    rp = raw.get("p") or m["p"]
    main, goals = m["pick"].get("main"), m["pick"].get("goals")
    return dict(mid=m["id"], date=m["date"], t=m.get("t") or "", comp=comp, hid=hid, aid=aid, home=m["h"]["name"], away=m["a"]["name"],
                made_at=pd.Timestamp(made_at).strftime("%Y-%m-%dT%H:%M"), kind=kind, cal=(2 if m.get("base") == "market" else int(bool(raw))),
                p_h=m["p"][0], p_d=m["p"][1], p_a=m["p"][2], r_h=rp[0], r_d=rp[1], r_a=rp[2],
                o15=m["ov"]["o15"], o25=m["ov"]["o25"], o35=m["ov"]["o35"], btts=m["ov"]["btts"],
                r_o25=raw.get("o25", m["ov"]["o25"]), r_btts=raw.get("btts", m["ov"]["btts"]),
                pred=m["pred"], score=m["score"], pick_main=(main or {}).get("code", ""), pick_main_p=(main or {}).get("p", ""),
                pick_goals=(goals or {}).get("code", ""), pick_goals_p=(goals or {}).get("p", ""))


def update_ledger(path, matches: list[dict], now) -> dict:
    """Adaugă în registru: (1) «forward» pentru meciurile nejucate care sunt încă înainte de meci (regula de mai sus), dacă predicția
    s-a schimbat față de ultimul rând al meciului; (2) «retro» pentru meciurile jucate (prezise «ca din trecut») care nu apar încă în registru."""
    now = pd.Timestamp(now)
    led = load_ledger(path)
    seen = set(led["mid"])
    last_fwd: dict[str, pd.Series] = {}
    for r in led[led["kind"] == "forward"].sort_values("made_at").itertuples(index=False):
        last_fwd[r.mid] = r
    rows, rep = [], dict(forward_new=0, forward_unchanged=0, forward_too_late=0, retro_new=0)
    for m in matches:
        if m.get("res"):
            if m.get("asof") and m["id"] not in seen:
                rows.append(_row_from_match(m, now, "retro"))
                rep["retro_new"] += 1
            continue
        if m.get("missing_result"):
            continue
        if not is_prematch(now, m["date"], m.get("t")):
            rep["forward_too_late"] += 1
            continue
        row = _row_from_match(m, now, "forward")
        prev = last_fwd.get(m["id"])
        if prev is not None and all(abs(float(getattr(prev, k)) - float(row[k])) < 1e-6 for k in ("p_h", "p_d", "p_a", "o25", "btts")) \
                and str(prev.pick_main) == row["pick_main"] and str(prev.pick_goals) == row["pick_goals"]:
            rep["forward_unchanged"] += 1
            continue
        rows.append(row)
        rep["forward_new"] += 1
    append_ledger(path, rows)
    return rep


# ---------------------------------------------------------------------------
# legarea de rezultate
# ---------------------------------------------------------------------------
def resolve(ledger: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Pentru fiecare meci din registru, ultimul rând «forward» (sau «retro», dacă nu are forward), cu rezultatul real atașat.
    `results`: coloane Date, HomeId, AwayId, FTHG, FTAG (doar meciuri jucate). Coloane noi: hg, ag, res (H/D/A), done."""
    if ledger.empty:
        return ledger.assign(hg=np.nan, ag=np.nan, res="", done=False)
    led = ledger.sort_values(["mid", "made_at"]).groupby("mid", as_index=False).tail(1).reset_index(drop=True)
    idx: dict[tuple, list] = {}
    for r in results.itertuples(index=False):
        idx.setdefault((r.HomeId, r.AwayId), []).append((pd.Timestamp(r.Date), int(r.FTHG), int(r.FTAG)))
    hg, ag = [], []
    for r in led.itertuples(index=False):
        d = pd.Timestamp(r.date)
        best = None
        for dd, a, b in idx.get((r.hid, r.aid), []):
            gap = abs((dd - d).days)
            if gap <= RESULT_DAYS_TOL and (best is None or gap < best[0]):
                best = (gap, a, b)
        hg.append(np.nan if best is None else best[1])
        ag.append(np.nan if best is None else best[2])
    led["hg"], led["ag"] = hg, ag
    led["done"] = led["hg"].notna()
    led["res"] = np.where(~led["done"], "", np.where(led["hg"] > led["ag"], "H", np.where(led["hg"] < led["ag"], "A", "D")))
    return led


def _pick_hit(code: str, hg: float, ag: float):
    if not code or pd.isna(hg):
        return np.nan
    tot = hg + ag
    return float({"1": hg > ag, "2": ag > hg, "1X": hg >= ag, "X2": ag >= hg, "Peste 2.5": tot > 2.5, "Sub 2.5": tot < 2.5, "Peste 1.5": tot > 1.5}[code])


def with_outcomes(ev: pd.DataFrame) -> pd.DataFrame:
    """Adaugă pe fiecare rând rezolvat indicatorii «a ieșit»: x12, base_home, o25, btts, score, main, goals + log-loss (afișat și brut), Brier și RPS."""
    d = ev[ev["done"]].copy()
    if d.empty:
        return d
    y = d["res"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    P = d[["p_h", "p_d", "p_a"]].to_numpy(float)
    R = d[["r_h", "r_d", "r_a"]].to_numpy(float)
    ar = np.arange(len(d))
    d["x12"] = (np.array(OUTS)[P.argmax(axis=1)] == d["res"].to_numpy()).astype(float)
    d["x12_model"] = (np.array(OUTS)[R.argmax(axis=1)] == d["res"].to_numpy()).astype(float)      # pronosticul modelului singur (brut), pe aceleași meciuri
    d["base_home"] = (d["res"] == "H").astype(float)
    d["ll"] = -np.log(np.clip(P[ar, y], 1e-9, 1))
    d["ll_raw"] = -np.log(np.clip(R[ar, y], 1e-9, 1))
    Y = np.eye(3)[y]
    d["brier"] = ((P - Y) ** 2).sum(axis=1)                                                   # Brier pe 3 rezultate (0 = perfect, 2 = cel mai rău)
    d["rps"] = 0.5 * ((np.cumsum(P, axis=1)[:, :2] - np.cumsum(Y, axis=1)[:, :2]) ** 2).sum(axis=1)   # RPS cu ordinea 1 < X < 2
    tot = d["hg"] + d["ag"]
    d["o25_hit"] = ((d["o25"] > 0.5) == (tot > 2.5)).astype(float)
    d["btts_hit"] = ((d["btts"] > 0.5) == ((d["hg"] > 0) & (d["ag"] > 0))).astype(float)
    d["score_hit"] = (d["score"] == d["hg"].astype(int).astype(str) + "-" + d["ag"].astype(int).astype(str)).astype(float)
    d["main_hit"] = [_pick_hit(c, a, b) for c, a, b in zip(d["pick_main"], d["hg"], d["ag"])]
    d["goals_hit"] = [_pick_hit(c, a, b) for c, a, b in zip(d["pick_goals"], d["hg"], d["ag"])]
    d["kindc"] = [ci.confidence_kind(c) for c in d["comp"]]
    return d


# ---------------------------------------------------------------------------
# export public al istoricului (doar predicțiile «forward», făcute înainte de meci)
# ---------------------------------------------------------------------------
EXPORT_COLUMNS = ["date", "time", "competition", "home", "away", "made_at_utc", "first_made_at_utc", "n_updates",
                  "p_home", "p_draw", "p_away", "pick_1x2", "pred_score", "p_over25", "p_btts", "pick_main", "pick_main_p",
                  "home_goals", "away_goals", "result_1x2", "hit_1x2", "hit_over25", "hit_btts", "hit_main"]


def export_public(ledger: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """Un rând pe meci, doar predicții «forward» (scrise înainte de meci; NU și reconstituirile «retro»): ultima actualizare dinainte de meci
    (cea evaluată), prima oră la care a fost scrisă, câte actualizări a avut, probabilitățile, pronosticurile și, dacă meciul s-a jucat,
    rezultatul și dacă a ieșit. `competition` e codul intern (CL, EL, ECL, LEAGUE_ENG ...). Valorile lipsă sunt None."""
    if ledger.empty or ev.empty:
        return dict(cols=EXPORT_COLUMNS, rows=[])
    fw = ledger[ledger["kind"] == "forward"]
    if fw.empty:
        return dict(cols=EXPORT_COLUMNS, rows=[])
    first = fw.groupby("mid")["made_at"].min()
    cnt = fw.groupby("mid").size()
    last = ev[ev["kind"] == "forward"].copy()
    hits = with_outcomes(ev)
    hcols = hits[["mid", "x12", "o25_hit", "btts_hit", "main_hit"]].set_index("mid") if len(hits) else pd.DataFrame()
    rows = []
    for r in last.sort_values(["date", "t", "home"]).itertuples(index=False):
        done = bool(r.done)
        h = hcols.loc[r.mid] if (done and len(hcols) and r.mid in hcols.index) else None
        pm = ["H", "D", "A"][int(np.argmax([r.p_h, r.p_d, r.p_a]))]
        g = lambda v: None if (h is None or pd.isna(v)) else int(v)                                         # noqa: E731
        rows.append([r.date, r.t or None, r.comp, r.home, r.away, r.made_at, first.get(r.mid), int(cnt.get(r.mid, 1)),
                     round(float(r.p_h), 4), round(float(r.p_d), 4), round(float(r.p_a), 4), {"H": "1", "D": "X", "A": "2"}[pm], r.score,
                     round(float(r.o25), 4), round(float(r.btts), 4), r.pick_main or None,
                     None if (r.pick_main_p == "" or pd.isna(r.pick_main_p)) else round(float(r.pick_main_p), 4),
                     int(r.hg) if done else None, int(r.ag) if done else None, {"H": "1", "D": "X", "A": "2"}.get(r.res) if done else None,
                     g(h["x12"]) if h is not None else None, g(h["o25_hit"]) if h is not None else None,
                     g(h["btts_hit"]) if h is not None else None, g(h["main_hit"]) if h is not None else None])
    return dict(cols=EXPORT_COLUMNS, rows=rows)


def export_csv_text(exp: dict) -> str:
    """CSV (virgulă, ghilimele unde trebuie, valori lipsă = gol) din `export_public`."""
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(exp["cols"])
    for r in exp["rows"]:
        w.writerow(["" if v is None else v for v in r])
    return buf.getvalue()


# ---------------------------------------------------------------------------
# rezumate
# ---------------------------------------------------------------------------
def wilson(k: float, n: int, z: float = 1.96):
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((c - s) / den, 4), round((c + s) / den, 4)]


def _rate(s: pd.Series) -> dict | None:
    v = s.dropna()
    return None if v.empty else dict(n=int(len(v)), hit=round(float(v.mean()), 4), ci=wilson(float(v.sum()), int(len(v))))


def summarize(d: pd.DataFrame) -> dict:
    """Cifre pe un grup de meciuri rezolvate (iesite din `with_outcomes`)."""
    if d.empty:
        return dict(n=0)
    return dict(n=int(len(d)), x12=_rate(d["x12"]), x12_model=_rate(d["x12_model"]), n_market=int((d["cal"] == 2).sum()),
                base_home=round(float(d["base_home"].mean()), 4), score=_rate(d["score_hit"]),
                main=_rate(d["main_hit"]), goals=_rate(d["goals_hit"]), o25=_rate(d["o25_hit"]), btts=_rate(d["btts_hit"]),
                log_loss=round(float(d["ll"].mean()), 4), log_loss_raw=round(float(d["ll_raw"].mean()), 4),
                rps=round(float(d["rps"].mean()), 4), brier=round(float(d["brier"].mean()), 4))


def daily(d: pd.DataFrame, kind: str, last_days: int = 90) -> list[dict]:
    g = d[d["kind"] == kind]
    out = []
    for day, grp in g.groupby("date"):
        s = summarize(grp)
        out.append(dict(d=day, kind=kind, n=s["n"], x12=s["x12"]["hit"], base=s["base_home"],
                        main=s["main"], goals=s["goals"], o25=s["o25"]["hit"] if s["o25"] else None, btts=s["btts"]["hit"] if s["btts"] else None))
    out.sort(key=lambda r: r["d"])
    return out[-last_days:]


def week_start(day: str) -> str:
    """Luni din săptămâna zilei (săptămâna ISO, luni–duminică), ca AAAA-LL-ZZ."""
    d = pd.Timestamp(day)
    return (d - pd.Timedelta(days=int(d.dayofweek))).date().isoformat()


BIAS_MIN_N = 30      # sub atâtea meciuri pe ligă nu spun nimic despre tendința modelului


def league_bias(d: pd.DataFrame) -> dict | None:
    """Tendința modelului pe un grup (o ligă): probabilitatea medie spusă minus cât a ieșit, pentru gazdă / egal / oaspete și Peste 2.5.
    Diferența se măsoară cu eroarea standard a mediei (Bernoulli): «semnificativ» = |dif| > 1.96 × eroarea standard, doar de la `BIAS_MIN_N` meciuri.
    Atenție: la 4 piețe pe ligă, la 8 ligi, e normal ca 1–2 din ele să iasă «semnificative» din întâmplare; nu e o dovadă că modelul greșește acolo."""
    n = int(len(d))
    if n < BIAS_MIN_N:
        return None
    tot = d["hg"] + d["ag"]
    out = {}
    for key, p, y in (("H", d["p_h"], d["res"] == "H"), ("D", d["p_d"], d["res"] == "D"), ("A", d["p_a"], d["res"] == "A"), ("O25", d["o25"], tot > 2.5)):
        p, y = p.to_numpy(float), y.to_numpy(float)
        diff = float(p.mean() - y.mean())
        se = float(math.sqrt(max(p.mean() * (1 - p.mean()), 1e-9) / n))
        out[key] = dict(pred=round(float(p.mean()), 4), act=round(float(y.mean()), 4), diff=round(diff, 4), sig=bool(abs(diff) > 1.96 * se))
    return dict(n=n, markets=out)


def by_league(d: pd.DataFrame, kind: str) -> dict:
    """Pe competiție (cheia internă: CL, EL, ECL, LEAGUE_ENG ...): rezumatul obișnuit + tendința modelului. Doar rândurile de felul `kind`."""
    g = d[d["kind"] == kind]
    return {c: dict(summarize(grp), bias=league_bias(grp)) for c, grp in g.groupby("comp")} if len(g) else {}


def by_week(d: pd.DataFrame, kind: str, last_weeks: int = 16) -> list[dict]:
    """Pe săptămâni (luni–duminică): rezumatul obișnuit + cât a ieșit pe fiecare competiție din acea săptămână (`comps`: {comp: [ieșite, meciuri]}
    la 1X2). `last_weeks` cele mai recente săptămâni, în ordine cronologică."""
    g = d[d["kind"] == kind].copy()
    if g.empty:
        return []
    g["wk"] = [week_start(x) for x in g["date"]]
    out = []
    for wk, grp in g.groupby("wk"):
        row = dict(w=wk, **summarize(grp))
        row["comps"] = {c: [int(x.sum()), int(len(x))] for c, x in ((c, gg["x12"]) for c, gg in grp.groupby("comp"))}
        out.append(row)
    out.sort(key=lambda r: r["w"])
    return out[-last_weeks:]


def reliability(d: pd.DataFrame, bins=(0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01)) -> dict:
    """Cât de des iese ce spune modelul: 1X2 (probabilitatea favoritului vs a ieșit favoritul) și Peste 2.5 (p vs a ieșit Peste)."""
    out: dict = {}
    if d.empty:
        return out
    P = d[["p_h", "p_d", "p_a"]].to_numpy(float)
    conf = P.max(axis=1)
    tot = d["hg"] + d["ag"]
    for name, p, hit in (("x12", conf, d["x12"].to_numpy(float)), ("o25", d["o25"].to_numpy(float), (tot > 2.5).to_numpy(float))):
        rows = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (p >= lo) & (p < hi)
            if m.sum() >= 5:
                rows.append(dict(lo=lo, hi=min(hi, 1.0), n=int(m.sum()), pred=round(float(p[m].mean()), 4), act=round(float(hit[m].mean()), 4)))
        out[name] = rows
    return out


def markets(d: pd.DataFrame) -> list[dict]:
    """Pe fiecare cod de pronostic (1, 2, 1X, X2, Peste 2.5...): câte, probabilitatea medie spusă, cât a ieșit."""
    rows = []
    if d.empty:
        return rows
    for col_c, col_p, col_h in (("pick_main", "pick_main_p", "main_hit"), ("pick_goals", "pick_goals_p", "goals_hit")):
        g = d[(d[col_c] != "") & d[col_h].notna()]
        for code, grp in g.groupby(col_c):
            rows.append(dict(code=code, n=int(len(grp)), p=round(float(pd.to_numeric(grp[col_p]).mean()), 4), hit=round(float(grp[col_h].mean()), 4)))
    return sorted(rows, key=lambda r: -r["n"])


# ---------------------------------------------------------------------------
# învățare: recalibrare cu poartă
# ---------------------------------------------------------------------------
def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _apply3(theta: np.ndarray, P: np.ndarray) -> np.ndarray:
    a, bd, ba = theta
    z = a * np.log(np.clip(P, 1e-6, 1)) + np.array([0.0, bd, ba])
    return _softmax(z)


def _fit3(P: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    ar = np.arange(len(y))

    def f(th):
        q = _apply3(th, P)
        return -np.log(np.clip(q[ar, y], 1e-9, 1)).sum() + ridge * ((th[0] - 1) ** 2 + th[1] ** 2 + th[2] ** 2)
    return minimize(f, np.array([1.0, 0.0, 0.0]), method="L-BFGS-B", bounds=[(0.3, 2.0), (-1.0, 1.0), (-1.0, 1.0)]).x


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _apply2(theta: np.ndarray, p: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(theta[0] * _logit(p) + theta[1])))


def _fit2(p: np.ndarray, y: np.ndarray, ridge: float = RIDGE) -> np.ndarray:
    def f(th):
        q = np.clip(_apply2(th, p), 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum() + ridge * ((th[0] - 1) ** 2 + th[1] ** 2)
    return minimize(f, np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.3, 2.0), (-1.0, 1.0)]).x


def _ll3(q, y):
    return -np.log(np.clip(q[np.arange(len(y)), y], 1e-9, 1))


def _ll2(q, y):
    q = np.clip(q, 1e-9, 1 - 1e-9)
    return -(y * np.log(q) + (1 - y) * np.log(1 - q))


def walk_forward_gate(raw, y, order, fit, apply, loss, folds: int = 5, n_min: int = MIN_N_LEARN, n_eval_min: int = MIN_N_EVAL) -> dict:
    """Antrenează pe trecut, testează pe viitor (cronologic, fereastră care crește). `raw`: probabilitățile brute; `order`: ordinea cronologică.
    Trece poarta doar dacă diferența medie de log-loss (brut − recalibrat) are limita de jos a intervalului 95% peste zero."""
    n = len(y)
    out = dict(n=int(n), n_eval=0, delta=None, ci=None, passed=False, reason="")
    if n < n_min:
        out["reason"] = f"prea puține meciuri cu rezultat ({n} din {n_min} necesare)"
        return out
    idx = np.asarray(order)
    raw, y = raw[idx], y[idx]
    start = max(int(0.4 * n), 100)
    cuts = np.linspace(start, n, folds + 1).astype(int)
    deltas = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b <= a:
            continue
        th = fit(raw[:a], y[:a])
        deltas.append(loss(raw[a:b], y[a:b]) - loss(apply(th, raw[a:b]), y[a:b]))
    d = np.concatenate(deltas) if deltas else np.array([])
    out["n_eval"] = int(len(d))
    if len(d) < n_eval_min:
        out["reason"] = f"prea puține meciuri de test ({len(d)} din {n_eval_min})"
        return out
    mean, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    out["delta"], out["ci"] = round(mean, 5), [round(mean - 1.96 * se, 5), round(mean + 1.96 * se, 5)]
    out["passed"] = out["ci"][0] > 0
    out["reason"] = ("îmbunătățire validată cronologic" if out["passed"] else
                     ("fără îmbunătățire demonstrată (intervalul 95% include zero)" if mean >= 0 else "recalibrarea a ieșit mai rău decât modelul brut"))
    return out


class Calibration:
    """Rezultatul învățării pe un tip de competiție: ce piețe sunt recalibrate (cele care au trecut poarta) și cu ce parametri."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.theta: dict[str, np.ndarray] = {}
        self.gates: dict[str, dict] = {}

    @property
    def active(self) -> bool:
        return bool(self.theta)

    def report(self) -> dict:
        return dict(kind=self.kind, active=self.active,
                    markets={k: dict(self.gates[k], theta=([round(float(x), 4) for x in self.theta[k]] if k in self.theta else None)) for k in self.gates})


def learn(ev: pd.DataFrame) -> dict[str, Calibration]:
    """`ev`: rânduri rezolvate (cu `with_outcomes`). Un `Calibration` pe tip de competiție (cup / league / euro2), folosind probabilitățile BRUTE."""
    out: dict[str, Calibration] = {}
    for kind in ("cup", "league", "euro2"):
        g = ev[ev["kindc"] == kind].sort_values("date") if len(ev) else ev
        cal = Calibration(kind)
        out[kind] = cal
        if g.empty:
            for mk in ("x12", "o25", "btts"):
                cal.gates[mk] = dict(n=0, n_eval=0, delta=None, ci=None, passed=False, reason="niciun meci cu rezultat în registru")
            continue
        order = np.arange(len(g))                          # deja cronologic
        y3 = g["res"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        R = g[["r_h", "r_d", "r_a"]].to_numpy(float)
        tot = (g["hg"] + g["ag"]).to_numpy()
        yo = (tot > 2.5).astype(float)
        yb = ((g["hg"] > 0) & (g["ag"] > 0)).to_numpy(float)
        specs = {"x12": (R, y3, _fit3, _apply3, _ll3), "o25": (g["r_o25"].to_numpy(float), yo, _fit2, _apply2, _ll2),
                 "btts": (g["r_btts"].to_numpy(float), yb, _fit2, _apply2, _ll2)}
        for mk, (raw, y, fit, app, loss) in specs.items():
            gate = walk_forward_gate(raw, y, order, fit, app, loss)
            cal.gates[mk] = gate
            if gate["passed"]:
                cal.theta[mk] = fit(raw, y)
    return out


def ipf(M: np.ndarray, q: np.ndarray, q_o25: float, q_btts: float, iters: int = 80, tol: float = 1e-7) -> np.ndarray:
    """Re-ponderează matricea de scor (cât mai puțin) ca marginalele ei să fie exact: 1X2 = q, P(peste 2.5) = q_o25, P(BTTS) = q_btts."""
    M = np.asarray(M, float).copy()
    M /= M.sum()
    i, j = np.indices(M.shape)
    classes = [i > j, i == j, i < j]
    over, btts = (i + j) >= 3, (i > 0) & (j > 0)
    sets = [(classes, list(q)), ([over, ~over], [q_o25, 1 - q_o25]), ([btts, ~btts], [q_btts, 1 - q_btts])]
    for _ in range(iters):
        err = 0.0
        for masks, targets in sets:
            for mk, t in zip(masks, targets):
                cur = M[mk].sum()
                if cur > 0:
                    M[mk] *= t / cur
            M /= M.sum()
        err = max(abs(M[classes[k]].sum() - q[k]) for k in range(3)) + abs(M[over].sum() - q_o25) + abs(M[btts].sum() - q_btts)
        if err < tol:
            break
    return M


def apply_calibration(row: pd.Series, mat: pd.DataFrame, cal: Calibration | None) -> tuple[pd.Series, pd.DataFrame, dict | None]:
    """Aplică recalibrarea unui meci: întoarce (rând nou, matrice nouă, brut) unde `brut` = probabilitățile dinainte (sau None dacă nu s-a schimbat nimic)."""
    if cal is None or not cal.active:
        return row, mat, None
    p0 = np.array([row["ProbHome"], row["ProbDraw"], row["ProbAway"]], float)
    o0, b0 = float(row["ProbOver2.5"]), float(row["ProbBTTS"])
    q = _apply3(cal.theta["x12"], p0[None, :])[0] if "x12" in cal.theta else p0
    qo = float(_apply2(cal.theta["o25"], np.array([o0]))[0]) if "o25" in cal.theta else o0
    qb = float(_apply2(cal.theta["btts"], np.array([b0]))[0]) if "btts" in cal.theta else b0
    M = ipf(mat.to_numpy(), q, qo, qb)
    new = mat.copy()
    new.iloc[:, :] = M
    r = row.copy()
    r["ProbHome"], r["ProbDraw"], r["ProbAway"] = q
    k = int(np.argmax(q))
    r["PredictedResult"] = OUTS[k]
    r["Confidence"] = float(q.max())
    r["ConfidenceLabel"] = ci.confidence_label(float(q.max()), ci.confidence_kind(r["Competition"]))
    r["P_1X"], r["P_X2"], r["P_12"] = q[0] + q[1], q[1] + q[2], q[0] + q[2]
    for col, fair in (("FairOddsHome", q[0]), ("FairOddsDraw", q[1]), ("FairOddsAway", q[2])):
        if col in r.index:
            r[col] = round(1.0 / fair, 2)
    h, a = most_likely_score_for_outcome(new, r["PredictedResult"])
    r["PredictedScore"], r["ScoreProb"] = f"{h}-{a}", float(M[h, a])
    r["ProbOver1.5"] = market_probabilities(new, 1.5)["over_1.5"]
    r["ProbOver2.5"], r["ProbBTTS"] = market_probabilities(new, 2.5)["over_2.5"], market_probabilities(new, 2.5)["btts_yes"]
    r["ProbOver3.5"] = market_probabilities(new, 3.5)["over_3.5"]
    return r, new, dict(p=[float(x) for x in p0], o25=o0, btts=b0)


# ---------------------------------------------------------------------------
# secțiunea «history» din payload
# ---------------------------------------------------------------------------
def build_history(ledger: pd.DataFrame, results: pd.DataFrame, cals: dict[str, Calibration] | None, report: dict | None = None) -> dict:
    ev = resolve(ledger, results)
    d = with_outcomes(ev)
    fwd, retro = d[d["kind"] == "forward"], d[d["kind"] == "retro"]
    pend = ev[(~ev["done"]) & (ev["kind"] == "forward")]
    first_fwd = ledger.loc[ledger["kind"] == "forward", "made_at"].min() if (ledger["kind"] == "forward").any() else None
    by_comp = {k: summarize(g) for k, g in fwd.groupby("comp")} if len(fwd) else {}
    return dict(
        ledger=dict(snapshots=int(len(ledger)), matches=int(ledger["mid"].nunique()) if len(ledger) else 0, forward_resolved=int(len(fwd)),
                    forward_pending=int(len(pend)), retro_resolved=int(len(retro)), first_forward=first_fwd, update=report or {}),
        forward=summarize(fwd), retro=summarize(retro),
        daily_forward=daily(d, "forward"), daily_retro=daily(d, "retro"),
        reliability_forward=reliability(fwd), reliability_retro=reliability(retro),
        markets_forward=markets(fwd), markets_retro=markets(retro), by_comp=by_comp,
        leagues=dict(forward=by_league(d, "forward"), retro=by_league(d, "retro")),
        weekly=dict(forward=by_week(d, "forward"), retro=by_week(d, "retro")),
        learning=dict(min_n=MIN_N_LEARN, kinds={k: c.report() for k, c in (cals or {}).items()}),
        export=export_public(ledger, ev),
    )
