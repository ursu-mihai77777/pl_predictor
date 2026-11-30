"""
stats_site.py -- statisticile de meci (cornere, cartonașe, suturi, faulturi) pentru pagină: panou pe meci, «Statistici propuse» ale zilei și bilanț forward.

Ce face (README 8.22):
  * citește istoricul de statistici (Matches.csv, 5 campionate, 2005–2026; descărcat o dată în cache) + sezonul curent de la football-data.co.uk (dacă are coloanele),
    rulează modelul din `stats_markets.py` și produce, pentru meciurile de campionat de jucat, probabilități recalibrate pe liniile Peste/Sub și «mai multe decât adversarul»;
  * arată DOAR piețele pe care backtestul din `stats_experiment.json` le-a găsit mai bune decât media ligii, cu nota lor («bun / moderat / slab») și cu cât au ieșit în test;
  * propune zilnic cele mai sigure (cel mult `PICK_PER_DAY`), cu reguli fixe, le scrie într-un registru append-only (`stats_ledger.csv`, doar dinainte de meci) și le evaluează
    când apar statisticile meciului.
Ce NU face: nu are cote pentru aceste piețe, deci nu poate spune dacă «bat casa»; nu merge pe cupe europene (n-am statistici de acolo); statisticile sezonului curent vin din
fișierele football-data pe care din sandbox nu le-am putut citi (parserul e testat pe date făcute de mână). Orice eșec e raportat în `stats.report`, iar pagina rămâne fără panou.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import cups_history as ch
import odds_data as od
import stats_markets as sm

REF_NAME = "stats_experiment.json"
PICK_MIN_P = 0.72            # probabilitatea minimă (recalibrată) a părții alese
PICK_MIN_LIFT = 0.06         # cât peste frecvența generală a acelei părți trebuie să fie (altfel pontul e doar «evident»: ex. «sub 5,5 cartonașe»)
PICK_PER_DAY = 6
GRADE_GOOD, GRADE_OK = 0.04, 0.015      # diferența de log-loss față de media ligii (nats/meci): «bun» ≥ 0,04, «moderat» ≥ 0,015, altfel «slab»
CAL_YEARS = 4                # recalibrarea se ajustează pe ultimele atâtea sezoane de predicții «walk-forward»
LEDGER_NAME = "stats_ledger.csv"
LEDGER_COLUMNS = ["key", "mid", "date", "t", "comp", "home", "away", "made_at", "stat", "line", "side", "p", "freq", "grade"]
SIDE_TXT = {"over": "Peste", "under": "Sub"}


def load_reference(path=None) -> dict | None:
    p = Path(path) if path else Path(__file__).resolve().parent / REF_NAME
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def grade(d_ll: float) -> str:
    return "bun" if d_ll >= GRADE_GOOD else ("moderat" if d_ll >= GRADE_OK else "slab")


def _hit70(item: dict):
    pk = (item.get("picks") or {}).get("0.70")
    return dict(n=pk["n"], hit=pk["hit"], avg_p=pk["avg_p"]) if pk else None


def slim_reference(ref: dict | None) -> dict | None:
    """Din rezultatul backtestului, doar ce afișează pagina: pe piață (statistică × linie): frecvența, câștigul față de media ligii, nota, cât a ieșit când modelul era sigur ≥ 70%."""
    if not ref:
        return None
    out = dict(test_from=ref["meta"]["test_from"], stats={}, market=ref.get("market", {}))
    for s, ev in ref["stats"].items():
        item = dict(label=ev["label"], n_test=ev["n_test"], mean=ev["mean_total"], lines={})
        for L, it in ev["lines"].items():
            item["lines"][L] = dict(freq=it["freq"], d_ll=it["d_ll"]["mean"], ci=it["d_ll"]["ci"], slope=it["calib_slope"], verdict=it["verdict"],
                                    grade=grade(it["d_ll"]["mean"]) if it["verdict"] == "real" else "slab", hit70=_hit70(it))
        if "home_more" in ev:
            it = ev["home_more"]
            item["more"] = dict(freq=it["freq"], d_ll=it["d_ll"]["mean"], ci=it["d_ll"]["ci"], slope=it["calib_slope"], verdict=it["verdict"],
                                grade=grade(it["d_ll"]["mean"]) if it["verdict"] == "real" else "slab", hit70=_hit70(it))
        out["stats"][s] = item
    return out


# ---------------------------------------------------------------------------
# date
# ---------------------------------------------------------------------------
def build_frame(history: pd.DataFrame | None, current: pd.DataFrame | None) -> pd.DataFrame | None:
    """Istoricul (Matches.csv legat de registru) + sezonul curent (football-data), fără dubluri: sezonul curent are prioritate. Doar rânduri cu statisticile necesare."""
    parts = [x for x in (history, current) if x is not None and len(x)]
    if not parts:
        return None
    cols = ["Date", "Competition", "HomeId", "AwayId"] + od.STAT_COLS + ["FTHome", "FTAway"]
    fr = pd.concat([p.reindex(columns=cols) for p in parts], ignore_index=True)
    fr["_has"] = fr[["HomeCorners", "AwayCorners"]].notna().all(axis=1)            # la dubluri rămâne rândul cu statistici (cel mai recent dintre ele)
    fr = fr.sort_values("_has", kind="stable").drop_duplicates(subset=["Date", "HomeId", "AwayId"], keep="last").drop(columns="_has")
    fr = fr.sort_values("Date", kind="stable").reset_index(drop=True)
    return sm.add_cards(fr)


def _stat_cols(stat: str):
    return sm.STATS[stat][0], sm.STATS[stat][1]


def fit_models(frame: pd.DataFrame, ref: dict, log=print) -> dict:
    """Pentru fiecare statistică: starea modelului după toate meciurile + recalibrări pe linii, ajustate pe ultimele `CAL_YEARS` sezoane (predicții walk-forward).
    Întoarce {stat: {model, params, cal: {linie: (a, b)}, cal_more, n_cal}}; statisticile fără parametri în referință sau fără destule date lipsesc."""
    out = {}
    last = frame["Date"].max()
    win_from = last - pd.Timedelta(days=int(365.25 * CAL_YEARS))
    for stat, ev in ref["stats"].items():
        hc, ac = _stat_cols(stat)
        if stat not in sm.STATS or hc not in frame or frame[hc].notna().sum() < 2000:
            continue
        p = ev["params"]
        try:
            w, model = sm.walk(frame, stat, p["d"], p["k"], league_col="Competition", home_col="HomeId", away_col="AwayId", date_col="Date", return_model=True)
        except Exception as ex:
            log(f"statistici {stat}: model eșuat ({type(ex).__name__}: {ex})")
            continue
        ok = (frame["Date"] >= win_from).to_numpy() & np.isfinite(w["lam_h"].to_numpy()) & frame[hc].notna().to_numpy() & frame[ac].notna().to_numpy()
        tot = (frame[hc] + frame[ac]).to_numpy(float)[ok]
        mean = (w["lam_h"] + w["lam_a"]).to_numpy()[ok]
        cal = {}
        for L in ev["lines"]:
            cal[L] = sm.fit_calibrator(sm.nb_sf(float(L), mean, p["r"]), (tot > float(L)).astype(float))
        cal_more = None
        if "home_more" in ev:
            xh, xa = frame[hc].to_numpy(float)[ok], frame[ac].to_numpy(float)[ok]
            ne = xh != xa
            if ne.sum() > 300:
                cm = sm.home_more_cond(w["lam_h"].to_numpy()[ok][ne], w["lam_a"].to_numpy()[ok][ne], p["r_side"])
                cal_more = sm.fit_calibrator(cm, (xh[ne] > xa[ne]).astype(float))
        out[stat] = dict(model=model, params=p, cal=cal, cal_more=cal_more, n_cal=int(ok.sum()))
    return out


def predict_match(models: dict, ref: dict, comp: str, hid: str, aid: str) -> dict | None:
    """{stat: {lam: [h, a], L: {linie: P(Peste)}, more: P(gazdele > oaspeții | nu e egalitate) sau None}} pentru piețele cu notă ≥ moderat; None dacă nu e nimic de arătat."""
    res = {}
    for stat, m in models.items():
        ev = ref["stats"][stat]
        pr = m["model"].predict(comp, hid, aid)
        if pr is None:
            continue
        lh, la = pr
        item = dict(lam=[round(float(lh), 2), round(float(la), 2)], L={}, more=None)
        for L, it in ev["lines"].items():
            if it["verdict"] != "real":
                continue
            p = float(sm.apply_calibrator(np.array([sm.nb_sf(float(L), lh + la, m["params"]["r"])]), m["cal"].get(L))[0])
            item["L"][L] = round(p, 4)
        if "home_more" in ev and ev["home_more"]["verdict"] == "real":
            p = float(sm.apply_calibrator(np.array([sm.home_more_cond(lh, la, m["params"]["r_side"])]), m["cal_more"])[0])
            item["more"] = round(p, 4)
        if item["L"] or item["more"] is not None:
            res[stat] = item
    return res or None


# ---------------------------------------------------------------------------
# propuneri + registru
# ---------------------------------------------------------------------------
def _done(m: dict) -> bool:
    """Meci jucat sau din trecut fără rezultat: nu primește panou și nu e propus."""
    return bool(m.get("played") or m.get("res") or m.get("asof") or m.get("missing_result"))


def _names(m: dict) -> tuple[str, str]:
    if "hn" in m:
        return m["hn"], m["an"]
    return m["h"]["name"], m["a"]["name"]


def _g(item: dict) -> str:
    """Nota unei piețe din backtest (referința brută): «slab» dacă n-a trecut testul sau câștigul față de media ligii e mic."""
    return grade(item["d_ll"]["mean"]) if item.get("verdict") == "real" else "slab"


def candidate_picks(m: dict, ref: dict) -> list[dict]:
    """Toate alegerile posibile ale unui meci cu `m['st']`: partea mai probabilă a fiecărei piețe cu notă ≥ moderat, cu p ≥ PICK_MIN_P și avans ≥ PICK_MIN_LIFT peste frecvența ei generală."""
    out = []
    for stat, it in (m.get("st") or {}).items():
        ev = ref["stats"][stat]
        label = ev["label"]
        for L, p_over in it["L"].items():
            r = ev["lines"][L]
            g = _g(r)
            if g == "slab":
                continue
            for side, p, freq in (("over", p_over, r["freq"]), ("under", 1 - p_over, 1 - r["freq"])):
                if p >= PICK_MIN_P and p - freq >= PICK_MIN_LIFT:
                    out.append(dict(stat=stat, line=float(L), side=side, text=f"{label}: {SIDE_TXT[side]} {L}", p=float(p), freq=float(freq), grade=g, ref=_hit70(r)))
        if it.get("more") is not None and "home_more" in ev and _g(ev["home_more"]) != "slab":
            r = ev["home_more"]
            for side, p, freq in (("home", it["more"], r["freq"]), ("away", 1 - it["more"], 1 - r["freq"])):
                if p >= PICK_MIN_P and p - freq >= PICK_MIN_LIFT:
                    out.append(dict(stat=stat, line=None, side=side, text=f"{label}: mai multe la {'gazde' if side == 'home' else 'oaspeți'} decât la adversar", p=float(p),
                                    freq=float(freq), grade=_g(r), ref=_hit70(r)))
    return out


def choose_picks(matches: list[dict], ref: dict, existing: pd.DataFrame, now, per_day: int = PICK_PER_DAY) -> list[dict]:
    """Propunerile NOI ale zilelor de azi încolo: cel mult una pe meci (cea cu p cea mai mare), cel mult `per_day` pe zi (cele deja scrise în registru se numără și ele),
    doar înainte de meci (aceeași regulă ca registrul de predicții)."""
    have_mid = set(existing["mid"]) if len(existing) else set()
    n_day = existing.groupby("date").size().to_dict() if len(existing) else {}
    cands = []
    for m in matches:
        if _done(m) or m["id"] in have_mid or not m.get("st"):
            continue
        if not ch.is_prematch(now, m["date"], m.get("t")):
            continue
        c = candidate_picks(m, ref)
        if not c:
            continue
        best = max(c, key=lambda x: (x["p"], x["p"] - x["freq"]))
        hn, an = _names(m)
        cands.append(dict(best, mid=m["id"], date=m["date"], t=m.get("t") or "", comp=m["comp"], home=hn, away=an))
    cands.sort(key=lambda x: (x["date"], -x["p"]))
    out = []
    for c in cands:
        if n_day.get(c["date"], 0) >= per_day:
            continue
        n_day[c["date"]] = n_day.get(c["date"], 0) + 1
        out.append(c)
    return out


def load_ledger(path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=LEDGER_COLUMNS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in LEDGER_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    for c in ("p", "freq"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[LEDGER_COLUMNS]


def append_ledger(path, picks: list[dict], now) -> int:
    if not picks:
        return 0
    rows = [dict(key=f"{x['mid']}|{x['stat']}|{'' if x['line'] is None else x['line']}|{x['side']}", mid=x["mid"], date=x["date"], t=x["t"], comp=x["comp"], home=x["home"],
                 away=x["away"], made_at=pd.Timestamp(now).strftime("%Y-%m-%dT%H:%M"), stat=x["stat"], line="" if x["line"] is None else x["line"], side=x["side"],
                 p=round(x["p"], 4), freq=round(x["freq"], 4), grade=x["grade"]) for x in picks]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows)[LEDGER_COLUMNS].to_csv(p, mode="a", header=not (p.exists() and p.stat().st_size > 0), index=False)
    return len(rows)


def resolve(ledger: pd.DataFrame, frame: pd.DataFrame | None) -> pd.DataFrame:
    """Adaugă coloana `hit` (True / False / None dacă statisticile meciului nu sunt încă în date; pentru «mai multe» egalitatea nu se numără: None cu `void`)."""
    led = ledger.copy()
    led["hit"] = None
    led["void"] = False
    if frame is None or not len(led):
        return led
    idx: dict[tuple, list] = {}
    for r in frame.itertuples(index=False):
        idx.setdefault((r.HomeId, r.AwayId), []).append(r)
    for i, r in led.iterrows():
        parts = str(r["mid"]).split("|")
        if len(parts) < 4:
            continue
        d = pd.Timestamp(r["date"])
        best = None
        for fr in idx.get((parts[2], parts[3]), []):
            gap = abs((pd.Timestamp(fr.Date) - d).days)
            if gap <= 1 and (best is None or gap < best[0]):
                best = (gap, fr)
        if best is None:
            continue
        hc, ac = _stat_cols(r["stat"])
        xh, xa = getattr(best[1], hc, np.nan), getattr(best[1], ac, np.nan)
        if not (np.isfinite(xh) and np.isfinite(xa)):
            continue
        if r["side"] in ("home", "away"):
            if xh == xa:
                led.at[i, "void"] = True
                continue
            led.at[i, "hit"] = bool((xh > xa) == (r["side"] == "home"))
        else:
            L = float(r["line"])
            led.at[i, "hit"] = bool((xh + xa > L) == (r["side"] == "over"))
    return led


def summarize(led: pd.DataFrame) -> dict:
    done = led[led["hit"].notna()] if len(led) else led
    out = dict(n=int(len(led)), n_done=int(len(done)), n_void=int(led["void"].sum()) if len(led) else 0, hit=None, avg_p=None, by_stat={})
    if len(done):
        out["hit"] = float(done["hit"].astype(float).mean())
        out["avg_p"] = float(done["p"].mean())
        for s, g in done.groupby("stat"):
            out["by_stat"][s] = dict(n=int(len(g)), hit=float(g["hit"].astype(float).mean()), avg_p=float(g["p"].mean()))
    return out


# ---------------------------------------------------------------------------
# ansamblu
# ---------------------------------------------------------------------------
def build(matches: list[dict], registry, current_odds: pd.DataFrame | None, cache_dir, history_dir, now, today, ref: dict | None = None,
          history_df: pd.DataFrame | None = None, log=print) -> dict:
    """Adaugă `m['st']` în `matches` (meciurile de campionat de jucat) și întoarce `payload['stats']`. Nu ridică erori: la eșec întoarce {error: ...} și lasă meciurile cum sunt.
    `history_df`: istoricul deja citit (pentru teste; altfel se descarcă Matches.csv în `cache_dir`)."""
    ref = ref if ref is not None else load_reference()
    if not ref:
        return dict(error=f"nu găsesc {REF_NAME} (backtestul statisticilor): fără el nu arăt statistici")
    rep = dict(history_rows=0, current_rows=0, frame_rows=0, history_last=None, models=[], notes=[])
    try:
        hist = history_df
        if hist is None:
            path = od.fetch_matches_odds(cache_dir)
            hist, hrep = od.load_matches_odds(path, registry)
            rep["history_rows"] = int(len(hist))
            rep["history_last"] = hrep.get("last")
        else:
            rep["history_rows"] = int(len(hist))
        cur = current_odds
        if cur is not None and len(cur):
            have = cur[cur[["HomeCorners", "AwayCorners"]].notna().all(axis=1)] if "HomeCorners" in cur else cur.iloc[0:0]
            rep["current_rows"] = int(len(have))
        frame = build_frame(hist, current_odds)
        if frame is None:
            return dict(error="nu am istoric de statistici (Matches.csv nu s-a putut descărca și nu e în cache)", report=rep)
        rep["frame_rows"] = int(len(frame))
        rep["frame_last"] = str(frame["Date"].max().date())
        models = fit_models(frame, ref, log=log)
        rep["models"] = sorted(models)
        if not models:
            return dict(error="niciun model de statistici nu s-a putut construi", report=rep)
    except Exception as ex:
        return dict(error=f"{type(ex).__name__}: {str(ex)[:200]}", report=rep)
    if rep["frame_last"] < str((pd.Timestamp(today) - pd.Timedelta(days=21)).date()):
        rep["notes"].append(f"ultimul meci cu statistici din date e din {rep['frame_last']}: sezonul curent nu s-a putut citi, deci echipele sunt la nivelul acelei date")
    n_st = 0
    for m in matches:
        if _done(m) or not m["comp"].startswith("LEAGUE_"):
            continue
        parts = m["id"].split("|")
        if len(parts) < 4:
            continue
        st = predict_match(models, ref, parts[1], parts[2], parts[3])
        if st:
            m["st"] = st
            n_st += 1
    rep["n_matches"] = n_st
    picks_by_day: dict[str, list] = {}
    ledger_sum = None
    if history_dir is not None:
        lp = Path(history_dir) / LEDGER_NAME
        led = load_ledger(lp)
        new = choose_picks(matches, ref, led, now)
        append_ledger(lp, new, now)
        led = resolve(load_ledger(lp), frame)
        ledger_sum = summarize(led)
        for r in led.to_dict("records"):
            if r["date"] >= str((pd.Timestamp(today) - pd.Timedelta(days=60)).date()):
                picks_by_day.setdefault(r["date"], []).append(dict(
                    mid=r["mid"], t=r["t"], comp=r["comp"], home=r["home"], away=r["away"], stat=r["stat"], line=(None if r["line"] in ("", None) else float(r["line"])), side=r["side"],
                    p=float(r["p"]), freq=float(r["freq"]), grade=r["grade"], hit=(None if r["hit"] is None or (isinstance(r["hit"], float) and np.isnan(r["hit"])) else bool(r["hit"])),
                    void=bool(r["void"]), text=_pick_text(r, ref)))
        for v in picks_by_day.values():
            v.sort(key=lambda x: (x["t"] or "99:99", -x["p"]))
        rep["new_picks"] = len(new)
    return dict(ref=slim_reference(ref), rules=dict(min_p=PICK_MIN_P, min_lift=PICK_MIN_LIFT, per_day=PICK_PER_DAY, good=GRADE_GOOD, ok=GRADE_OK, cal_years=CAL_YEARS),
                picks=picks_by_day, ledger=ledger_sum, report=rep)


def _pick_text(r: dict, ref: dict) -> str:
    label = ref["stats"][r["stat"]]["label"]
    if r["side"] in ("home", "away"):
        return f"{label}: mai multe la {'gazde' if r['side'] == 'home' else 'oaspeți'} decât la adversar"
    return f"{label}: {SIDE_TXT[r['side']]} {float(r['line']):g}"


def summary_lines(stats: dict | None) -> list[str]:
    if not stats:
        return []
    if stats.get("error"):
        return [f"Statistici: nu s-au calculat ({stats['error']})"]
    r = stats["report"]
    s = f"Statistici: {r['n_matches']} meciuri de campionat cu panou (modele: {', '.join(r['models'])}; istoric {r['frame_rows']} meciuri până la {r.get('frame_last')}; sezonul curent cu statistici: {r['current_rows']} rânduri)"
    out = [s] + [f"  ATENȚIE: {n}" for n in r.get("notes", [])]
    lg = stats.get("ledger")
    if lg:
        out.append(f"  Propuneri de statistici în registru: {lg['n']} ({lg['n_done']} cu rezultat" + (f", ieșit {lg['hit'] * 100:.0f}% față de {lg['avg_p'] * 100:.0f}% spus" if lg["hit"] is not None else "") + ")")
    return out
