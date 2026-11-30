"""
stats_experiment.py -- backtest cinstit al statisticilor de meci (cornere, cartonașe, suturi pe poartă, suturi, faulturi).

Două întrebări, cu date reale (Matches.csv = copie a football-data.co.uk, 5 campionate, 2005–2026):
  A. Ce piețe de statistici se pot prezice mai bine decât «media ligii» (aceeași distribuție, fără informație despre echipe)? Pentru fiecare piață (statistică × linie):
     diferența de log-loss față de media ligii (cu interval de încredere bootstrap), calibrare (pantă), și cât de des iese partea aleasă când modelul e sigur (≥ 60/65/70%).
  B. Ajută aceste statistici (diferența de suturi pe poartă, de cornere, etc.) să prezicem 1X2 / Peste-Sub 2.5 PESTE cotele Bet365? Test cu validare încrucișată pe sezoane
     (lasă un sezon pe dinafară), față de piață recalibrată, cu interval bootstrap și test de verosimilitate.

Reguli anti-scurgere: hiperparametrii (d, k, r) se aleg DOAR pe meciuri dinainte de 2019-07-01; evaluarea A e doar pe meciuri de după 2021-07-01 (după sezoanele fără public);
fiecare predicție folosește doar meciuri din zilele de dinainte.

Ce NU spune: nu am cote pentru cornere / cartonașe, deci «mai bun decât media ligii» NU înseamnă «mai bun decât casa» și nu e un semnal de pariat.
Rulare: python stats_experiment.py [--csv cale/Matches.csv] [--out stats_experiment.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import stats_markets as sm

DIVS = ["E0", "SP1", "I1", "D1", "F1"]
SELECT_FROM, SELECT_TO = pd.Timestamp("2010-07-01"), pd.Timestamp("2019-07-01")
TEST_FROM = pd.Timestamp("2021-07-01")
CAL_FROM = pd.Timestamp("2017-07-01")      # fereastra de recalibrare: [2017-07-01, 2021-07-01), strict înaintea testului
GRID_D, GRID_K = (0.90, 0.95, 0.98), (3.0, 8.0)
THRESH = (0.60, 0.65, 0.70)
USECOLS = ["Division", "MatchDate", "HomeTeam", "AwayTeam", "FTHome", "FTAway", "HomeShots", "AwayShots", "HomeTarget", "AwayTarget", "HomeFouls", "AwayFouls",
           "HomeCorners", "AwayCorners", "HomeYellow", "AwayYellow", "HomeRed", "AwayRed", "OddHome", "OddDraw", "OddAway", "Over25", "Under25"]


def load(csv_path) -> pd.DataFrame:
    d = pd.read_csv(csv_path, usecols=lambda c: c in USECOLS, low_memory=False)
    d = d[d["Division"].isin(DIVS)].copy()
    d["Date"] = pd.to_datetime(d["MatchDate"], errors="coerce")
    d = d.dropna(subset=["Date"]).sort_values("Date", kind="stable").reset_index(drop=True)
    return sm.add_cards(d)


def _ll(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = len(x)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = x[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _calib(y, p):
    """Pantă și constantă ale regresiei logistice a rezultatului pe logit(p). Pantă ≈ 1 și constantă ≈ 0 = calibrat; pantă < 1 = modelul e prea sigur."""
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))[:, None]
    if len(np.unique(y)) < 2:
        return None, None
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def tune(d: pd.DataFrame, stat: str, log=print) -> dict:
    """Alege (d, k) și dispersia r pe meciurile de selecție (dinainte de 2019-07-01), după verosimilitatea totalului."""
    hc, ac = sm.STATS[stat][0], sm.STATS[stat][1]
    mask_sel = ((d["Date"] >= SELECT_FROM) & (d["Date"] < SELECT_TO)).to_numpy()
    y = (d[hc] + d[ac]).to_numpy(float)
    best = None
    for dd in GRID_D:
        for kk in GRID_K:
            w = sm.walk(d, stat, dd, kk, league_col="Division", home_col="HomeTeam", away_col="AwayTeam", date_col="Date")
            ok = mask_sel & np.isfinite(w["lam_h"].to_numpy()) & np.isfinite(y)
            mean = (w["lam_h"] + w["lam_a"]).to_numpy()[ok]
            r = sm.fit_dispersion(y[ok], mean)
            ll = sm.nb_loglik(y[ok], mean, r) / ok.sum()
            if best is None or ll > best["ll"]:
                best = dict(d=dd, k=kk, r=r, ll=ll, w=w, n=int(ok.sum()))
    ok = mask_sel & np.isfinite(best["w"]["mu_h"].to_numpy()) & np.isfinite(y)
    base_mean = (best["w"]["mu_h"] + best["w"]["mu_a"]).to_numpy()[ok]
    best["r_base"] = sm.fit_dispersion(y[ok], base_mean)
    # dispersia pe echipă (pentru «mai multe cornere decât adversarul»)
    okh = mask_sel & np.isfinite(best["w"]["lam_h"].to_numpy()) & np.isfinite(d[hc].to_numpy(float))
    best["r_side"] = sm.fit_dispersion(np.concatenate([d[hc].to_numpy(float)[okh], d[ac].to_numpy(float)[okh]]),
                                       np.concatenate([best["w"]["lam_h"].to_numpy()[okh], best["w"]["lam_a"].to_numpy()[okh]]))
    log(f"  {stat:8s} d={best['d']} k={best['k']} r={best['r']} r_baza={best['r_base']} (selecție n={best['n']})")
    return best


def evaluate_stat(d: pd.DataFrame, stat: str, t: dict) -> dict:
    hc, ac, label, lines = sm.STATS[stat]
    w = t["w"]
    test = ((d["Date"] >= TEST_FROM)).to_numpy() & np.isfinite(w["lam_h"].to_numpy()) & np.isfinite(d[hc].to_numpy(float)) & np.isfinite(d[ac].to_numpy(float))
    tot = (d[hc] + d[ac]).to_numpy(float)[test]
    mean_m = (w["lam_h"] + w["lam_a"]).to_numpy()[test]
    mean_b = (w["mu_h"] + w["mu_a"]).to_numpy()[test]
    out = dict(label=label, n_test=int(test.sum()), mean_total=float(tot.mean()), params=dict(d=t["d"], k=t["k"], r=t["r"], r_base=t["r_base"], r_side=t["r_side"]), lines={})
    cal_rows = ((d["Date"] >= CAL_FROM) & (d["Date"] < TEST_FROM)).to_numpy() & np.isfinite(w["lam_h"].to_numpy()) & np.isfinite(d[hc].to_numpy(float)) & np.isfinite(d[ac].to_numpy(float))
    tot_cal = (d[hc] + d[ac]).to_numpy(float)[cal_rows]
    mean_cal = (w["lam_h"] + w["lam_a"]).to_numpy()[cal_rows]
    for L in lines:
        y = (tot > L).astype(float)
        pm_raw = sm.nb_sf(L, mean_m, t["r"])
        cal = sm.fit_calibrator(sm.nb_sf(L, mean_cal, t["r"]), (tot_cal > L).astype(float))
        pm = sm.apply_calibrator(pm_raw, cal)
        pb = sm.nb_sf(L, mean_b, t["r_base"])
        diff = _ll(y, pb) - _ll(y, pm)                       # > 0: modelul e mai bun decât media ligii
        diff_raw = _ll(y, pb) - _ll(y, pm_raw)
        slope, icpt = _calib(y, pm)
        slope_raw, _ = _calib(y, pm_raw)
        item = dict(n=int(len(y)), freq=float(y.mean()), ll_model=float(_ll(y, pm).mean()), ll_base=float(_ll(y, pb).mean()),
                    d_ll=dict(mean=float(diff.mean()), ci=_boot_ci(diff)), d_ll_raw=dict(mean=float(diff_raw.mean()), ci=_boot_ci(diff_raw)),
                    brier_model=float(((pm - y) ** 2).mean()), brier_base=float(((pb - y) ** 2).mean()),
                    calib_slope=slope, calib_icpt=icpt, calib_slope_raw=slope_raw, calibrator=cal, picks={})
        for th in THRESH:
            sel = (pm >= th) | (pm <= 1 - th)
            if sel.sum() >= 30:
                side_over = pm[sel] >= 0.5
                hit = np.where(side_over, y[sel] == 1, y[sel] == 0)
                avg = np.where(side_over, pm[sel], 1 - pm[sel])
                # aceeași alegere, dar cu media ligii: la aceleași meciuri, cât de des iese partea ei când e sigură (comparație cinstită: de câte ori ar fi ales și ea acolo)
                item["picks"][f"{th:.2f}"] = dict(n=int(sel.sum()), hit=float(hit.mean()), avg_p=float(avg.mean()),
                                                   hit_ci=[float(hit.mean() - 1.96 * np.sqrt(hit.mean() * (1 - hit.mean()) / sel.sum())),
                                                           float(hit.mean() + 1.96 * np.sqrt(hit.mean() * (1 - hit.mean()) / sel.sum()))])
        out["lines"][f"{L:g}"] = item
    # «mai multe decât adversarul» (doar cornere, suturi pe poartă, suturi)
    if stat in ("corners", "sot", "shots"):
        def home_more(rows):
            lh, la = w["lam_h"].to_numpy()[rows], w["lam_a"].to_numpy()[rows]
            mh, ma = w["mu_h"].to_numpy()[rows], w["mu_a"].to_numpy()[rows]
            return sm.home_more_cond(lh, la, t["r_side"]), sm.home_more_cond(mh, ma, t["r_side"])
        xh, xa = d[hc].to_numpy(float)[test], d[ac].to_numpy(float)[test]
        ne = xh != xa
        cm_raw, cb = home_more(test)
        xhc, xac = d[hc].to_numpy(float)[cal_rows], d[ac].to_numpy(float)[cal_rows]
        nec = xhc != xac
        cmc, _ = home_more(cal_rows)
        cal = sm.fit_calibrator(cmc[nec], (xhc > xac).astype(float)[nec])
        cm = sm.apply_calibrator(cm_raw, cal)
        y = (xh > xa).astype(float)[ne]
        diff = _ll(y, cb[ne]) - _ll(y, cm[ne])
        diff_raw = _ll(y, cb[ne]) - _ll(y, cm_raw[ne])
        slope, icpt = _calib(y, cm[ne])
        item = dict(n=int(ne.sum()), freq=float(y.mean()), d_ll=dict(mean=float(diff.mean()), ci=_boot_ci(diff)), d_ll_raw=dict(mean=float(diff_raw.mean()), ci=_boot_ci(diff_raw)),
                    calib_slope=slope, calib_icpt=icpt, calib_slope_raw=_calib(y, cm_raw[ne])[0], calibrator=cal,
                    ll_model=float(_ll(y, cm[ne]).mean()), ll_base=float(_ll(y, cb[ne]).mean()), picks={})
        for th in THRESH:
            sel = (cm[ne] >= th) | (cm[ne] <= 1 - th)
            if sel.sum() >= 30:
                side_home = cm[ne][sel] >= 0.5
                hit = np.where(side_home, y[sel] == 1, y[sel] == 0)
                avg = np.where(side_home, cm[ne][sel], 1 - cm[ne][sel])
                item["picks"][f"{th:.2f}"] = dict(n=int(sel.sum()), hit=float(hit.mean()), avg_p=float(avg.mean()),
                                                   hit_ci=[float(hit.mean() - 1.96 * np.sqrt(hit.mean() * (1 - hit.mean()) / sel.sum())),
                                                           float(hit.mean() + 1.96 * np.sqrt(hit.mean() * (1 - hit.mean()) / sel.sum()))])
        out["home_more"] = item
    return out


def verdict(item: dict) -> str:
    """«real» = modelul bate media ligii cu interval de încredere sub zero; «slab» = nu e clar; «niciunul» = nu bate media sau e prost calibrat."""
    lo, hi = item["d_ll"]["ci"]
    slope = item.get("calib_slope")
    if lo > 0 and slope is not None and 0.75 <= slope <= 1.35:
        return "real"
    if hi < 0 or (slope is not None and slope < 0.5):
        return "niciunul"
    return "slab"


# ---------------------------------------------------------------------------
# B: ajută statisticile peste cotele Bet365?
# ---------------------------------------------------------------------------
def market_experiment(d: pd.DataFrame, walks: dict, log=print) -> dict:
    from scipy.stats import chi2
    from sklearn.linear_model import LogisticRegression
    res = np.where(d["FTHome"] > d["FTAway"], 0, np.where(d["FTHome"] == d["FTAway"], 1, 2))
    q = 1.0 / d[["OddHome", "OddDraw", "OddAway"]].to_numpy(float)
    P = q / q.sum(axis=1, keepdims=True)
    base = np.column_stack([np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])])
    feats = {}
    for s in ("sot", "shots", "corners"):
        w = walks[s]["w"]
        feats[f"{s}_diff"] = np.log(w["lam_h"].to_numpy() / w["lam_a"].to_numpy())
    for s in ("fouls", "cards"):
        w = walks[s]["w"]
        feats[f"{s}_tot"] = np.log((w["lam_h"] + w["lam_a"]).to_numpy())
    F = pd.DataFrame(feats)
    season = np.where(d["Date"].dt.month >= 7, d["Date"].dt.year, d["Date"].dt.year - 1)
    valid = (~np.isnan(base).any(axis=1)) & np.isfinite(F[["sot_diff", "shots_diff", "corners_diff"]].to_numpy()).all(axis=1) & d["FTHome"].notna().to_numpy() & (season >= 2012)
    out = {}

    def cv(cols, y, X0, multinomial=True):
        """log-loss la validare încrucișată pe sezoane (un sezon lăsat pe dinafară); întoarce vectorul de pierderi pe meci."""
        X = np.column_stack([X0] + [F[c].to_numpy() for c in cols]) if cols else X0
        loss = np.full(len(y), np.nan)
        for sz in np.unique(season[valid]):
            te = valid & (season == sz)
            tr = valid & (season != sz)
            m = LogisticRegression(C=1e4, max_iter=2000).fit(X[tr], y[tr])
            pr = m.predict_proba(X[te])
            loss[te] = -np.log(np.clip(pr[np.arange(te.sum()), y[te].astype(int)], 1e-9, 1))
        return loss

    y = res.astype(int)
    raw = -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1))
    for name, cols in (("sot", ["sot_diff"]), ("shots", ["shots_diff"]), ("corners", ["corners_diff"]), ("toate trei", ["sot_diff", "shots_diff", "corners_diff"])):
        l0, l1 = cv([], y, base), cv(cols, y, base)
        dd = (l0 - l1)[valid]
        # test de verosimilitate pe tot setul (nested): 2 parametri în plus per trăsătură
        X1 = np.column_stack([base] + [F[c].to_numpy() for c in cols])
        m0 = LogisticRegression(C=1e6, max_iter=3000).fit(base[valid], y[valid])
        m1 = LogisticRegression(C=1e6, max_iter=3000).fit(X1[valid], y[valid])
        ll0 = -(-np.log(np.clip(m0.predict_proba(base[valid])[np.arange(valid.sum()), y[valid]], 1e-9, 1))).sum()
        ll1 = -(-np.log(np.clip(m1.predict_proba(X1[valid])[np.arange(valid.sum()), y[valid]], 1e-9, 1))).sum()
        lrt = 2 * (ll1 - ll0)
        out[f"1x2:{name}"] = dict(n=int(valid.sum()), d_ll_vs_market_recal=dict(mean=float(dd.mean()), ci=_boot_ci(dd)),
                                  d_ll_vs_raw_market=dict(mean=float((raw[valid] - l1[valid]).mean()), ci=_boot_ci((raw[valid] - l1[valid]))),
                                  lrt=float(lrt), p=float(chi2.sf(max(lrt, 0), 2 * len(cols))))
        log(f"  1X2 + {name:10s}: Δ vs piață recalibrată {dd.mean():+.5f} {np.round(_boot_ci(dd), 5).tolist()}  p={out[f'1x2:{name}']['p']:.3f}")
    # Peste / Sub 2.5 față de cotele Bet365
    if "Over25" in d and "Under25" in d:
        qo = 1.0 / d[["Over25", "Under25"]].to_numpy(float)
        po = qo[:, 0] / qo.sum(axis=1)
        v2 = valid & np.isfinite(po) & d["Over25"].notna().to_numpy() & d["Under25"].notna().to_numpy()
        yo = ((d["FTHome"] + d["FTAway"]) > 2.5).astype(int).to_numpy()
        zo = np.log(po / (1 - po))
        for s in ("sot", "shots", "corners", "fouls", "cards"):
            w = walks[s]["w"]
            F[f"{s}_totlam"] = np.log((w["lam_h"] + w["lam_a"]).to_numpy())

        def cv2(cols):
            X = np.column_stack([zo] + [F[c].to_numpy() for c in cols]) if cols else zo[:, None]
            loss = np.full(len(yo), np.nan)
            for sz in np.unique(season[v2]):
                te, tr = v2 & (season == sz), v2 & (season != sz)
                m = LogisticRegression(C=1e4, max_iter=2000).fit(X[tr], yo[tr])
                pr = m.predict_proba(X[te])[:, 1]
                loss[te] = _ll(yo[te], pr)
            return loss
        l0 = cv2([])
        for name, cols in (("sot", ["sot_totlam"]), ("shots", ["shots_totlam"]), ("corners", ["corners_totlam"]), ("toate", ["sot_totlam", "shots_totlam", "corners_totlam"])):
            l1 = cv2(cols)
            dd = (l0 - l1)[v2]
            out[f"ou25:{name}"] = dict(n=int(v2.sum()), d_ll_vs_market_recal=dict(mean=float(dd.mean()), ci=_boot_ci(dd)))
            log(f"  O/U 2.5 + {name:8s}: Δ vs piață recalibrată {dd.mean():+.5f} {np.round(_boot_ci(dd), 5).tolist()}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", default="stats_experiment.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.csv is None:
        import odds_data
        a.csv = odds_data.fetch_matches_odds(Path("stats_cache"))
    d = load(a.csv)
    d["FTResult"] = np.where(d["FTHome"] > d["FTAway"], "H", np.where(d["FTHome"] == d["FTAway"], "D", "A"))
    print(f"{len(d)} meciuri din {DIVS}, {d['Date'].min().date()} … {d['Date'].max().date()}")
    res = dict(meta=dict(select=[str(SELECT_FROM.date()), str(SELECT_TO.date())], test_from=str(TEST_FROM.date()), grid=dict(d=GRID_D, k=GRID_K)), stats={}, market={})
    walks = {}
    print("A. alegere hiperparametri (doar selecție) și evaluare pe test")
    for s in sm.STATS:
        t = tune(d, s)
        walks[s] = t
        ev = evaluate_stat(d, s, t)
        for L, it in ev["lines"].items():
            it["verdict"] = verdict(it)
        if "home_more" in ev:
            ev["home_more"]["verdict"] = verdict(ev["home_more"])
        res["stats"][s] = ev
        for L, it in ev["lines"].items():
            lo, hi = it["d_ll"]["ci"]
            print(f"    {s:8s} Peste {L:>5s}: frecv {it['freq']:.2f}  Δ log-loss vs media ligii {it['d_ll']['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]  pantă {it['calib_slope']:.2f}  -> {it['verdict']}")
        if "home_more" in ev:
            it = ev["home_more"]
            print(f"    {s:8s} gazdele > oaspeții: Δ {it['d_ll']['mean']:+.5f} [{it['d_ll']['ci'][0]:+.5f}, {it['d_ll']['ci'][1]:+.5f}] pantă {it['calib_slope']:.2f} -> {it['verdict']}")
    print("B. ajută statisticile peste cotele Bet365?")
    res["market"] = market_experiment(d, walks)
    for t in walks.values():
        t.pop("w", None)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"scris {a.out} în {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
