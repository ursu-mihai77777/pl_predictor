"""
accuracy_experiments.py -- două experimente de acuratețe, făcute ca să nu rămână „am încercat și merge”, ci cifre pe care le poți reface.

  A) Cât costă datele învechite?  Ratingul Elo al fiecărui club e «înghețat» cu N zile înaintea meciului (ca și cum rezultatele
     ultimelor N zile n-ar fi fost în date) și se măsoară cât scade acuratețea 1X2 a componentei principale (regresia pe Elo).
  B) Atac/apărare pe echipă, cu pondere mai mare pentru meciurile recente (Dixon-Coles «cu uitare»).  Peste modelul de goluri actual
     (care vede doar Elo + media golurilor din ultimele 5), se învață, pentru fiecare club, un plus/minus de atac și de apărare
     (regresie Poisson cu penalizare L2, ponderi exp(-xi * vechime în ani)). Reantrenat lunar, doar pe trecut. Parametrii (xi, alpha,
     ponderea regresiei) se aleg pe sezoanele de până în iunie 2021; verdictul se citește DOAR pe sezoanele de după.

Rezultatele măsurate de mine (date reale, 2016-17..2025-26) sunt în README, secțiunea 8.12. Rulezi tu, pe Colab (≈10 minute):
    !python accuracy_experiments.py --out accuracy_experiments.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import poisson
from sklearn.linear_model import PoissonRegressor

import cups_model as cm

OUT = ["H", "D", "A"]
TOP5 = ("LEAGUE_ENG", "LEAGUE_ESP", "LEAGUE_ITA", "LEAGUE_GER", "LEAGUE_FRA")
GROUPS = {"CL": ("CL",), "Top5": TOP5, "EL+ECL": ("EL", "ECL")}
MAX_GOALS = 8


# ---------------------------------------------------------------------------
# A) Date învechite
# ---------------------------------------------------------------------------
def frozen_ratings(feat: pd.DataFrame, days: int) -> tuple[np.ndarray, np.ndarray]:
    """Ratingul Elo al gazdei și al oaspetelui așa cum ar fi fost cu `days` zile înainte de meci (rezultatele din ultimele `days` zile
    lipsesc). `feat` = tabelul walk-forward (elo_home/elo_away = ratingul DINAINTE de meci), indexat 0..n-1 în ordine cronologică."""
    eh = feat["elo_home"].to_numpy(float).copy()
    ea = feat["elo_away"].to_numpy(float).copy()
    if days <= 0:
        return eh, ea
    long = pd.concat([
        pd.DataFrame({"team": feat["HomeId"], "date": feat["Date"], "elo": feat["elo_home"], "row": np.arange(len(feat)), "home": True}),
        pd.DataFrame({"team": feat["AwayId"], "date": feat["Date"], "elo": feat["elo_away"], "row": np.arange(len(feat)), "home": False}),
    ]).sort_values(["team", "date", "row"], kind="stable")
    for _, g in long.groupby("team", sort=False):
        d, e = g["date"].to_numpy(), g["elo"].to_numpy()
        # primul meci al echipei de la (data - days) încolo: ratingul DINAINTE de el = ratingul după toate meciurile anterioare lui
        idx = np.searchsorted(d, d - np.timedelta64(days, "D"), side="left")
        rows, home = g["row"].to_numpy(), g["home"].to_numpy()
        eh[rows[home]] = e[idx][home]
        ea[rows[~home]] = e[idx][~home]
    return eh, ea


def staleness_experiment(feat: pd.DataFrame, horizons=(0, 7, 14, 30, 60, 90, 180), first_test_season: str = "2016-17",
                         last_test_season: str = "2025-26", groups: dict | None = None, n_boot: int = 400, seed: int = 0) -> dict:
    """Pentru fiecare grup de competiții și fiecare orizont: acuratețea / log-loss-ul regresiei pe Elo (modelul principal) când ratingul e
    înghețat cu `h` zile înainte; antrenare walk-forward (doar pe trecutul sezonului testat), exact ca în backtest."""
    feat = feat.reset_index(drop=True)
    groups = groups or GROUPS
    ha = cm.EloConfig().home_adv
    frozen = {h: frozen_ratings(feat, h) for h in horizons}
    seasons = sorted(s for s in feat["Season"].unique() if first_test_season <= s <= last_test_season)
    rng = np.random.default_rng(seed)
    result: dict = {}
    for name, comps in groups.items():
        probs = {h: [] for h in horizons}
        ys = []
        for s in seasons:
            idx = feat.index[feat["Competition"].isin(comps) & (feat["Season"] == s)]
            if len(idx) == 0:
                continue
            train = feat[feat["Date"] < feat.loc[idx, "Date"].min()]
            if len(train) < 200:
                continue
            om = cm.fit_outcome_model(train, features=cm.FINAL_OUTCOME_FEATURES, C=cm.FINAL_C)
            test = feat.loc[idx]
            neutral = test["neutral"].to_numpy()
            for h in horizons:
                t = test.copy()
                t["elo_diff"] = frozen[h][0][idx] + np.where(neutral == 1, 0.0, ha) - frozen[h][1][idx]
                probs[h].append(om.predict_proba(t))
            ys.append(test["Result"].to_numpy())
        if not ys:
            continue
        y = np.array([OUT.index(v) for v in np.concatenate(ys)])
        P = {h: np.vstack(probs[h]) for h in horizons}
        base_h = horizons[0]
        out = {"n": int(len(y))}
        for h in horizons:
            ll = float(-np.log(np.clip(P[h][np.arange(len(y)), y], 1e-9, 1)).mean())
            e = {"acc": float((P[h].argmax(1) == y).mean()), "ll": ll}
            if h != base_h:
                d = (P[h].argmax(1) == y).astype(float) - (P[base_h].argmax(1) == y).astype(float)
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
                e.update(d_acc=float(d.mean()), d_acc_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], d_ll=ll - out[base_h]["ll"])
            out[h] = e
        result[name] = out
    return result


# ---------------------------------------------------------------------------
# B) Atac / apărare pe echipă, cu uitare
# ---------------------------------------------------------------------------
def team_index(feat: pd.DataFrame) -> dict:
    return {t: i for i, t in enumerate(sorted(set(feat["HomeId"]) | set(feat["AwayId"])))}


def fit_team_adjustment(train: pd.DataFrame, lam: np.ndarray, mu: np.ndarray, ref_date, xi: float, alpha: float, index: dict) -> tuple[np.ndarray, np.ndarray]:
    """Plus/minus de atac și de apărare pe club, PESTE golurile așteptate `lam`/`mu` ale modelului de bază (offset în log).
    log(goluri gazdă) = log(lam) + atac[gazdă] + apărare[oaspete];  log(goluri oaspete) = log(mu) + atac[oaspete] + apărare[gazdă].
    Ponderea unui meci = exp(-xi * vechimea în ani față de `ref_date`); penalizare L2 `alpha` trage fiecare club spre «exact cum zice modelul de bază».
    Offset-ul se implementează prin ponderi (y/exp(o), pondere exp(o)): aceeași verosimilitate Poisson."""
    T = len(index)
    age = (pd.Timestamp(ref_date) - train["Date"]).dt.days.to_numpy() / 365.25
    w0 = np.exp(-xi * age)
    keep = (w0 > 0.01) & (age >= 0)
    tr, w0, lam, mu = train[keep], w0[keep], np.asarray(lam)[keep], np.asarray(mu)[keep]
    n = len(tr)
    if n == 0:
        return np.zeros(T), np.zeros(T)
    hi, ai = tr["HomeId"].map(index).to_numpy(), tr["AwayId"].map(index).to_numpy()
    r = np.arange(n)
    rows = np.r_[r, r + n, r, r + n]
    cols = np.r_[hi, ai, ai + T, hi + T]                       # rândul i: atacul gazdei + apărarea oaspetelui; rândul i+n: atacul oaspetelui + apărarea gazdei
    X = sp.csr_matrix((np.ones(4 * n), (rows, cols)), shape=(2 * n, 2 * T))
    off = np.exp(np.r_[np.log(lam), np.log(mu)])
    y = np.r_[tr["FTHG"].to_numpy(), tr["FTAG"].to_numpy()].astype(float)
    m = PoissonRegressor(alpha=alpha, fit_intercept=False, max_iter=500, tol=1e-7).fit(X, y / off, sample_weight=np.r_[w0, w0] * off)
    return m.coef_[:T], m.coef_[T:]


def dc_probs(lam: np.ndarray, mu: np.ndarray, rho) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorizat: (P(1X2) [n,3], P(Peste 2.5), P(ambele marchează)) din matricea Dixon-Coles 9x9, identic cu poisson_model.score_matrix."""
    lam, mu = np.asarray(lam, float), np.asarray(mu, float)
    rho = np.broadcast_to(np.asarray(rho, float), lam.shape)
    k = np.arange(MAX_GOALS + 1)
    M = poisson.pmf(k[None, :], lam[:, None])[:, :, None] * poisson.pmf(k[None, :], mu[:, None])[:, None, :]
    M[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 0)
    M[:, 0, 1] *= np.maximum(1 + lam * rho, 0)
    M[:, 1, 0] *= np.maximum(1 + mu * rho, 0)
    M[:, 1, 1] *= np.maximum(1 - rho, 0)
    M /= M.sum((1, 2), keepdims=True)
    i, j = np.meshgrid(k, k, indexing="ij")
    s = lambda mask: (M * mask).sum((1, 2))
    return np.c_[s(i > j), s(i == j), s(i < j)], s(i + j >= 3), s((i >= 1) & (j >= 1))


def team_strength_runs(feat: pd.DataFrame, xis=(0.15, 0.3, 0.6, 1.0), alphas=(3e-4, 1e-3, 3e-3, 1e-2), first_month: str = "2016-08",
                       last_month: str = "2026-06", comps: tuple = ("CL", "EL", "ECL") + TOP5, log=print) -> pd.DataFrame:
    """Reantrenare LUNARĂ (doar pe meciurile dinaintea lunii): regresia pe Elo, modelul de goluri de bază și, pentru fiecare (xi, alpha),
    golurile așteptate cu plus/minus de echipă. Întoarce câte un rând pe meci testat."""
    feat = feat.reset_index(drop=True)
    index = team_index(feat)
    feat = feat.assign(hi=feat["HomeId"].map(index), ai=feat["AwayId"].map(index))
    cfgs = list(itertools.product(xis, alphas))
    t0, recs = time.time(), []
    for per in pd.period_range(first_month, last_month, freq="M"):
        start, end = per.start_time, per.end_time
        test = feat[(feat["Date"] >= start) & (feat["Date"] <= end) & feat["Competition"].isin(comps)]
        if test.empty:
            continue
        train = feat[feat["Date"] < start]
        if len(train) < 200:
            continue
        om = cm.fit_outcome_model(train, features=cm.FINAL_OUTCOME_FEATURES, C=cm.FINAL_C)
        gm = cm.fit_goal_model(train)
        lam_tr, mu_tr = gm.expected_goals(train)
        d = test[["Date", "Season", "Competition", "HomeId", "AwayId", "FTHG", "FTAG", "Result"]].copy()
        d[["p_lr_H", "p_lr_D", "p_lr_A"]] = om.predict_proba(test)
        lam0, mu0 = gm.expected_goals(test)
        d["lam0"], d["mu0"], d["rho"] = lam0, mu0, gm.rho
        hi, ai = test["hi"].to_numpy(), test["ai"].to_numpy()
        for xi, al in cfgs:
            att, de = fit_team_adjustment(train, lam_tr, mu_tr, start, xi, al, index)
            d[f"lam_{xi}_{al}"] = lam0 * np.exp(att[hi] + de[ai])
            d[f"mu_{xi}_{al}"] = mu0 * np.exp(att[ai] + de[hi])
        recs.append(d)
        log(f"  {per}: {len(test)} meciuri, {time.time() - t0:.0f}s")
    return pd.concat(recs, ignore_index=True)


def _ll1(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1))


def _llb(p, t):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(t * np.log(p) + (1 - t) * np.log(1 - p))


def _boot(d, n=600, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize_team_strength(R: pd.DataFrame, select_until: str = "2021-07-01", xis=(0.15, 0.3, 0.6, 1.0), alphas=(3e-4, 1e-3, 3e-3, 1e-2),
                            weights=(0.75, 0.6, 0.5, 0.4, 0.25), w_prod: float = cm.FINAL_BLEND_W) -> dict:
    """Alege (xi, alpha, ponderea regresiei) pe meciurile dinainte de `select_until`; raportează DOAR pe cele de după, față de modelul actual
    (w_prod regresie + (1-w_prod) Dixon-Coles de bază). Δ < 0 la log-loss = mai bine; intervale bootstrap 95% pe meciuri."""
    R = R.reset_index(drop=True)
    y = R["Result"].map({o: i for i, o in enumerate(OUT)}).to_numpy()
    o25 = ((R["FTHG"] + R["FTAG"]) >= 3).to_numpy().astype(float)
    btts = ((R["FTHG"] >= 1) & (R["FTAG"] >= 1)).to_numpy().astype(float)
    p_lr = R[["p_lr_H", "p_lr_D", "p_lr_A"]].to_numpy()
    grp = np.full(len(R), "Top5", dtype=object)
    for g, comps in GROUPS.items():
        grp[R["Competition"].isin(comps).to_numpy()] = g
    sel = (R["Date"] < pd.Timestamp(select_until)).to_numpy()
    hold = ~sel
    P0, O0, B0 = dc_probs(R["lam0"], R["mu0"], R["rho"])
    base = w_prod * p_lr + (1 - w_prod) * P0
    base_ll, base_acc = _ll1(base, y), (base.argmax(1) == y).astype(float)
    cache = {(xi, al): dc_probs(R[f"lam_{xi}_{al}"], R[f"mu_{xi}_{al}"], R["rho"]) for xi, al in itertools.product(xis, alphas)}
    rows = []
    for (xi, al), (P1, O1, B1) in cache.items():
        for w in weights:
            pb = w * p_lr + (1 - w) * P1
            rows.append(dict(xi=xi, alpha=al, w=w, ll=float(_ll1(pb, y)[sel].mean()), o25=float(_llb(O1, o25)[sel].mean())))
    T = pd.DataFrame(rows)
    best = T.sort_values("ll").iloc[0]
    best_goals = T.sort_values("o25").iloc[0]
    res: dict = {"select_until": select_until, "n_select": int(sel.sum()), "n_holdout": int(hold.sum()), "baseline_sel_ll": float(base_ll[sel].mean()),
                 "chosen_1x2": dict(xi=float(best["xi"]), alpha=float(best["alpha"]), w=float(best["w"])),
                 "chosen_goals": dict(xi=float(best_goals["xi"]), alpha=float(best_goals["alpha"]))}

    def block(P1, O1, B1, w, goals_cfg):
        out = {}
        pb = w * p_lr + (1 - w) * P1
        acc1, ll1 = (pb.argmax(1) == y).astype(float), _ll1(pb, y)
        for g in ("Top5", "CL", "EL+ECL"):
            m = hold & (grp == g)
            if not m.any():
                continue                                                   # grup fără meciuri în perioada de verdict
            dll, dacc = (ll1 - base_ll)[m], (acc1 - base_acc)[m]
            Pg, Og, Bg = cache[goals_cfg]
            do, db = (_llb(Og, o25) - _llb(O0, o25))[m], (_llb(Bg, btts) - _llb(B0, btts))[m]
            out[g] = dict(n=int(m.sum()), base_acc=float(base_acc[m].mean()), new_acc=float(acc1[m].mean()), d_acc=float(dacc.mean()), d_acc_ci=_boot(dacc),
                          base_ll=float(base_ll[m].mean()), d_ll=float(dll.mean()), d_ll_ci=_boot(dll),
                          d_o25=float(do.mean()), d_o25_ci=_boot(do), d_btts=float(db.mean()), d_btts_ci=_boot(db))
        return out

    gcfg = (float(best_goals["xi"]), float(best_goals["alpha"]))
    P1, O1, B1 = cache[(float(best["xi"]), float(best["alpha"]))]
    res["holdout_chosen_weight"] = block(P1, O1, B1, float(best["w"]), gcfg)           # configurația aleasă pe selecție (inclusiv ponderea 1X2)
    res["holdout_production_weight"] = block(P1, O1, B1, w_prod, gcfg)                  # aceeași, dar cu ponderea 0.75 din modelul actual
    seas = R["Season"].to_numpy()
    pbp = w_prod * p_lr + (1 - w_prod) * P1
    Pg, Og, Bg = cache[gcfg]
    res["per_season_top5"] = {s: dict(n=int(((seas == s) & (grp == "Top5")).sum()),
                                      d_ll_prod_w=float((_ll1(pbp, y) - base_ll)[(seas == s) & (grp == "Top5")].mean()),
                                      d_o25=float((_llb(Og, o25) - _llb(O0, o25))[(seas == s) & (grp == "Top5")].mean()))
                              for s in sorted(set(seas[hold])) if ((seas == s) & (grp == "Top5")).any()}
    picks = {}
    for name, pp in (("actual", base), ("nou", pbp)):
        mx, pk = pp.max(1), pp.argmax(1)
        ok = (mx >= 0.55) & (pk != 1)
        picks[name] = {g: dict(n=int((hold & (grp == g) & ok).sum()), hit=(float((pk == y)[hold & (grp == g) & ok].mean()) if (hold & (grp == g) & ok).any() else None))
                       for g in ("Top5", "CL")}
    res["picks_1_2_ge55_holdout"] = picks
    return res


def main() -> None:
    import european_cups as ec
    import cups_inference as ci
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="accuracy_experiments.json")
    ap.add_argument("--skip-team", action="store_true", help="doar experimentul A (rapid)")
    a = ap.parse_args()
    matches, reg = ec.load_matches(first_season=2011)
    feat = ci.CupEngine(matches, reg).feat
    out = {"staleness": staleness_experiment(feat)}
    print(json.dumps(out["staleness"], indent=1))
    if not a.skip_team:
        R = team_strength_runs(feat)
        out["team_strength"] = summarize_team_strength(R)
        print(json.dumps(out["team_strength"], indent=1))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
