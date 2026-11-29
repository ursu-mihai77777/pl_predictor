"""
_check_real_cups_data.py -- rulează pe DATE REALE (are nevoie de internet la prima rulare; apoi folosește cache-ul).

Ce face, în ordine:
  1. descarcă/încarcă openfootball (CL + Europa League + Conference League + 11 campionate, din 2011);
  2. verifică registrul de cluburi: afișează numele unite sub același club și PERECHILE SUSPECTE (posibile îmbinări ratate)
     -- asta e partea care cere ochi umani: dacă vezi două nume ale aceluiași club separate, trimite-mi-le;
  3. walk-forward pe toate sezoanele CL reale 2016-17..2025-26 cu configurația finală + intervale de încredere + calibrare;
  4. Peste/Sub 2.5 și BTTS față de media istorică;
  4b. ACELAȘI backtest walk-forward pe cele 5 campionate (ENG/ESP/ITA/GER/FRA) cu același model final -- cifrele pe care le
      citește interfața când prezici un meci de campionat;
  4c. același backtest pe Europa League (2020-21 → 2024-25) și Conference League (2021-22 → 2024-25) -- openfootball nu are
      EL/ECL după 2024-25, deci acestea sunt toate meciurile existente;
  4d. cât de des a ieșit «Pronosticul» din interfață (cups_picks.py: praguri fixe) pe CL, campionate, EL+ECL;
  4e. evenimente neobișnuite (Peste 3.5, 0-0, victorie la 2+ etc.): calibrare pe fiecare piață + validarea selecției din interfață;
  5. estimarea marcatorilor (sezonul 2025-26, ligile cu marcatori);
  6. scrie cups_backtest_summary.json și cups_players_backtest.json (le citește interfața) și afișează o predicție-exemplu.
Rulare:   python _check_real_cups_data.py        (durează câteva minute)
"""
import difflib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import cups_model as cm
import cups_exotics as cx
import cups_picks as cpk
import cups_players as cp
import european_cups as ec
from poisson_model import market_probabilities

logging.disable(logging.WARNING)
HERE = Path(__file__).resolve().parent


def section(t):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


section("1) Date")
matches, reg = ec.load_matches(first_season=2011)
played = matches[matches["Played"]]
print(f"{len(played)} meciuri jucate, {played['HomeId'].nunique()} cluburi.")
print(played.groupby("Competition")["Date"].agg(["count", "max"]).to_string())

section("2) Registrul de cluburi — nume unite sub același club (primele 25 cu variante) + perechi suspecte")
cl = {k: v for k, v in reg.clusters().items() if len(v) > 1}
for k in sorted(cl)[:25]:
    print(f"  {k:<38} <- {cl[k]}")
suspects = []
ids = reg.all_ids()
by_c = {}
for i in ids:
    by_c.setdefault(i.split(":")[0], []).append(i)
for c, lst in by_c.items():
    for a, b in ((x, y) for ix, x in enumerate(lst) for y in lst[ix + 1:]):
        r = difflib.SequenceMatcher(None, a.split(":")[1], b.split(":")[1]).ratio()
        if 0.78 <= r < 0.9:
            suspects.append((round(r, 2), a, b))
n_games = played.groupby("HomeId").size().add(played.groupby("AwayId").size(), fill_value=0)
subset_pairs = []
for c, lst in by_c.items():
    for ix, a in enumerate(lst):
        ta = set(a.split(":", 1)[1].split())
        for b in lst[ix + 1:]:
            tb = set(b.split(":", 1)[1].split())
            if ta < tb or tb < ta:
                subset_pairs.append((a, int(n_games.get(a, 0)), b, int(n_games.get(b, 0))))
print(f"\nPerechi din aceeași țară în care numele unuia e CUPRINS în al celuilalt (ex. Lille / Lille OSC): {len(subset_pairs)} -- verifică-le cu ochii:")
for a, na, b, nb in subset_pairs:
    print(f"  {a} ({na} meciuri)  |  {b} ({nb} meciuri)")
same_key = [(k, [i for i in ids if i.split(':', 1)[1] == k]) for k in {i.split(':', 1)[1] for i in ids}]
same_key = [(k, v) for k, v in same_key if len(v) > 1]
print(f"\nAcelași nume în ȚĂRI diferite (posibil același club etichetat diferit, ca AS Monaco FRA/MCO): {len(same_key)}")
for k, v in same_key:
    print(f"  {v}")
print(f"\nPerechi din aceeași țară cu nume asemănătoare (0.78–0.90) care au rămas SEPARATE: {len(suspects)}")
for r, a, b in sorted(suspects, reverse=True)[:30]:
    print(f"  {r}  {a:<34} | {b}")
print("→ Dacă vreuna din perechile de mai sus e ACELAȘI club, trimite-mi-o (o adaug la aliasuri).")

section("3) Backtest walk-forward pe Champions League reală (configurația finală)")
feat, state = cm.build_feature_table(matches)
seasons = [f"{y}-{(y + 1) % 100:02d}" for y in range(2016, 2026)]
bt = cm.walk_forward(feat, seasons, train_on="all")
for k, v in bt.by_model.items():
    print(f"  {k:<10} acc={v['accuracy']:.4f}  LL={v['log_loss']:.4f}  brier={v['brier']:.4f}  acc(conf>=.65)={v['acc_conf65']:.3f} (n={v['n_conf65']})")
d = bt.predictions
cols = [f"p_blend{cm.FINAL_BLEND_W}_{o}" for o in "HDA"]
p = d[cols].to_numpy()
y = d["Result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
pred = p.argmax(1)
n = len(d)
rng = np.random.default_rng(0)
ok = (pred == y).astype(float)
pb = d[[f"p_base_{o}" for o in "HDA"]].to_numpy()
ll_m = -np.log(np.clip(p[np.arange(n), y], 1e-9, 1))
ll_b = -np.log(np.clip(pb[np.arange(n), y], 1e-9, 1))
accs, gains = [], []
for _ in range(2000):
    i = rng.integers(0, n, n)
    accs.append(ok[i].mean())
    gains.append((ll_b[i] - ll_m[i]).mean())
acc_ci, gain_ci = np.percentile(accs, [2.5, 97.5]), np.percentile(gains, [2.5, 97.5])
print(f"\nAcuratețe {ok.mean():.3f}  IC95% [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]   |   câștig log-loss față de bază: IC95% [{gain_ci[0]:.3f}, {gain_ci[1]:.3f}]")
print("Predicții pe clase:", dict(zip("HDA", (np.bincount(pred, minlength=3) / n).round(3))), "| reale:", dict(zip("HDA", (np.bincount(y, minlength=3) / n).round(3))))
calib = []
conf = p.max(1)
for lo, hi in [(0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)]:
    mk = (conf >= lo) & (conf < hi)
    if mk.sum():
        calib.append(dict(bucket=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(mk.sum()), avg_conf=float(conf[mk].mean()), hit=float((pred[mk] == y[mk]).mean())))
        print(f"  încredere [{lo:.1f},{hi:.1f})  n={mk.sum():4d}  încredere medie={conf[mk].mean():.3f}  corecte={(pred[mk] == y[mk]).mean():.3f}")
per = {}
for s, g in d.groupby("Season"):
    r = cm.score_probs(g["Result"], g[cols].to_numpy())
    b = cm.score_probs(g["Result"], g[[f"p_base_{o}" for o in "HDA"]].to_numpy())
    per[s] = dict(n=r["n"], acc=round(r["accuracy"], 3), ll=round(r["log_loss"], 3), base_acc=round(b["accuracy"], 3), base_ll=round(b["log_loss"], 3))
    print(f"  {s}: n={r['n']} acc={r['accuracy']:.3f} (bază {b['accuracy']:.3f})")

section("4) Peste/Sub 2.5 și ambele marchează față de media istorică (walk-forward)")
rows = []
for s in seasons:
    test = feat[(feat.Competition == "CL") & (feat.Season == s)]
    train = feat[feat.Date < test.Date.min()]
    gm = cm.fit_goal_model(train)
    base_o = ((train[train.Competition == "CL"].FTHG + train[train.Competition == "CL"].FTAG) > 2.5).mean()
    base_b = ((train[train.Competition == "CL"].FTHG > 0) & (train[train.Competition == "CL"].FTAG > 0)).mean()
    for mat, (_, r) in zip(gm.matrices(test), test.iterrows()):
        mk = market_probabilities(mat, 2.5)
        rows.append((mk["over_2.5"], mk["btts_yes"], int(r.FTHG + r.FTAG > 2.5), int(r.FTHG > 0 and r.FTAG > 0), base_o, base_b))
g = pd.DataFrame(rows, columns=["o25", "btts", "yo", "yb", "bo", "bb"])


def _ll(yv, pv):
    pv = np.clip(pv, 1e-6, 1 - 1e-6)
    return float(-(yv * np.log(pv) + (1 - yv) * np.log(1 - pv)).mean())


ou = dict(model_ll=_ll(g.yo, g.o25), base_ll=_ll(g.yo, g.bo), acc=float(((g.o25 > .5) == g.yo).mean()))
bt_m = dict(model_ll=_ll(g.yb, g.btts), base_ll=_ll(g.yb, g.bb), acc=float(((g.btts > .5) == g.yb).mean()))
print(f"  Peste 2.5: LL model {ou['model_ll']:.4f} vs bază {ou['base_ll']:.4f}  (acc {ou['acc']:.3f})")
print(f"  BTTS     : LL model {bt_m['model_ll']:.4f} vs bază {bt_m['base_ll']:.4f}  (acc {bt_m['acc']:.3f})")

section("4b) Backtest walk-forward pe cele 5 campionate (același model final, antrenat doar pe meciurile dinaintea fiecărui sezon)")
TOP5 = ("LEAGUE_ENG", "LEAGUE_ESP", "LEAGUE_ITA", "LEAGUE_GER", "LEAGUE_FRA")
btl = cm.walk_forward(feat, seasons, train_on="all", comps=TOP5)
dl = btl.predictions
pl_ = dl[cols].to_numpy()
yl = dl["Result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
predl = pl_.argmax(1)
nl = len(dl)
okl = (predl == yl).astype(float)
pbl = dl[[f"p_base_{o}" for o in "HDA"]].to_numpy()
ll_ml = -np.log(np.clip(pl_[np.arange(nl), yl], 1e-9, 1))
ll_bl = -np.log(np.clip(pbl[np.arange(nl), yl], 1e-9, 1))
rng = np.random.default_rng(1)
accs_l, gains_l = [], []
for _ in range(2000):
    i = rng.integers(0, nl, nl)
    accs_l.append(okl[i].mean())
    gains_l.append((ll_bl[i] - ll_ml[i]).mean())
acc_ci_l, gain_ci_l = np.percentile(accs_l, [2.5, 97.5]), np.percentile(gains_l, [2.5, 97.5])
b_acc_l = float((pbl.argmax(1) == yl).mean())
print(f"  {nl} meciuri | acuratețe {okl.mean():.4f} IC95% [{acc_ci_l[0]:.4f}, {acc_ci_l[1]:.4f}] | bază (mereu gazdele) {b_acc_l:.4f} | "
      f"log-loss {ll_ml.mean():.4f} vs bază {ll_bl.mean():.4f} (câștig IC95% [{gain_ci_l[0]:.4f}, {gain_ci_l[1]:.4f}])")
print("  Predicții pe clase:", dict(zip("HDA", (np.bincount(predl, minlength=3) / nl).round(3))), "| reale:", dict(zip("HDA", (np.bincount(yl, minlength=3) / nl).round(3))))
confl = pl_.max(1)
calib_l = []
for lo, hi in [(0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)]:
    mk = (confl >= lo) & (confl < hi)
    if mk.sum():
        calib_l.append(dict(bucket=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(mk.sum()), avg_conf=float(confl[mk].mean()), hit=float((predl[mk] == yl[mk]).mean())))
        print(f"  încredere [{lo:.1f},{hi:.1f})  n={mk.sum():5d}  încredere medie={confl[mk].mean():.3f}  corecte={(predl[mk] == yl[mk]).mean():.3f}")
per_l, per_c = {}, {}
for s_, g_ in dl.groupby("Season"):
    r_ = cm.score_probs(g_["Result"], g_[cols].to_numpy())
    b_ = cm.score_probs(g_["Result"], g_[[f"p_base_{o}" for o in "HDA"]].to_numpy())
    per_l[s_] = dict(n=r_["n"], acc=round(r_["accuracy"], 3), ll=round(r_["log_loss"], 3), base_acc=round(b_["accuracy"], 3), base_ll=round(b_["log_loss"], 3))
for c_, g_ in dl.groupby("Competition"):
    r_ = cm.score_probs(g_["Result"], g_[cols].to_numpy())
    b_ = cm.score_probs(g_["Result"], g_[[f"p_base_{o}" for o in "HDA"]].to_numpy())
    per_c[c_] = dict(n=r_["n"], acc=round(r_["accuracy"], 4), ll=round(r_["log_loss"], 4), base_acc=round(b_["accuracy"], 4), base_ll=round(b_["log_loss"], 4))
    print(f"  {c_:<11} n={r_['n']:5d} acc={r_['accuracy']:.3f} (bază {b_['accuracy']:.3f}) LL={r_['log_loss']:.4f} (bază {b_['log_loss']:.4f})")
print("  pe sezoane:", {k: v["acc"] for k, v in per_l.items()})

rows = []
for s_ in seasons:
    test = feat[feat.Competition.isin(TOP5) & (feat.Season == s_)]
    train = feat[feat.Date < test.Date.min()]
    gm = cm.fit_goal_model(train)
    trl = train[train.Competition.isin(TOP5)]
    base_o = ((trl.FTHG + trl.FTAG) > 2.5).mean()
    base_b = ((trl.FTHG > 0) & (trl.FTAG > 0)).mean()
    for mat, (_, r) in zip(gm.matrices(test), test.iterrows()):
        mk = market_probabilities(mat, 2.5)
        rows.append((mk["over_2.5"], mk["btts_yes"], int(r.FTHG + r.FTAG > 2.5), int(r.FTHG > 0 and r.FTAG > 0), base_o, base_b))
gl = pd.DataFrame(rows, columns=["o25", "btts", "yo", "yb", "bo", "bb"])
ou_l = dict(model_ll=_ll(gl.yo, gl.o25), base_ll=_ll(gl.yo, gl.bo), acc=float(((gl.o25 > .5) == gl.yo).mean()), base_acc=float(max(gl.yo.mean(), 1 - gl.yo.mean())))
bt_l = dict(model_ll=_ll(gl.yb, gl.btts), base_ll=_ll(gl.yb, gl.bb), acc=float(((gl.btts > .5) == gl.yb).mean()), base_acc=float(max(gl.yb.mean(), 1 - gl.yb.mean())))
print(f"  Peste 2.5: LL model {ou_l['model_ll']:.4f} vs bază {ou_l['base_ll']:.4f}  (acc {ou_l['acc']:.3f}, bază-majoritate {ou_l['base_acc']:.3f})")
print(f"  BTTS     : LL model {bt_l['model_ll']:.4f} vs bază {bt_l['base_ll']:.4f}  (acc {bt_l['acc']:.3f}, bază-majoritate {bt_l['base_acc']:.3f})")
leagues_summary = dict(
    seasons=f"{seasons[0]}..{seasons[-1]}", n=int(nl), acc=float(okl.mean()), acc_ci95=[float(x) for x in acc_ci_l], base_acc=b_acc_l,
    log_loss=float(ll_ml.mean()), base_log_loss=float(ll_bl.mean()), ll_gain_ci95=[float(x) for x in gain_ci_l],
    draw_rate=float((yl == 1).mean()), predicted_class_share={o: float(v) for o, v in zip("HDA", np.bincount(predl, minlength=3) / nl)},
    calibration=calib_l, per_season=per_l, per_competition=per_c, over25=ou_l, btts=bt_l)

section("4c) Backtest walk-forward pe Europa League și Conference League (istoric openfootball; același model final)")


def backtest_block(comp, test_seasons, seed):
    """Același tip de rezumat ca pentru campionate, plus pe tipuri de meci după istoricul intern al cluburilor (ca la CL)."""
    bt_ = cm.walk_forward(feat, test_seasons, train_on="all", comps=(comp,))
    d_ = bt_.predictions
    p_ = d_[cols].to_numpy()
    y_ = d_["Result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    pb_ = d_[[f"p_base_{o}" for o in "HDA"]].to_numpy()
    pr_ = p_.argmax(1)
    n_ = len(d_)
    ok_ = (pr_ == y_).astype(float)
    ll_m_ = -np.log(np.clip(p_[np.arange(n_), y_], 1e-9, 1))
    ll_b_ = -np.log(np.clip(pb_[np.arange(n_), y_], 1e-9, 1))
    rg = np.random.default_rng(seed)
    a_, g_ = [], []
    for _ in range(2000):
        i = rg.integers(0, n_, n_)
        a_.append(ok_[i].mean())
        g_.append((ll_b_[i] - ll_m_[i]).mean())
    ci_a, ci_g = np.percentile(a_, [2.5, 97.5]), np.percentile(g_, [2.5, 97.5])
    base_acc_ = float((pb_.argmax(1) == y_).mean())
    print(f"  {comp}: {n_} meciuri | acuratețe {ok_.mean():.4f} IC95% [{ci_a[0]:.4f}, {ci_a[1]:.4f}] | bază {base_acc_:.4f} | "
          f"log-loss {ll_m_.mean():.4f} vs {ll_b_.mean():.4f} (câștig IC95% [{ci_g[0]:.4f}, {ci_g[1]:.4f}])")
    cf_ = p_.max(1)
    cal_ = []
    for lo, hi in [(0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)]:
        mk = (cf_ >= lo) & (cf_ < hi)
        if mk.sum():
            cal_.append(dict(bucket=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(mk.sum()), avg_conf=float(cf_[mk].mean()), hit=float((pr_[mk] == y_[mk]).mean())))
            print(f"     încredere [{lo:.1f},{hi:.1f})  n={mk.sum():4d}  încredere medie={cf_[mk].mean():.3f}  corecte={(pr_[mk] == y_[mk]).mean():.3f}")
    per_ = {}
    for s_, g2 in d_.groupby("Season"):
        r_ = cm.score_probs(g2["Result"], g2[cols].to_numpy())
        b_ = cm.score_probs(g2["Result"], g2[[f"p_base_{o}" for o in "HDA"]].to_numpy())
        per_[s_] = dict(n=r_["n"], acc=round(r_["accuracy"], 3), ll=round(r_["log_loss"], 3), base_acc=round(b_["accuracy"], 3), base_ll=round(b_["log_loss"], 3))
    dh_ = d_.copy()
    dh_["hist"] = [("both" if (first_dom_all.get(h_, pd.Timestamp.max) < dt_ and first_dom_all.get(a2, pd.Timestamp.max) < dt_)
                    else ("none" if (first_dom_all.get(h_, pd.Timestamp.max) >= dt_ and first_dom_all.get(a2, pd.Timestamp.max) >= dt_) else "one"))
                   for h_, a2, dt_ in zip(dh_["HomeId"], dh_["AwayId"], dh_["Date"])]
    byh_ = {}
    for gname, x in dh_.groupby("hist"):
        r_ = cm.score_probs(x["Result"], x[cols].to_numpy())
        b_ = cm.score_probs(x["Result"], x[[f"p_base_{o}" for o in "HDA"]].to_numpy())
        byh_[gname] = dict(n=r_["n"], acc=r_["accuracy"], ll=r_["log_loss"], base_acc=b_["accuracy"], base_ll=b_["log_loss"])
        print(f"     istoric intern: {gname:<5} n={r_['n']:4d} acc={r_['accuracy']:.3f} (bază {b_['accuracy']:.3f}) LL={r_['log_loss']:.3f} (bază {b_['log_loss']:.3f})")
    print("     pe sezoane:", {k: v["acc"] for k, v in per_.items()})
    rows_ = []
    for s_ in test_seasons:
        test_ = feat[(feat.Competition == comp) & (feat.Season == s_)]
        train_ = feat[feat.Date < test_.Date.min()]
        gm_ = cm.fit_goal_model(train_)
        tr_c = train_[train_.Competition.isin(("CL", "EL", "ECL"))]
        bo_ = ((tr_c.FTHG + tr_c.FTAG) > 2.5).mean()
        bb_ = ((tr_c.FTHG > 0) & (tr_c.FTAG > 0)).mean()
        for mat, (_, r) in zip(gm_.matrices(test_), test_.iterrows()):
            mk = market_probabilities(mat, 2.5)
            rows_.append((mk["over_2.5"], mk["btts_yes"], int(r.FTHG + r.FTAG > 2.5), int(r.FTHG > 0 and r.FTAG > 0), bo_, bb_))
    g3 = pd.DataFrame(rows_, columns=["o25", "btts", "yo", "yb", "bo", "bb"])
    ou_ = dict(model_ll=_ll(g3.yo, g3.o25), base_ll=_ll(g3.yo, g3.bo), acc=float(((g3.o25 > .5) == g3.yo).mean()), base_acc=float(max(g3.yo.mean(), 1 - g3.yo.mean())))
    bt2_ = dict(model_ll=_ll(g3.yb, g3.btts), base_ll=_ll(g3.yb, g3.bb), acc=float(((g3.btts > .5) == g3.yb).mean()), base_acc=float(max(g3.yb.mean(), 1 - g3.yb.mean())))
    print(f"     Peste 2.5: LL {ou_['model_ll']:.4f} vs {ou_['base_ll']:.4f} (acc {ou_['acc']:.3f}, majoritate {ou_['base_acc']:.3f}) | BTTS: LL {bt2_['model_ll']:.4f} vs {bt2_['base_ll']:.4f} (acc {bt2_['acc']:.3f}, majoritate {bt2_['base_acc']:.3f})")
    summ = dict(seasons=f"{test_seasons[0]}..{test_seasons[-1]}", n=int(n_), acc=float(ok_.mean()), acc_ci95=[float(x) for x in ci_a], base_acc=base_acc_,
                log_loss=float(ll_m_.mean()), base_log_loss=float(ll_b_.mean()), ll_gain_ci95=[float(x) for x in ci_g],
                draw_rate=float((y_ == 1).mean()), predicted_class_share={o: float(v) for o, v in zip("HDA", np.bincount(pr_, minlength=3) / n_)},
                calibration=cal_, per_season=per_, by_history=byh_, over25=ou_, btts=bt2_)
    return summ, (cf_, pr_, y_)


first_dom_all = {}
for r in feat[feat.Competition.str.startswith("LEAGUE_")].itertuples(index=False):
    for cl_ in (r.HomeId, r.AwayId):
        first_dom_all.setdefault(cl_, r.Date)
el_seasons = [ec.season_label(y) for y in range(2020, 2025)]
ecl_seasons = [ec.season_label(y) for y in range(2021, 2025)]
el_summary, (cf_el, pr_el, y_el) = backtest_block("EL", el_seasons, 2)
ecl_summary, (cf_ecl, pr_ecl, y_ecl) = backtest_block("ECL", ecl_seasons, 3)
cf_pool, pr_pool, y_pool = np.concatenate([cf_el, cf_ecl]), np.concatenate([pr_el, pr_ecl]), np.concatenate([y_el, y_ecl])
pooled_cal = []
print("  EL + ECL la un loc (tabelul pentru etichetele de încredere din interfață):")
for lo, hi in [(0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, 1.01)]:
    mk = (cf_pool >= lo) & (cf_pool < hi)
    if mk.sum():
        pooled_cal.append(dict(bucket=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(mk.sum()), avg_conf=float(cf_pool[mk].mean()), hit=float((pr_pool[mk] == y_pool[mk]).mean())))
        print(f"     încredere [{lo:.1f},{hi:.1f})  n={mk.sum():4d}  încredere medie={cf_pool[mk].mean():.3f}  corecte={(pr_pool[mk] == y_pool[mk]).mean():.3f}")
extra_cups_summary = dict(EL=el_summary, ECL=ecl_summary, pooled_calibration=pooled_cal)

section("4d) Pronosticul (cups_picks.py): cât de des a ieșit, în walk-forward, fiecare tip de recomandare (praguri fixe, nereglate)")
picks_summary = dict(thresholds=dict(main_min_p=cpk.MAIN_MIN_P, double_min_p=cpk.DOUBLE_MIN_P, ou25_min_p=cpk.OU25_MIN_P, o15_min_p=cpk.O15_MIN_P,
                                      value_min_ev=cpk.VALUE_MIN_EV, value_min_p=cpk.VALUE_MIN_P))
_frames = {
    "cup": cpk.market_frame(feat, seasons, ("CL",)),
    "league": cpk.market_frame(feat, seasons, TOP5),
    "euro2": pd.concat([cpk.market_frame(feat, el_seasons, ("EL",)), cpk.market_frame(feat, ecl_seasons, ("ECL",))], ignore_index=True),
}
for _k, _fr in _frames.items():
    picks_summary[_k] = cpk.evaluate_picks(_fr)
    _r = picks_summary[_k]
    print(f"  {_k}: {_r['n']} meciuri | cu orice pronostic: {_r['share_with_any_pick']:.1%} | cu pronostic principal: {_r['share_main']:.1%}")
    for _kk, _v in _r.items():
        if isinstance(_v, dict):
            print(f"     {_kk:<13} n={_v['n']:5d}  probabilitate medie dată de model {_v['avg_prob']:.3f}  ieșit în realitate {_v['hit']:.3f}")

section("4e) Evenimente neobișnuite (cups_exotics.py): calibrare pe piață + validarea selecției «cele mai ciudate 5» (walk-forward)")
_efr = {"cup": cx.exotic_frame(feat, seasons, ("CL",)), "league": cx.exotic_frame(feat, seasons, TOP5)}
_el, _ecl = cx.exotic_frame(feat, el_seasons, ("EL",)), cx.exotic_frame(feat, ecl_seasons, ("ECL",))
_efr["euro2"] = {k: (np.vstack([_el[k], _ecl[k]]) if k != "season" else np.concatenate([_el[k], _ecl[k]])) for k in _el}
exotics_summary = dict(thresholds=dict(notable_min_p=cx.NOTABLE_MIN_P, notable_min_lift=cx.NOTABLE_MIN_LIFT))
for _k, _fr in _efr.items():
    _ev = cx.evaluate_exotics(_fr)
    _ev["notable"] = cx.evaluate_notable(_fr)
    exotics_summary[_k] = _ev
    _o = _ev["notable"]["overall"]
    print(f"  {_k}: {_ev['n']} meciuri | cele 5 evenimente alese: {_o['n']} alegeri, probabilitate dată de model {_o['avg_prob']:.3f}, ieșite {_o['actual']:.3f}, "
          f"frecvența obișnuită {_o['usual']:.3f} | cel mai probabil scor exact: prezis {_ev['exact_score']['top1_pred']:.3f}, ieșit {_ev['exact_score']['top1_hit']:.3f}")
    for _mid, _v in _ev["markets"].items():
        print(f"     {_mid:<17} obișnuit {_v['base_rate']:.3f} | model {_v['mean_pred']:.3f} | real {_v['actual_rate']:.3f} | câștig log-loss {_v['gain']:+.4f} ({cx.signal_tier(_v)})")

section("5) Marcatori (campionate cu marcatori înregistrați, sezonul 2025-26)")
players = {}
if any(len(x) for x in matches["HomeScorers"]):
    gm_p = cm.fit_goal_model(feat[feat.Date < pd.Timestamp("2025-11-01")])
    A = cp.backtest_players(matches, feat, gm_p, "2025-11-01", "2026-02-15")
    B = cp.backtest_players(matches, feat, gm_p, "2026-02-15", "2026-06-30")
    for nm, r in (("fereastra de reglaj", A), ("HOLD-OUT", B)):
        print(f"  {nm}: {r['team_matches']} echipă-meciuri | primul propus marchează {r['top1_hit_rate']:.1%} (estimat {r['top1_predicted']:.1%}) | "
              f"≥1 din primii 3: {r['top3_any_hit_rate']:.1%} (estimat {r['top3_any_predicted']:.1%}) | log-loss {r['logloss']:.4f} vs constantă {r['logloss_constant_baseline']:.4f}")
    players = dict(tuning=A, holdout=B)
    (HERE / "cups_players_backtest.json").write_text(json.dumps(players, indent=1, default=float), encoding="utf-8")
else:
    print("  (nu există marcatori în date)")

section("6) Salvare + exemplu")
first_dom = {}
for r in feat[feat.Competition.str.startswith("LEAGUE_")].itertuples(index=False):
    for cl_ in (r.HomeId, r.AwayId):
        first_dom.setdefault(cl_, r.Date)
d["hist"] = [("both" if (first_dom.get(h_, pd.Timestamp.max) < dt and first_dom.get(a_, pd.Timestamp.max) < dt)
              else ("none" if (first_dom.get(h_, pd.Timestamp.max) >= dt and first_dom.get(a_, pd.Timestamp.max) >= dt) else "one"))
             for h_, a_, dt in zip(d["HomeId"], d["AwayId"], d["Date"])]
by_hist = {}
for gname, x in d.groupby("hist"):
    r_ = cm.score_probs(x["Result"], x[cols].to_numpy())
    b_ = cm.score_probs(x["Result"], x[[f"p_base_{o}" for o in "HDA"]].to_numpy())
    by_hist[gname] = dict(n=r_["n"], acc=r_["accuracy"], ll=r_["log_loss"], base_acc=b_["accuracy"])
    print(f"  istoric intern: {gname:<5} n={r_['n']:4d} acc={r_['accuracy']:.3f} (bază {b_['accuracy']:.3f})")
summary = dict(leagues=leagues_summary, extra_cups=extra_cups_summary, picks=picks_summary, exotics=exotics_summary, by_history=by_hist, seasons=f"{seasons[0]}..{seasons[-1]}", n=int(n), models=bt.by_model, per_season=per,
               acc_ci95=[float(x) for x in acc_ci], ll_gain_ci95=[float(x) for x in gain_ci], calibration=calib,
               over25=ou, btts=bt_m, final=dict(features=cm.FINAL_OUTCOME_FEATURES, C=cm.FINAL_C, blend_w=cm.FINAL_BLEND_W),
               predicted_class_share={o: float(v) for o, v in zip("HDA", np.bincount(pred, minlength=3) / n)})
(HERE / "cups_backtest_summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
print("Scris: cups_backtest_summary.json (+ cups_players_backtest.json)")
pr = cm.fit_predictor(feat, state, registry=reg)
cid_a, cid_b = reg.find("Real Madrid"), reg.find("Arsenal")
if cid_a and cid_b:
    fx = pd.DataFrame([dict(Date=pd.Timestamp.today().normalize(), HomeId=cid_a, AwayId=cid_b, Stage="League, Matchday 3")])
    print(pr.predict(fx).T.to_string())
