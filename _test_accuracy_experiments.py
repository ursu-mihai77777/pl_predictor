"""
Test offline pentru accuracy_experiments.py (experimentele de acuratețe din README 8.12), pe date sintetice cu adevărul cunoscut:
  * ratingul «înghețat»: la 0 zile = ratingul real, la un orizont uriaș = ratingul inițial, la 30 de zile = calculat de mână, fără viitor;
  * plusul/minusul de atac și apărare pe echipă își regăsește valorile plantate, e tras spre zero de penalizare și «uită» când echipele se schimbă;
  * matricea Dixon-Coles vectorizată = poisson_model.score_matrix;
  * experimentul de date învechite la 0 zile = backtest-ul de producție (cm.walk_forward), iar fără ratinguri (orizont uriaș) scade acuratețea;
  * reantrenarea lunară nu vede viitorul (schimb rezultatele de după o dată -> golurile așteptate dinainte rămân identice).
"""
import logging

import numpy as np
import pandas as pd

import accuracy_experiments as ax
import cups_inference as ci
import cups_model as cm
import poisson_model as pm

logging.disable(logging.CRITICAL)


def world(seed=3, n_clubs=14, seasons=8, flip_from=6, strength_sd=0.6):
    """Forță (Elo o prinde) + plus/minus de atac și apărare independent de forță; din sezonul `flip_from` atacul își schimbă semnul."""
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, strength_sd, n_clubs)
    att_old, de = rng.normal(0, 0.35, n_clubs), rng.normal(0, 0.25, n_clubs)
    att_new = -att_old
    ids = [f"ENG:club{i:02d}" for i in range(n_clubs)]
    recs = []
    d0 = pd.Timestamp("2018-08-10")
    for s in range(seasons):
        att = att_old if s < flip_from else att_new
        day = d0 + pd.Timedelta(days=364 * s)
        for rnd in range(2 * (n_clubs - 1)):
            perm = rng.permutation(n_clubs)
            for k in range(0, n_clubs, 2):
                h, a = perm[k], perm[k + 1]
                lam = np.exp(0.30 + 0.5 * (strength[h] - strength[a]) + 0.1 + att[h] + de[a])
                mu = np.exp(0.30 - 0.5 * (strength[h] - strength[a]) + att[a] + de[h])
                recs.append(dict(Date=day + pd.Timedelta(days=7 * rnd), Competition="LEAGUE_ENG", Home=ids[h], Away=ids[a], HomeId=ids[h], AwayId=ids[a],
                                 FTHG=int(rng.poisson(lam)), FTAG=int(rng.poisson(mu)), Stage="", StageType="league"))
    return ci.make_match_rows(recs), ids, att_old, att_new, de


M, IDS, ATT_OLD, ATT_NEW, DEF = world()
feat, _ = cm.build_feature_table(M)
feat = feat.reset_index(drop=True)

print("=" * 70)
print("1) Rating «înghețat»: 0 zile = real, orizont uriaș = rating inițial, 30 de zile = calculat de mână")
print("=" * 70)
eh0, ea0 = ax.frozen_ratings(feat, 0)
assert np.array_equal(eh0, feat["elo_home"].to_numpy()) and np.array_equal(ea0, feat["elo_away"].to_numpy())
ehB, eaB = ax.frozen_ratings(feat, 10 ** 5)
first = {}
for r in feat.itertuples():
    first.setdefault(r.HomeId, r.elo_home)
    first.setdefault(r.AwayId, r.elo_away)
assert all(abs(ehB[i] - first[feat.at[i, "HomeId"]]) < 1e-9 and abs(eaB[i] - first[feat.at[i, "AwayId"]]) < 1e-9 for i in range(len(feat))), "orizont uriaș = ratingul de la primul meci"
eh30, ea30 = ax.frozen_ratings(feat, 30)
rng = np.random.default_rng(0)
for i in rng.integers(0, len(feat), 60):
    for side, arr in (("HomeId", eh30), ("AwayId", ea30)):
        team, when = feat.at[i, side], feat.at[i, "Date"]
        # de mână: primul meci al echipei de la (data - 30 de zile) încolo; ratingul DINAINTE de el
        pool = [(feat.at[j, "Date"], j) for j in range(i + 1) if team in (feat.at[j, "HomeId"], feat.at[j, "AwayId"]) and feat.at[j, "Date"] >= when - pd.Timedelta(days=30)]
        j = min(pool)[1]
        want = feat.at[j, "elo_home"] if feat.at[j, "HomeId"] == team else feat.at[j, "elo_away"]
        assert abs(arr[i] - want) < 1e-9, (i, side, arr[i], want)
changed = ((np.abs(eh30 - eh0) > 1e-9) | (np.abs(ea30 - ea0) > 1e-9)).mean()
assert 0.3 < changed < 1.0, "înghețarea la 30 de zile trebuie să schimbe ratingul la multe meciuri, dar nu la toate"
print(f"OK — {changed:.0%} din rândurile au rating diferit la 30 de zile; verificat de mână pe 120 de cazuri.\n")

print("=" * 70)
print("2) Plus/minus de atac și apărare: regăsește valorile plantate, e tras spre zero, «uită»")
print("=" * 70)
# Fără alt model care să explice forța (forța = 0, golurile medii constante): ce găsește funcția trebuie să fie chiar plusul/minusul plantat.
M2, IDS2, ATT_OLD2, ATT_NEW2, DEF2 = world(seed=5, strength_sd=0.0)
feat2, _ = cm.build_feature_table(M2)
feat2 = feat2.reset_index(drop=True)
index = ax.team_index(feat2)
order = [index[c] for c in IDS2]
seas = sorted(feat2["Season"].unique())
base_h, base_a = np.full(len(feat2), feat2["FTHG"].mean()), np.full(len(feat2), feat2["FTAG"].mean())
old = (feat2["Season"] < seas[6]).to_numpy()
tr_old = feat2[old]
ref_old = tr_old["Date"].max() + pd.Timedelta(days=1)
att, de = ax.fit_team_adjustment(tr_old, base_h[old], base_a[old], ref_old, 0.0, 1e-3, index)
c_att, c_de = np.corrcoef(att[order], ATT_OLD2)[0, 1], np.corrcoef(de[order], DEF2)[0, 1]
assert c_att > 0.9 and c_de > 0.85, (c_att, c_de)
slope = np.polyfit(ATT_OLD2, att[order], 1)[0]
assert 0.7 < slope <= 1.05, f"regresie spre zero ușoară, nu inflație: pantă {slope:.2f}"
print(f"  fără uitare, sezoane stabile: corelație atac {c_att:.2f}, apărare {c_de:.2f}, pantă {slope:.2f} față de valorile plantate")
att_big, de_big = ax.fit_team_adjustment(tr_old, base_h[old], base_a[old], ref_old, 0.0, 50.0, index)
assert np.abs(att_big).max() < 0.02 and np.abs(de_big).max() < 0.02, "penalizare mare = fără ajustări"
assert np.abs(att).max() > 0.2, "penalizare mică = ajustări vizibile"
end = feat2["Date"].max() + pd.Timedelta(days=1)
a_flat, _ = ax.fit_team_adjustment(feat2, base_h, base_a, end, 0.0, 1e-3, index)
a_decay, _ = ax.fit_team_adjustment(feat2, base_h, base_a, end, 2.0, 1e-3, index)
c_flat, c_decay = np.corrcoef(a_flat[order], ATT_NEW2)[0, 1], np.corrcoef(a_decay[order], ATT_NEW2)[0, 1]
assert c_decay > 0.5 and c_decay > c_flat + 0.5, ("uitarea trebuie să urmărească schimbarea", c_flat, c_decay)
print(f"  atacul își schimbă semnul în ultimele 2 sezoane: față de valorile NOI, fără uitare {c_flat:+.2f}, cu uitare {c_decay:+.2f}")
unseen = {t: i for i, t in enumerate(sorted(set(feat["HomeId"]) | set(feat["AwayId"]) | {"ENG:nou"}))}
a_u, d_u = ax.fit_team_adjustment(feat2, base_h, base_a, end, 1.0, 1e-3, unseen)
assert a_u[unseen["ENG:nou"]] == 0 and d_u[unseen["ENG:nou"]] == 0, "un club fără meciuri rămâne la 0 (exact modelul de bază)"
z = ax.fit_team_adjustment(feat2.iloc[:0], np.array([]), np.array([]), end, 1.0, 1e-3, index)
assert not z[0].any() and not z[1].any() and len(z[0]) == len(index)
print("OK\n")

print("=" * 70)
print("3) dc_probs (vectorizat) = poisson_model.score_matrix + market_probabilities")
print("=" * 70)
rng = np.random.default_rng(1)
lam, mu, rho = rng.uniform(0.3, 3.5, 40), rng.uniform(0.3, 3.0, 40), rng.uniform(-0.2, 0.05, 40)
P, O25, BT = ax.dc_probs(lam, mu, rho)
assert np.allclose(P.sum(1), 1)
for k in range(40):
    mk = pm.market_probabilities(pm.score_matrix(lam[k], mu[k], rho[k], max_goals=ax.MAX_GOALS))
    assert abs(P[k, 0] - mk["home_win"]) < 1e-9 and abs(P[k, 1] - mk["draw"]) < 1e-9 and abs(P[k, 2] - mk["away_win"]) < 1e-9
    assert abs(O25[k] - mk["over_2.5"]) < 1e-9 and abs(BT[k] - mk["btts_yes"]) < 1e-9
print("OK\n")

print("=" * 70)
print("4) Experimentul A: la 0 zile = backtest-ul de producție; fără ratinguri (orizont uriaș) acuratețea scade")
print("=" * 70)
test_seasons = [s for s in sorted(feat["Season"].unique())][3:]
res = ax.staleness_experiment(feat, horizons=(0, 30, 10 ** 5), first_test_season=test_seasons[0], last_test_season=test_seasons[-1], groups={"Liga": ("LEAGUE_ENG",)}, n_boot=100)
wf = cm.walk_forward(feat, test_seasons, train_on="all", comps=("LEAGUE_ENG",))
pl = wf.predictions
acc_wf = float((pl[["p_lr_H", "p_lr_D", "p_lr_A"]].to_numpy().argmax(1) == pl["Result"].map({"H": 0, "D": 1, "A": 2}).to_numpy()).mean())
assert res["Liga"]["n"] == len(pl) and abs(res["Liga"][0]["acc"] - acc_wf) < 1e-12, (res["Liga"][0]["acc"], acc_wf)
assert abs(res["Liga"][0]["ll"] - wf.by_model["lr"]["log_loss"]) < 1e-9, "același log-loss ca backtest-ul de producție"
assert res["Liga"][10 ** 5]["acc"] < res["Liga"][0]["acc"] - 0.02 and res["Liga"][10 ** 5]["d_ll"] > 0.02, res["Liga"]
lo, hi = res["Liga"][30]["d_acc_ci"]
assert lo <= res["Liga"][30]["d_acc"] <= hi
print(f"OK — acuratețe {res['Liga'][0]['acc']:.3f} (identică cu walk_forward), fără ratinguri {res['Liga'][10 ** 5]['acc']:.3f}.\n")

print("=" * 70)
print("5) Experimentul B: reantrenarea lunară nu vede viitorul; sinteza alege pe selecție și raportează pe restul")
print("=" * 70)
M5, *_ = world(seed=7, seasons=10, flip_from=99)           # efecte plantate STABILE (fără schimbare de regim), 10 sezoane
feat, _ = cm.build_feature_table(M5)
feat = feat.reset_index(drop=True)
kw = dict(xis=(0.05,), alphas=(1e-2,), first_month="2021-09", last_month="2026-06", log=lambda *_: None)
R = ax.team_strength_runs(feat, **kw)
cut = pd.Timestamp("2024-03-01")
feat2 = feat.copy()
m2 = feat2["Date"] >= cut
feat2.loc[m2, "FTHG"] = feat2.loc[m2, "FTHG"] + 4
R2 = ax.team_strength_runs(feat2, **kw)
assert len(R) == len(R2) > 500
early = R["Date"] < cut
assert early.sum() > 100
# lunile de dinainte de 1 martie 2024 (modelul vede doar trecutul): identice; luna martie și următoarele: diferite
before_month = R["Date"] < pd.Timestamp("2024-03-01")
for col in ("lam0", "mu0", "lam_0.05_0.01", "mu_0.05_0.01", "p_lr_H"):
    assert np.allclose(R.loc[before_month, col].to_numpy(), R2.loc[before_month, col].to_numpy(), atol=1e-12), f"{col}: scurgere din viitor"
later = R["Date"] >= pd.Timestamp("2024-05-01")
assert not np.allclose(R.loc[later, "lam0"].to_numpy(), R2.loc[later, "lam0"].to_numpy()), "controlul negativ: după schimbare predicțiile trebuie să difere"
S = ax.summarize_team_strength(R, select_until="2023-09-01", xis=(0.05,), alphas=(1e-2,), weights=(0.75, 0.5))
assert S["n_select"] + S["n_holdout"] == len(R) and S["chosen_1x2"]["xi"] == 0.05 and S["chosen_1x2"]["w"] in (0.75, 0.5)
t5 = S["holdout_production_weight"]["Top5"]
assert t5["n"] == S["n_holdout"] and "CL" not in S["holdout_production_weight"], "grupele fără meciuri sunt omise"
assert t5["d_o25"] < 0 and t5["d_btts"] < 0, ("în lumea sintetică, cu efecte plantate, Peste/Sub 2.5 și BTTS trebuie să se îmbunătățească", t5)   # puncte, nu intervale: 518 meciuri nu dau putere statistică
P0, O0, _B0 = ax.dc_probs(R["lam0"], R["mu0"], R["rho"])
P1, O1, _B1 = ax.dc_probs(R["lam_0.05_0.01"], R["mu_0.05_0.01"], R["rho"])
o25 = ((R["FTHG"] + R["FTAG"]) >= 3).to_numpy().astype(float)
pooled = float((ax._llb(O1, o25) - ax._llb(O0, o25)).mean())
assert pooled < -0.01, f"pe toate cele {len(R)} meciuri, câștigul la Peste 2.5 trebuie să fie clar: {pooled:+.4f}"
assert t5["d_o25_ci"][0] <= t5["d_o25"] <= t5["d_o25_ci"][1]
assert set(S["per_season_top5"]) <= set(R.loc[R["Date"] >= pd.Timestamp("2023-09-01"), "Season"])
print(f"OK — Δ log-loss Peste 2.5 în lumea sintetică: {pooled:+.4f} pe toate meciurile ({t5['d_o25']:+.4f} pe perioada de verdict); lunile dinainte de schimbare identice.\n")

print("TOATE TESTELE DE EXPERIMENTE AU TRECUT")
