"""
Teste offline pentru cups_model.py (fără rețea). Date SINTETICE cu forță cunoscută a echipelor, ca să se poată verifica
exact ce trebuie: lipsa scurgerilor din viitor, ultimele 5 meciuri, perspectiva H2H, tur/retur, coerența scor-rezultat.
"""
import logging
import tempfile
import os

import numpy as np
import pandas as pd

import cups_inference as ci
import cups_model as cm

logging.disable(logging.CRITICAL)


def mk(records):
    return ci.make_match_rows(records)


def synthetic(seed=0, n_clubs=12, seasons=6):
    """Campionat + 'CL' între aceleași cluburi; golurile ~ Poisson cu medie dependentă de diferența de forță REALĂ."""
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 0.45, n_clubs)
    ids = [f"ENG:club{i:02d}" for i in range(n_clubs)]
    recs = []
    d0 = pd.Timestamp("2018-08-10")
    for s in range(seasons):
        day = d0 + pd.Timedelta(days=365 * s)
        for rnd in range(2 * (n_clubs - 1)):
            perm = rng.permutation(n_clubs)
            for k in range(0, n_clubs, 2):
                h, a = perm[k], perm[k + 1]
                for comp, off in (("LEAGUE_ENG", 0), ("CL", 3)):
                    if comp == "CL" and rnd % 3:
                        continue
                    lam_h = np.exp(0.25 + 0.5 * (strength[h] - strength[a]) + 0.1)
                    lam_a = np.exp(0.25 - 0.5 * (strength[h] - strength[a]))
                    recs.append(dict(Date=day + pd.Timedelta(days=7 * rnd + off), Competition=comp, Home=ids[h], Away=ids[a],
                                     HomeId=ids[h], AwayId=ids[a], FTHG=int(rng.poisson(lam_h)), FTAG=int(rng.poisson(lam_a)),
                                     Stage="League, Matchday 1" if comp == "CL" else "", StageType="league"))
    return mk(recs), strength, ids


print("=" * 70)
print("1) Elo: sumă zero, direcție corectă, teren neutru fără avantaj")
print("=" * 70)
st = cm.RatingState()
st.update("A", "B", pd.Timestamp("2020-01-01"), 2, 0, "CL", cup=True)
assert abs(st.elo["A"] + st.elo["B"] - 2 * st.cfg.init_unknown_country) < 1e-9 and st.elo["A"] > st.elo["B"]   # sumă zero
st2, st3 = cm.RatingState(), cm.RatingState()
st2.update("A", "B", pd.Timestamp("2020-01-01"), 1, 1, "CL", stage="Round of 16", stage_type="knockout", cup=True)
st3.update("A", "B", pd.Timestamp("2020-01-01"), 1, 1, "CL", stage="Final", stage_type="knockout", cup=True)
# egal acasă: gazda pierde puncte (era favorită prin avantajul terenului); egal pe teren neutru, echipe egale: nimic nu se schimbă
assert st2.elo["A"] < st2.cfg.init_unknown_country < st2.elo["B"], "egal acasă: gazda (favorită prin avantajul terenului) pierde puncte"
assert abs(st3.elo["A"] - st3.elo["B"]) < 1e-9 and abs(st3.elo["A"] - st3.cfg.init_unknown_country) < 1e-9, "egal pe teren neutru între echipe egale: nimic nu se schimbă"
print("OK\n")

print("=" * 70)
print("2) FĂRĂ scurgeri din viitor: feature-urile unui meci nu depind de el și nici de cele de după")
print("=" * 70)
m, strength, ids = synthetic()
feat_full, _ = cm.build_feature_table(m)
k = len(feat_full) // 2
m_cut = m.sort_values("Date", kind="stable").iloc[:k + 1].copy()
feat_cut, _ = cm.build_feature_table(m_cut)
cols = ["elo_diff", "form_pts_diff", "form_gd_diff", "h2h_score", "rest_diff", "leg2_gd"]
assert np.allclose(feat_full.iloc[:k + 1][cols].to_numpy(), feat_cut[cols].to_numpy()), "FAIL: feature-urile unui meci depind de meciuri DE DUPĂ el"
m_mod = m_cut.copy()
last = m_mod.sort_values("Date", kind="stable").index[-1]
m_mod.loc[last, "FTHG"] = int(m_mod.loc[last, "FTHG"]) + 5       # schimb REZULTATUL ultimului meci
feat_mod, _ = cm.build_feature_table(m_mod)
assert np.allclose(feat_cut[cols].to_numpy(), feat_mod[cols].to_numpy()), "FAIL: feature-urile unui meci depind de PROPRIUL lui rezultat"
print(f"OK — {k + 1} meciuri: feature-urile sunt identice indiferent ce se întâmplă după (sau în) meciul respectiv.\n")

print("=" * 70)
print("3) Forma = ULTIMELE 5 meciuri (nu mai multe), în fereastra de 120 de zile")
print("=" * 70)
st = cm.RatingState()
base = pd.Timestamp("2025-01-01")
# 8 meciuri ale lui X: primele 3 înfrângeri grele, ultimele 5 victorii -> forma trebuie să vadă DOAR victoriile
res = [(0, 4)] * 3 + [(2, 0)] * 5
for i, (g, c) in enumerate(res):
    st.update("X", f"O{i}", base + pd.Timedelta(days=i * 5), g, c, "LEAGUE_ENG", cup=False)
f = st._form("X", base + pd.Timedelta(days=60))
expected_pts = (5 * 3 + cm.NEUTRAL_PTS * cm.FORM_SHRINK_K) / (5 + cm.FORM_SHRINK_K)
assert f["n"] == 5 and abs(f["pts"] - expected_pts) < 1e-9, (f["n"], f["pts"], expected_pts)
f_old = st._form("X", base + pd.Timedelta(days=400))          # toate peste 120 zile -> nimic din formă
assert f_old["n"] == 0 and abs(f_old["pts"] - cm.NEUTRAL_PTS) < 1e-9
print("OK — 8 meciuri jucate, forma folosește exact ultimele 5; meciurile > 120 zile nu mai contează.\n")

print("=" * 70)
print("4) H2H: perspectiva gazdei ACTUALE (inversarea gazdă/oaspete schimbă semnul)")
print("=" * 70)
st = cm.RatingState()
st.update("A", "B", pd.Timestamp("2024-03-01"), 3, 0, "CL", cup=True)
st.update("B", "A", pd.Timestamp("2024-09-01"), 0, 1, "CL", cup=True)
h_ab = st._h2h("A", "B", pd.Timestamp("2025-01-01"))
h_ba = st._h2h("B", "A", pd.Timestamp("2025-01-01"))
assert h_ab["n"] == 2 and h_ab["score"] > 0 and h_ba["score"] < 0 and abs(h_ab["score"] + h_ba["score"]) < 1e-9
assert abs(h_ab["gd"] + h_ba["gd"]) < 1e-9 and h_ab["gd"] > 0
assert st._h2h("A", "B", pd.Timestamp("2024-03-01"))["n"] == 0, "FAIL: H2H include meciul din aceeași zi/viitor"
assert st._h2h("A", "B", pd.Timestamp("2035-01-01"))["n"] == 0, "FAIL: H2H nu ar trebui să includă întâlniri mai vechi de 8 ani"
s = cm.h2h_summary(st, "A", "B")
assert (s["n"], s["home_w"], s["draws"], s["home_l"]) == (2, 2, 0, 0)
print("OK — semn corect la inversare, nu include viitorul, fereastra de 8 ani respectată.\n")

print("=" * 70)
print("5) Tur / retur: leg2, leg1_gd din perspectiva gazdei de la retur")
print("=" * 70)
st = cm.RatingState()
st.update("A", "B", pd.Timestamp("2025-03-05"), 3, 0, "CL", stage="Round of 16", stage_type="knockout", season="2024-25", cup=True)
f = st.features("B", "A", pd.Timestamp("2025-03-12"), "Round of 16", "knockout", "2024-25")
assert f["leg2"] == 1 and f["leg1_gd"] == -3.0 and f["leg2_gd"] == -3.0, f       # B (gazdă la retur) a pierdut turul cu 0-3
f_far = st.features("B", "A", pd.Timestamp("2025-06-12"), "Round of 16", "knockout", "2024-25")
assert f_far["leg2"] == 0 and f_far["leg2_gd"] == 0.0
f_lg = st.features("B", "A", pd.Timestamp("2025-03-12"), "League, Matchday 3", "league", "2024-25")
assert f_lg["leg2"] == 0
print("OK\n")

print("=" * 70)
print("6) Walk-forward pe date sintetice: bate baza, nu 'trișează', rezultatele sunt coerente")
print("=" * 70)
m, strength, ids = synthetic(seed=3)
feat, state = cm.build_feature_table(m)
seasons = sorted(feat[feat.Competition == "CL"]["Season"].unique())
bt = cm.walk_forward(feat, seasons[2:], train_on="all")
assert bt.by_model["blend0.75"]["log_loss"] < bt.by_model["base"]["log_loss"] - 0.01, bt.by_model
assert bt.by_model["blend0.75"]["accuracy"] > bt.by_model["base"]["accuracy"], bt.by_model
# seed 'oarbă': dacă amestec rezultatele (etichete aleatoare), modelul NU trebuie să mai bată baza (semn că nu avem scurgeri)
feat_shuf = feat.copy()
rng = np.random.default_rng(1)
perm = rng.permutation(len(feat_shuf))
feat_shuf["Result"] = feat_shuf["Result"].to_numpy()[perm]
feat_shuf["FTHG"] = feat_shuf["FTHG"].to_numpy()[perm]
feat_shuf["FTAG"] = feat_shuf["FTAG"].to_numpy()[perm]
bt_s = cm.walk_forward(feat_shuf, seasons[2:], train_on="all")
gain = bt_s.by_model["base"]["log_loss"] - bt_s.by_model["blend0.75"]["log_loss"]
assert gain < 0.01, f"FAIL: model 'bate' baza pe rezultate amestecate (gain={gain:.4f}) -> scurgere de informație"
print(f"OK — pe date reale-sintetice LL {bt.by_model['blend0.75']['log_loss']:.3f} vs baza {bt.by_model['base']['log_loss']:.3f}; "
      f"pe etichete amestecate câștig {gain:+.4f} (≈0).\n")

print("=" * 70)
print("7) Predictor: probabilități valide, scor coerent cu rezultatul, monotonie, Leg1GD, salvare/încărcare")
print("=" * 70)
pred = cm.fit_predictor(feat, state)
strong = ids[int(np.argmax(strength))]
weak = ids[int(np.argmin(strength))]
when = feat["Date"].max() + pd.Timedelta(days=7)
fx = pd.DataFrame([dict(Date=when, HomeId=strong, AwayId=weak, Stage="League, Matchday 1"),
                   dict(Date=when, HomeId=weak, AwayId=strong, Stage="League, Matchday 1"),
                   dict(Date=when, HomeId=ids[0], AwayId=ids[1], Stage="Round of 16", StageType="knockout", Leg1GD=-2.0),
                   dict(Date=when, HomeId=ids[0], AwayId=ids[1], Stage="Round of 16", StageType="knockout")])
out = pred.predict(fx)
P = out[["ProbHome", "ProbDraw", "ProbAway"]].to_numpy()
assert np.allclose(P.sum(axis=1), 1.0) and (P > 0).all()
assert out.loc[0, "ProbHome"] > out.loc[1, "ProbHome"], "FAIL: cel mai puternic club trebuie să aibă P(victorie) mai mare ca gazdă decât ca oaspete"
assert out.loc[0, "ProbHome"] > out.loc[0, "ProbAway"] and out.loc[1, "ProbAway"] > out.loc[1, "ProbHome"]
for _, r in out.iterrows():
    h, a = map(int, r["PredictedScore"].split("-"))
    assert (h > a) == (r["PredictedResult"] == "H") and (h == a) == (r["PredictedResult"] == "D") and (h < a) == (r["PredictedResult"] == "A"), r.to_dict()
    assert r["ProbOver1.5"] >= r["ProbOver2.5"] >= r["ProbOver3.5"] and 0 < r["ProbBTTS"] < 1
    # probabilitatea scorului EXACT afișat: un scor singur nu poate fi mai probabil decât tot rezultatul din care face parte
    p_res = {"H": r["ProbHome"], "D": r["ProbDraw"], "A": r["ProbAway"]}[r["PredictedResult"]]
    assert 0.01 < r["ScoreProb"] < 0.35 and r["ScoreProb"] < p_res, (r["ScoreProb"], p_res)
# Leg1GD dat manual ajunge în feature-uri (efectul asupra probabilității îl învață modelul din date; pe date sintetice fără
# dubluri eliminatorii coeficientul e ~0, deci verificăm TRANSMITEREA, nu mărimea efectului)
assert out.loc[2, "IsLeg2"] == 1 and out.loc[2, "Leg1GD_used"] == -2.0 and out.loc[3, "IsLeg2"] == 0, out[["IsLeg2", "Leg1GD_used"]]
with tempfile.TemporaryDirectory() as td:
    path = os.path.join(td, "p.joblib")
    cm.save_predictor(pred, path)
    pred2 = cm.load_predictor(path)
    out2 = pred2.predict(fx)
    assert np.allclose(out[["ProbHome", "ProbDraw", "ProbAway"]].to_numpy(), out2[["ProbHome", "ProbDraw", "ProbAway"]].to_numpy())
print("OK — probabilități = 1, favoritul are P mai mare, scor consistent cu rezultatul, Leg1GD folosit, save/load identic.\n")

print("=" * 70)
print("8) Campionate în același model: walk-forward pe LEAGUE_*, fără scurgeri; indicatorul cupă/campionat; faza se ignoră în campionat")
print("=" * 70)
lg_seasons = sorted(feat[feat.Competition == "LEAGUE_ENG"]["Season"].unique())
btl = cm.walk_forward(feat, lg_seasons[2:], train_on="all", comps=("LEAGUE_ENG",))
n_lg = int(feat[(feat.Competition == "LEAGUE_ENG") & feat.Season.isin(lg_seasons[2:])].shape[0])
assert len(btl.predictions) == n_lg and set(btl.predictions["Competition"]) == {"LEAGUE_ENG"}, (len(btl.predictions), n_lg)
assert btl.by_model["blend0.75"]["log_loss"] < btl.by_model["base"]["log_loss"] - 0.01, btl.by_model
feat_sh = feat.copy()
perm_l = np.random.default_rng(2).permutation(len(feat_sh))
for col in ("Result", "FTHG", "FTAG"):
    feat_sh[col] = feat_sh[col].to_numpy()[perm_l]
btl_s = cm.walk_forward(feat_sh, lg_seasons[2:], train_on="all", comps=("LEAGUE_ENG",))
gain_l = btl_s.by_model["base"]["log_loss"] - btl_s.by_model["blend0.75"]["log_loss"]
assert gain_l < 0.01, f"FAIL: câștig pe etichete amestecate la campionate ({gain_l:.4f}) -> scurgere"
# competițiile care nu sunt cerute nu intră în test (CL nu apare când cer doar campionatul și invers)
assert set(cm.walk_forward(feat, seasons[2:], train_on="all").predictions["Competition"]) == {"CL"}, "implicit rămâne CL (compatibil cu versiunea veche)"

# indicatorul is_cup: într-o lume în care CL are MULT mai multe egaluri decât campionatul, același meci primește P(egal) mai mare ca CL
m_d = m.copy()
rd = np.random.default_rng(9)
cl_rows = np.where(m_d["Competition"] == "CL")[0]
flip = rd.choice(cl_rows, size=int(0.5 * len(cl_rows)), replace=False)
m_d.loc[m_d.index[flip], "FTAG"] = m_d.loc[m_d.index[flip], "FTHG"]
feat_d, state_d = cm.build_feature_table(m_d)
pred_d = cm.fit_predictor(feat_d, state_d)
when_d = feat_d["Date"].max() + pd.Timedelta(days=7)
fx_d = pd.DataFrame([dict(Date=when_d, Competition="CL", HomeId=ids[0], AwayId=ids[1], Stage="League, Matchday 1"),
                     dict(Date=when_d, Competition="LEAGUE_ENG", HomeId=ids[0], AwayId=ids[1], Stage="Matchday"),
                     dict(Date=when_d, HomeId=ids[0], AwayId=ids[1], Stage="League, Matchday 1")])      # fără coloană Competition în rând -> CL
out_d = pred_d.predict(fx_d)
assert list(out_d["Competition"]) == ["CL", "LEAGUE_ENG", "CL"], list(out_d["Competition"])
assert out_d.loc[0, "ProbDraw"] > out_d.loc[1, "ProbDraw"] + 0.05, out_d[["Competition", "ProbDraw"]]
assert abs(out_d.loc[0, "ProbDraw"] - out_d.loc[2, "ProbDraw"]) < 1e-12, "fără competiție pe rând = CL"
# într-un campionat, faza eliminatorie și scorul turului se ignoră (nu există tur-retur)
fx_k = pd.DataFrame([dict(Date=when_d, Competition="LEAGUE_ENG", HomeId=ids[0], AwayId=ids[1], Stage="Round of 16", StageType="knockout", Leg1GD=-2.0),
                     dict(Date=when_d, Competition="LEAGUE_ENG", HomeId=ids[0], AwayId=ids[1], Stage="Matchday")])
out_k = pred_d.predict(fx_k)
assert list(out_k["IsLeg2"]) == [0, 0] and np.allclose(out_k.loc[0, ["ProbHome", "ProbDraw", "ProbAway"]].astype(float), out_k.loc[1, ["ProbHome", "ProbDraw", "ProbAway"]].astype(float))
print(f"OK — walk-forward pe campionat: {len(btl.predictions)} meciuri, LL {btl.by_model['blend0.75']['log_loss']:.3f} vs bază {btl.by_model['base']['log_loss']:.3f}; "
      f"etichete amestecate câștig {gain_l:+.4f}; P(egal) CL {out_d.loc[0, 'ProbDraw']:.2f} vs campionat {out_d.loc[1, 'ProbDraw']:.2f}.\n")

print("TOATE TESTELE cups_model AU TRECUT.")
