"""
Teste pentru statisticile de meci (README 8.22): model fără scurgere de date, probabilități, recalibrare, propuneri, registru, integrare.
Date sintetice cu efecte de echipă cunoscute (`_stats_fixture.py`) + referința reală `stats_experiment.json`.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import nbinom

import european_cups as ec
import odds_data as od
import stats_markets as sm
import stats_site as ss
from _stats_fixture import make_history

HERE = Path(__file__).resolve().parent
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta FC", "Epsilon", "Zeta", "Eta", "Theta"]
REG = ec.ClubRegistry()
IDS = [REG.resolve(n, "ENG") for n in NAMES]
hist, eff = make_history(IDS)
fr = ss.build_frame(hist, None)
REF = ss.load_reference()
assert REF and set(REF["stats"]) == {"corners", "cards", "sot", "shots", "fouls"}

print("1. fără scurgere: predicțiile până în ziua D inclusiv nu depind de nimic de după D")
D = pd.Timestamp("2025-03-01")
for stat in ("corners", "fouls", "cards"):
    w1 = sm.walk(fr, stat, 0.95, 5.0, league_col="Competition", home_col="HomeId", away_col="AwayId")
    f2 = fr.copy()
    late = f2["Date"] > D
    rng = np.random.default_rng(1)
    for c in ("HomeCorners", "AwayCorners", "HomeFouls", "AwayFouls", "HomeCards", "AwayCards"):
        f2.loc[late, c] = rng.integers(0, 60, late.sum()).astype(float)             # statistici absurde după D
    w2 = sm.walk(f2, stat, 0.95, 5.0, league_col="Competition", home_col="HomeId", away_col="AwayId")
    same = (~late).to_numpy()
    a, b = w1[same].to_numpy(), w2[same].to_numpy()
    assert np.allclose(a, b, equal_nan=True), f"{stat}: predicțiile până la D s-au schimbat când s-au schimbat meciurile de după D"
    assert not np.allclose(w1[late].to_numpy(), w2[late].to_numpy(), equal_nan=True), "sanity: după D predicțiile TREBUIE să se schimbe"
print("   ok (3 statistici)")

print("2. abilitate: pe ultimul an din date, modelul bate media ligii (log-loss)")
w = sm.walk(fr, "fouls", 0.95, 3.0, league_col="Competition", home_col="HomeId", away_col="AwayId")
test = (fr["Date"] >= "2025-10-10").to_numpy() & w["lam_h"].notna().to_numpy()
tot = (fr["HomeFouls"] + fr["AwayFouls"]).to_numpy()[test]
pm = sm.nb_sf(24.5, (w["lam_h"] + w["lam_a"]).to_numpy()[test], 64.0)
pb = sm.nb_sf(24.5, (w["mu_h"] + w["mu_a"]).to_numpy()[test], 64.0)
y = (tot > 24.5).astype(float)
ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
assert ll(pm) < ll(pb), (ll(pm), ll(pb))
print(f"   log-loss model {ll(pm):.4f} < medie {ll(pb):.4f} (n={test.sum()})")

print("3. calibrare: fără recalibrare, probabilitățile ≥ 0,7 ies cam cât spun (date generate chiar din modelul NB)")
hi = np.maximum(pm, 1 - pm) >= 0.65
side_hit = np.where(pm >= 0.5, y == 1, y == 0)[hi]
avg_p = np.maximum(pm, 1 - pm)[hi].mean()
assert abs(side_hit.mean() - avg_p) < 0.07, (side_hit.mean(), avg_p, hi.sum())
print(f"   spus {avg_p:.3f}, ieșit {side_hit.mean():.3f} (n={hi.sum()})")

print("4. binomiala negativă: sf == 1 − Σ pmf; P(H>A) + P(A>H) + P(egal) = 1; același rezultat ca enumerarea")
for mean, r, L in ((9.7, 64, 9.5), (24.0, 96, 22.5), (4.2, 500, 3.5)):
    p = r / (r + mean)
    assert abs(sm.nb_sf(L, mean, r) - (1 - sum(nbinom.pmf(k, r, p) for k in range(int(L) + 1)))) < 1e-9
lh, la, rs = 5.8, 4.1, 48.0
ks = np.arange(0, 61)
ph, pa = nbinom.pmf(ks, rs, rs / (rs + lh)), nbinom.pmf(ks, rs, rs / (rs + la))
brute_gt = sum(ph[i] * pa[j] for i in range(61) for j in range(61) if i > j)
brute_lt = sum(ph[i] * pa[j] for i in range(61) for j in range(61) if i < j)
brute_eq = sum(ph[i] * pa[i] for i in range(61))
assert abs(sm.prob_home_more(lh, la, rs) - brute_gt) < 1e-6 and abs(sm.prob_home_more(la, lh, rs) - brute_lt) < 1e-6
assert abs(brute_gt + brute_lt + brute_eq - 1) < 1e-6
assert abs(sm.home_more_cond(lh, la, rs) - brute_gt / (brute_gt + brute_lt)) < 1e-6
v = sm.prob_home_more(np.array([lh, la]), np.array([la, lh]), rs)
assert abs(v[0] - brute_gt) < 1e-6 and abs(v[1] - brute_lt) < 1e-6
print("   ok")

print("5. recalibrarea: corectează un model prea sigur, lasă în pace unul calibrat, refuză date prea puține")
rng = np.random.default_rng(3)
praw = rng.uniform(0.05, 0.95, 20000)
lg = np.log(praw / (1 - praw))
yy = (rng.uniform(size=20000) < 1 / (1 + np.exp(-(0.6 * lg + 0.2)))).astype(float)
a, b = sm.fit_calibrator(praw, yy)
assert abs(a - 0.6) < 0.06 and abs(b - 0.2) < 0.06, (a, b)
a2, b2 = sm.fit_calibrator(praw, (rng.uniform(size=20000) < praw).astype(float))
assert abs(a2 - 1) < 0.06 and abs(b2) < 0.06, (a2, b2)
assert sm.fit_calibrator(praw[:100], yy[:100]) is None and sm.fit_calibrator(praw, np.ones(20000)) is None
assert np.allclose(sm.apply_calibrator(praw, None), praw)
print(f"   a={a:.2f} b={b:.2f}; calibrat: a={a2:.2f} b={b2:.2f}")

print("6. odds_data: coloanele de statistici din fișierele football-data (HS, HST, HC, HF, HY, HR…) ajung în tabel")
csv = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR,B365H,B365D,B365A\n"
       "E0,15/08/2026,Alfa FC,Beta CF,2,1,14,9,6,3,11,13,7,2,1,3,0,1,1.9,3.4,4.2\n"
       "E0,22/08/2026,Gamma SK,Delta FC,,,,,,,,,,,,,,,2.1,3.3,3.6\n")
reg2 = ec.ClubRegistry()
for n in NAMES:
    reg2.resolve(n, "ENG")
tab, rep = od.parse_fd_csv(csv, reg2)
assert len(tab) == 2, rep
r0 = tab.iloc[0]
assert (r0.HomeShots, r0.AwayShots, r0.HomeTarget, r0.AwayTarget, r0.HomeFouls, r0.AwayFouls, r0.HomeCorners, r0.AwayCorners) == (14, 9, 6, 3, 11, 13, 7, 2)
assert (r0.HomeYellow, r0.AwayYellow, r0.HomeRed, r0.AwayRed, r0.FTHome, r0.FTAway) == (1, 3, 0, 1, 2, 1)
assert tab.iloc[1][["HomeCorners", "FTHome"]].isna().all(), "meciul viitor (fixtures) n-are statistici: NaN, nu 0"
cards = sm.add_cards(tab)
assert cards.iloc[0].HomeCards == 1 and cards.iloc[0].AwayCards == 4
print("   ok")

print("7. propuneri: o singură alegere pe meci, p ≥ prag, avans peste frecvență, piețe slabe sărite, plafon pe zi, doar înainte de meci")
NOW = pd.Timestamp("2026-10-20 08:00")


def mk(i, date="2026-10-21", t="20:00", st=None, **kw):
    return dict(id=f"{date}|LEAGUE_ENG|{IDS[i % 8]}|{IDS[(i + 1) % 8]}", date=date, t=t, comp="LEAGUE_ENG", hn=NAMES[i % 8], an=NAMES[(i + 1) % 8], st=st, **kw)


good = dict(fouls=dict(lam=[13, 13], L={"22.5": 0.90, "24.5": 0.80, "26.5": 0.60}, more=None))
ms = [mk(0, st=good),
      mk(1, st=dict(corners=dict(lam=[5, 5], L={"9.5": 0.95}, more=None))),                  # cornere totale: notă «slab» în referință -> nu se propun
      mk(2, st=dict(cards=dict(lam=[2, 2], L={"5.5": 0.30, "4.5": 0.45}, more=None))),     # sub 5.5: 0,70 < 0,72 -> nimic
      mk(3, st=dict(sot=dict(lam=[4, 4], L={"8.5": 0.5}, more=0.95))),                      # «mai multe» la gazde 0,95 (frecv 0,61)
      mk(4, st=good, date="2026-10-20", t="09:00"),                                         # meciul începe la 09:00 și rularea e la 08:00 -> înainte de meci, dar în aceeași zi cu <3 h: regula anti-scurgere îl scoate
      mk(5, st=good, res=dict(hg=1, ag=0, r="H")),                                          # jucat
      mk(6, st=None)]
picks = ss.choose_picks(ms, REF, pd.DataFrame(columns=ss.LEDGER_COLUMNS), NOW)
by = {p["mid"]: p for p in picks}
assert set(by) == {ms[0]["id"], ms[3]["id"]}, [p["text"] for p in picks]
f = by[ms[0]["id"]]
assert f["stat"] == "fouls" and f["side"] == "over" and f["line"] == 22.5 and abs(f["p"] - 0.90) < 1e-9 and f["p"] - f["freq"] >= ss.PICK_MIN_LIFT, f
m3 = by[ms[3]["id"]]
assert m3["side"] == "home" and m3["line"] is None and "mai multe" in m3["text"], m3
ss.PICK_PER_DAY = 1
assert len(ss.choose_picks(ms, REF, pd.DataFrame(columns=ss.LEDGER_COLUMNS), NOW, per_day=1)) == 1
ss.PICK_PER_DAY = 6
print("   ok:", [p["text"] for p in picks])

print("8. registru: append-only, aceeași alegere nu se scrie de două ori, rezolvare pe cele 4 feluri de piață, egalitatea la «mai multe» nu se numără")
with tempfile.TemporaryDirectory() as td:
    lp = Path(td) / "stats_ledger.csv"
    assert ss.append_ledger(lp, picks, NOW) == 2
    led = ss.load_ledger(lp)
    assert len(led) == 2
    again = ss.choose_picks(ms, REF, led, NOW)
    assert not again, "meciurile deja în registru nu primesc o a doua propunere"
    # rezultate: meciul 0 (faulturi 22.5+): 14+12=26 -> peste ieșit; meciul 3 (sot gazde mai multe): 5 vs 5 egal -> void
    res = pd.DataFrame([dict(Date=pd.Timestamp("2026-10-21"), HomeId=IDS[0], AwayId=IDS[1], HomeFouls=14.0, AwayFouls=12.0, HomeTarget=np.nan, AwayTarget=np.nan),
                        dict(Date=pd.Timestamp("2026-10-21"), HomeId=IDS[3], AwayId=IDS[4], HomeFouls=1.0, AwayFouls=1.0, HomeTarget=5.0, AwayTarget=5.0)])
    r = ss.resolve(led, res)
    assert r[r.stat == "fouls"].iloc[0].hit == True and bool(r[r.stat == "sot"].iloc[0].void) and r[r.stat == "sot"].iloc[0].hit is None
    sm_ = ss.summarize(r)
    assert sm_["n"] == 2 and sm_["n_done"] == 1 and sm_["n_void"] == 1 and sm_["hit"] == 1.0, sm_
    # Sub / Peste / gazde / oaspeți, toate direcțiile
    probe = pd.DataFrame([dict(key="k1", mid=ms[0]["id"], date="2026-10-21", t="20:00", comp="LEAGUE_ENG", home="a", away="b", made_at="x", stat="fouls", line="24.5", side=sd, p=0.8, freq=0.5, grade="bun")
                          for sd in ("over", "under")] +
                         [dict(key="k2", mid=ms[3]["id"], date="2026-10-21", t="20:00", comp="LEAGUE_ENG", home="a", away="b", made_at="x", stat="sot", line="", side=sd, p=0.8, freq=0.5, grade="bun")
                          for sd in ("home", "away")])
    res2 = pd.DataFrame([dict(Date=pd.Timestamp("2026-10-22"), HomeId=IDS[0], AwayId=IDS[1], HomeFouls=14.0, AwayFouls=12.0, HomeTarget=np.nan, AwayTarget=np.nan),     # +1 zi: în toleranță
                         dict(Date=pd.Timestamp("2026-10-21"), HomeId=IDS[3], AwayId=IDS[4], HomeFouls=1.0, AwayFouls=1.0, HomeTarget=6.0, AwayTarget=4.0)])
    rr = ss.resolve(probe, res2)
    assert list(rr["hit"]) == [True, False, True, False], list(rr["hit"])      # 26 > 24.5; gazde 6 > 4
    far = pd.DataFrame([dict(Date=pd.Timestamp("2026-10-25"), HomeId=IDS[0], AwayId=IDS[1], HomeFouls=14.0, AwayFouls=12.0)])
    assert ss.resolve(probe.iloc[:1], far).iloc[0].hit is None, "rezultat la 4 zile distanță nu se leagă"
print("   ok")

print("9. build() cap-coadă: panou doar pe campionate de jucat, deterministic, registru scris, eroare curată fără referință")
with tempfile.TemporaryDirectory() as td:
    hd = Path(td) / "h"
    cup = dict(id=f"2026-10-21|CL|{IDS[0]}|{IDS[1]}", date="2026-10-21", t="20:00", comp="CL", h=dict(name="A"), a=dict(name="B"), res=None, missing_result=False, asof=False)
    lgm = [dict(id=f"2026-10-21|LEAGUE_ENG|{IDS[i]}|{IDS[i + 1]}", date="2026-10-21", t="20:00", comp="LEAGUE_ENG", h=dict(name=NAMES[i]), a=dict(name=NAMES[i + 1]), res=None, missing_result=False, asof=False)
           for i in range(0, 6, 2)]
    played = dict(id=f"2026-10-10|LEAGUE_ENG|{IDS[0]}|{IDS[1]}", date="2026-10-10", t="20:00", comp="LEAGUE_ENG", h=dict(name="A"), a=dict(name="B"), res=dict(hg=1, ag=0, r="H"), missing_result=False, asof=True)
    matches = [cup, played] + lgm
    out = ss.build(matches, REG, None, td, hd, NOW, pd.Timestamp("2026-10-20"), ref=REF, history_df=hist)
    assert not out.get("error"), out
    assert "st" not in cup and "st" not in played, "doar campionatele de jucat primesc panou"
    assert all("st" in m for m in lgm), [m.get("st") for m in lgm]
    st0 = lgm[0]["st"]
    assert set(st0) <= {"corners", "cards", "sot", "shots", "fouls"}
    for stat, it in st0.items():
        assert all(0 < p < 1 for p in it["L"].values())
        ls = sorted(it["L"], key=float)
        assert all(it["L"][a] >= it["L"][b] for a, b in zip(ls, ls[1:])), f"{stat}: P(Peste) trebuie să scadă cu linia: {it['L']}"
    assert out["ref"]["stats"]["fouls"]["lines"]["24.5"]["grade"] == "bun" and out["ledger"]["n"] == out["report"]["new_picks"]
    json.dumps(out)                                                       # trebuie să se poată serializa
    import copy
    lg2 = copy.deepcopy(lgm)
    out2 = ss.build([copy.deepcopy(cup), copy.deepcopy(played)] + lg2, REG, None, td, hd, NOW, pd.Timestamp("2026-10-20"), ref=REF, history_df=hist)
    assert [m["st"] for m in lg2] == [m["st"] for m in lgm], "aceleași date -> aceleași cifre"
    assert out2["report"]["new_picks"] == 0, "a doua rulare nu mai scrie aceleași propuneri"
    n_led = len(ss.load_ledger(Path(hd) / ss.LEDGER_NAME))
    assert n_led == out["ledger"]["n"] == out2["ledger"]["n"]
    saved = ss.REF_NAME
    ss.REF_NAME = "nu_exista.json"
    try:
        cp = [{k: v for k, v in copy.deepcopy(m).items() if k != "st"} for m in matches]
        e = ss.build(cp, REG, None, td, None, NOW, pd.Timestamp("2026-10-20"), history_df=hist)
    finally:
        ss.REF_NAME = saved
    assert e.get("error") and "nu_exista.json" in e["error"] and not any("st" in m for m in cp), e
    thin = ss.build([copy.deepcopy(m) for m in matches], REG, None, td, None, NOW, pd.Timestamp("2026-10-20"), ref=REF, history_df=hist.iloc[:30])
    assert thin.get("error") and "niciun model" in thin["error"], thin
print("   ok")

print("10. referința din backtest: toate piețele, notele, și afirmația «nu bat casa» (stats_experiment.json)")
assert REF["meta"]["test_from"] == "2021-07-01" and REF["meta"]["select"][1] == "2019-07-01", "selecția trebuie să fie strict înaintea testului"
for stat, ev in REF["stats"].items():
    assert ev["n_test"] > 5000 and set(ev["params"]) >= {"d", "k", "r", "r_base", "r_side"}
    for L, it in ev["lines"].items():
        assert it["verdict"] in ("real", "slab", "niciunul") and 0 < it["freq"] < 1 and it["n"] == ev["n_test"]
        assert it["d_ll"]["ci"][0] <= it["d_ll"]["mean"] <= it["d_ll"]["ci"][1]
        for th, pk in it["picks"].items():
            assert abs(pk["hit"] - pk["avg_p"]) < 0.06, (stat, L, th, pk)           # calibrat: ieșit ≈ spus la încredere mare
slim = ss.slim_reference(REF)
assert slim["stats"]["fouls"]["lines"]["24.5"]["grade"] == "bun" and slim["stats"]["corners"]["lines"]["9.5"]["grade"] == "slab"
for k, v in REF["market"].items():
    assert abs(v["d_ll_vs_market_recal"]["mean"]) < 0.001, (k, v)                   # statisticile nu schimbă nimic peste cotele casei
assert REF["market"]["1x2:toate trei"]["p"] > 0.05
print("   ok: statisticile nu îmbunătățesc 1X2 / Peste-Sub peste cotele Bet365 (|Δ log-loss| < 0,001)")
print("\nTOATE TESTELE statistici AU TRECUT")
