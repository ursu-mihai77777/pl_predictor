"""
Test offline pentru cups_exotics.py (evenimente «neobișnuite»: Peste 3.5, 0-0, victorie la 2+ goluri etc.):
  * probabilitățile pe o matrice de scor făcută de mână, cu răspunsul calculat pe hârtie;
  * invarianți (perechi complementare, incluziuni, coerență cu distribuția totalului și cu event_flags) pe matrici aleatoare;
  * alegerea «celor mai ciudate» evenimente (praguri, dubluri apropiate, fără referință);
  * evaluarea (calibrare, câștig față de frecvența obișnuită, validarea selecției) pe cadre mici cu răspuns cunoscut;
  * tot lanțul pe date sintetice cu forță cunoscută (exotic_frame -> evaluate_exotics -> evaluate_notable), fără scurgeri din viitor;
  * rezumatul de backtest (cups_backtest_summary.json) nu s-a desprins de cod: praguri, număr de meciuri, fără NaN, calibrare plauzibilă.
"""
import json
import logging
import math
import os

import numpy as np
import pandas as pd

import cups_exotics as cx
import cups_inference as ci
import cups_model as cm

logging.disable(logging.CRITICAL)
N = cx.MAX_GOALS + 1


def mat(cells: dict) -> pd.DataFrame:
    m = np.zeros((N, N))
    for (h, a), p in cells.items():
        m[h, a] = p
    assert abs(m.sum() - 1.0) < 1e-12, m.sum()
    return pd.DataFrame(m)


print("=" * 70)
print("1) Matrice făcută de mână: fiecare piață calculată pe hârtie")
print("=" * 70)
HAND = mat({(0, 0): .10, (1, 0): .20, (2, 0): .15, (1, 1): .20, (2, 1): .10, (0, 1): .10, (3, 1): .05, (2, 2): .05, (0, 3): .05})
pr = cx.exotic_probs(HAND)
EXPECT = {
    "under_0.5": .10, "under_1.5": .40, "over_3.5": .10, "over_4.5": 0.0, "over_5.5": 0.0, "odd_total": .45, "even_total": .55,
    "home_2plus": .35, "home_3plus": .05, "away_2plus": .10, "away_3plus": .05, "home_cs": .45, "away_cs": .25,
    "home_wtn": .35, "away_wtn": .15, "home_by2": .20, "home_by3": 0.0, "away_by2": .05, "away_by3": .05,
    "draw_goals": .25, "home_win_btts": .15, "away_win_btts": 0.0, "draw_over25": .05, "btts_over35": .10,
    "home_win_under25": .35, "away_win_under25": .10, "home_win_over25": .15, "away_win_over25": .05,
}
assert set(EXPECT) == set(cx.MARKET_IDS) and len(cx.MARKET_IDS) == 28, "lista de piețe s-a schimbat: actualizează și testul"
for k, v in EXPECT.items():
    assert abs(pr[k] - v) < 1e-12, (k, pr[k], v)
td = cx.total_distribution(HAND)
assert len(td) == 6 and all(abs(a - b) < 1e-12 for a, b in zip(td, [.10, .30, .35, .15, .10, 0.0])) and abs(sum(td) - 1) < 1e-12
ts = cx.top_scores(HAND, 3)
assert {ts[0][:2], ts[1][:2]} == {(1, 0), (1, 1)} and abs(ts[0][2] - .20) < 1e-12 and ts[2][:2] == (2, 0) and abs(ts[2][2] - .15) < 1e-12
assert all(ts[i][2] >= ts[i + 1][2] for i in range(len(ts) - 1))
print("  28 piețe, distribuția totalului și top scoruri: corecte")
print("OK\n")

print("=" * 70)
print("2) Invarianți pe matrici aleatoare (de 9x9, normalizate)")
print("=" * 70)
rng = np.random.default_rng(7)
for _ in range(200):
    m = rng.dirichlet(np.full(N * N, 0.15)).reshape(N, N)
    df = pd.DataFrame(m)
    p = cx.exotic_probs(df)
    d = cx.total_distribution(df)
    home = np.tril(m, -1).sum()
    away = np.triu(m, 1).sum()
    draw = np.trace(m)
    assert all(0 <= v <= 1 + 1e-12 for v in p.values())
    assert abs(p["odd_total"] + p["even_total"] - 1) < 1e-12
    assert abs(sum(d) - 1) < 1e-12 and abs(p["under_0.5"] - d[0]) < 1e-12 and abs(p["under_1.5"] - d[0] - d[1]) < 1e-12 and abs(p["over_3.5"] - d[4] - d[5]) < 1e-12
    assert p["over_3.5"] >= p["over_4.5"] - 1e-12 >= p["over_5.5"] - 2e-12 and p["under_1.5"] >= p["under_0.5"]
    assert p["home_3plus"] <= p["home_2plus"] + 1e-12 and p["away_3plus"] <= p["away_2plus"] + 1e-12
    assert p["home_by3"] <= p["home_by2"] + 1e-12 <= home + 2e-12 and p["away_by3"] <= p["away_by2"] + 1e-12 <= away + 2e-12
    assert abs(p["home_wtn"] + p["home_win_btts"] - home) < 1e-12 and abs(p["away_wtn"] + p["away_win_btts"] - away) < 1e-12
    assert abs(p["home_win_under25"] + p["home_win_over25"] - home) < 1e-12 and abs(p["away_win_under25"] + p["away_win_over25"] - away) < 1e-12
    assert abs(p["draw_goals"] + m[0, 0] - draw) < 1e-12 and p["draw_over25"] <= p["draw_goals"] + 1e-12
    assert p["home_wtn"] <= p["home_cs"] + 1e-12 and p["away_wtn"] <= p["away_cs"] + 1e-12 and p["btts_over35"] <= p["over_3.5"] + 1e-12
    assert abs(home + draw + away - 1) < 1e-12
    top = cx.top_scores(df, 5)
    assert len(top) == 5 and all(top[i][2] >= top[i + 1][2] for i in range(4)) and abs(top[0][2] - m.max()) < 1e-15
batch = cx.exotic_probs_batch([HAND, pd.DataFrame(np.full((N, N), 1 / N ** 2))])
assert batch.shape == (2, 28) and abs(batch[0, cx.MARKET_IDS.index("home_cs")] - .45) < 1e-12
print("  200 matrici aleatoare: complementare, incluziuni, coerență cu distribuția totalului")
print("OK\n")

print("=" * 70)
print("3) event_flags: aceleași definiții pe scoruri reale ca pe matrice (toate cele 81 de scoruri)")
print("=" * 70)
hh, aa = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
fl = cx.event_flags(hh.ravel(), aa.ravel())
assert fl.shape == (N * N, 28) and fl.dtype == bool
assert np.array_equal(fl.astype(float), cx.MASKS), "măștile matricei și evenimentele reale trebuie să fie definite identic"
f2 = cx.event_flags([2, 0, 1], [0, 0, 1])[:, [cx.MARKET_IDS.index(k) for k in ("home_wtn", "under_0.5", "draw_goals", "odd_total", "home_by2")]]
assert f2.tolist() == [[True, False, False, False, True], [False, True, False, False, False], [False, False, True, False, False]]
print("OK\n")

print("=" * 70)
print("4) label_text: numele echipelor intră în etichetă, acordul rămâne corect")
print("=" * 70)
assert cx.label_text("home_wtn", "Arsenal", "Chelsea") == "Gazdele (Arsenal) câștigă fără gol primit"
assert cx.label_text("away_by2", "Arsenal", "Chelsea") == "Oaspeții (Chelsea) câștigă la 2+ goluri diferență"
assert cx.label_text("over_3.5", "Arsenal", "Chelsea") == cx.MARKET_LABEL["over_3.5"] == "Peste 3.5 goluri (4 sau mai multe)"
assert cx.label_text("home_cs") == "Gazdele nu primesc gol"
assert cx.label_text("home_win_btts", "A", None) == "Gazdele (A) câștigă și ambele marchează"
assert all(cx.MARKET_GROUP[k] in ("Goluri în meci", "Pe echipă", "Rezultat", "Combinate") for k in cx.MARKET_IDS)
print("OK\n")

print("=" * 70)
print("5) notable_events: praguri, dubluri apropiate, fără referință")
print("=" * 70)
base = {k: .20 for k in cx.MARKET_IDS}
probs = dict(base)
probs.update({"over_3.5": .20 * 2, "over_4.5": .16, "home_by2": .30, "home_by3": .30, "under_0.5": .04, "away_cs": .30, "draw_goals": .26})
base.update({"over_3.5": .10, "over_4.5": .08, "home_by2": .20, "home_by3": .16, "under_0.5": .01, "away_cs": .25, "draw_goals": .25})
nt = cx.notable_events(probs, base, 5)
ids = [e["id"] for e in nt]
# scor = raport·√probabilitate: over_3.5 (4.0·.63=2.53) > home_by3 (1.875·.55=1.03) > home_by2 (1.5·.55=.82, dublura lui home_by3) > over_4.5 (dublura lui over_3.5);
# under_0.5 are sub 5%; away_cs (1.2) și draw_goals (1.04) sunt sub raportul 1.25
assert ids == ["over_3.5", "home_by3"], ids
assert abs(nt[0]["prob"] - .40) < 1e-12 and abs(nt[0]["base"] - .10) < 1e-12 and abs(nt[0]["lift"] - 4.0) < 1e-12
assert cx.notable_events(probs, None) == [] and cx.notable_events(probs, {}) == [], "fără referință nu inventez «neobișnuit»"
assert len(cx.notable_events(probs, base, 1)) == 1
b2 = dict(base); p2 = dict(probs)
p2["home_2plus"], b2["home_2plus"] = .0501, .04          # exact peste ambele praguri
p2["away_3plus"], b2["away_3plus"] = .0499, .02          # sub 5%
p2["away_wtn"], b2["away_wtn"] = .2, .1601               # raport 1.249
p2["home_wtn"], b2["home_wtn"] = .2, .1599               # raport 1.2508
p2["btts_over35"], b2["btts_over35"] = .2, 0.0           # referință 0: sărit
got = [e["id"] for e in cx.notable_events(p2, b2, 28)]
assert "home_2plus" in got and "away_3plus" not in got and "away_wtn" not in got and "home_wtn" in got and "btts_over35" not in got, got
assert not any(len({a for a in got} & g) > 1 for g in cx._NEAR_DUP), "două evenimente din același grup apropiat"
print("OK\n")

print("=" * 70)
print("6) signal_tier și calibrated_actual")
print("=" * 70)
T = lambda g, lo: dict(gain=g, gain_ci95=[lo, g + .01])
assert cx.signal_tier(T(.001, -.001)) == "none" and cx.signal_tier(T(.003, .002)) == "none" and cx.signal_tier(T(.01, -.001)) == "none"
assert cx.signal_tier(T(.01, .005)) == "weak" and cx.signal_tier(T(.03, .02)) == "good"
assert cx.signal_tier(T(.019, .01)) == "weak" and cx.signal_tier(T(.02, .01)) == "good"
assert cx.signal_tier(None) == "unknown" and cx.signal_tier(dict(gain=float("nan"), gain_ci95=[0, 1])) == "unknown" and cx.signal_tier(dict(gain=.1, gain_ci95=[float("nan"), 1])) == "unknown"
bins = [dict(lo=.1, hi=.2, n=50, avg_pred=.15, actual=.14), dict(lo=.2, hi=.4, n=50, avg_pred=.3, actual=.33)]
em = dict(bins=bins)
assert cx.calibrated_actual(em, .25) is bins[1] and cx.calibrated_actual(em, .15) is bins[0]
assert cx.calibrated_actual(em, .01) is bins[0] and cx.calibrated_actual(em, .9) is bins[1], "în afara intervalelor: cel mai apropiat"
assert cx.calibrated_actual(dict(bins=[]), .2) is None and cx.calibrated_actual(None, .2) is None
print("OK\n")

print("=" * 70)
print("7) evaluate_exotics / evaluate_notable pe cadre mici cu răspuns cunoscut")
print("=" * 70)
n = 100
P = np.full((n, 28), .3); B = np.full((n, 28), .3)
Y = np.zeros((n, 28), bool); Y[:30, :] = True                          # exact 30% în toate piețele -> câștig 0
y0 = np.arange(n) % 2 == 0
j0 = cx.MARKET_IDS.index("under_0.5")
P[:, j0] = np.where(y0, .9, .1); B[:, j0] = .5; Y[:, j0] = y0          # piața 0: modelul "știe" tot -> câștig mare
top = np.tile([.1, .3, .5, 1, 1, 1], (n, 1)).astype(float); top[50:, 3] = 0
fr = dict(P=P, Y=Y, B=B, season=np.array(["s"] * n), top=top)
ev = cx.evaluate_exotics(fr, n_boot=50)
assert ev["n"] == 100 and set(ev["markets"]) == set(cx.MARKET_IDS)
m1 = ev["markets"]["over_3.5"]
assert abs(m1["base_rate"] - .3) < 1e-12 and abs(m1["actual_rate"] - .3) < 1e-12 and abs(m1["mean_pred"] - .3) < 1e-12 and abs(m1["gain"]) < 1e-12 and m1["bins"] == []
assert cx.signal_tier(m1) == "none"
m0 = ev["markets"]["under_0.5"]
assert abs(m0["gain"] - (math.log(2) + math.log(.9))) < 1e-9 and m0["gain_ci95"][0] > .5 and abs(m0["actual_rate"] - .5) < 1e-12
assert len(m0["bins"]) == 1 and m0["bins"][0]["n"] == 100 and abs(m0["bins"][0]["avg_pred"] - .5) < 1e-12 and abs(m0["bins"][0]["actual"] - .5) < 1e-12
assert cx.signal_tier(m0) == "good"
assert ev["flagged"]["n"] == 50 and abs(ev["flagged"]["mean_pred"] - .9) < 1e-12 and ev["flagged"]["actual"] == 1.0 and abs(ev["flagged"]["mean_base"] - .5) < 1e-12
es = ev["exact_score"]
assert abs(es["top1_pred"] - .1) < 1e-12 and abs(es["top1_hit"] - .5) < 1e-12 and es["top3_hit"] == 1.0 and abs(es["top5_pred"] - .5) < 1e-12
br = cx.base_rates(ev)
assert abs(br["under_0.5"] - .5) < 1e-12 and abs(br["over_3.5"] - .3) < 1e-12
en = cx.evaluate_notable(fr)
assert abs(en["share_matches_with_any"] - .5) < 1e-12 and len(en["ranks"]) == 1 and en["ranks"][0]["n"] == 50
assert abs(en["ranks"][0]["avg_prob"] - .9) < 1e-12 and en["ranks"][0]["actual"] == 1.0 and abs(en["ranks"][0]["usual"] - .5) < 1e-12 and en["top3_avg_events_hit"] is None

# trei evenimente notabile pe fiecare meci, ordine și rezultat cunoscute
P = np.full((4, 28), .3); B = np.full((4, 28), .3); Y = np.zeros((4, 28), bool)
J = [cx.MARKET_IDS.index(k) for k in ("under_0.5", "over_3.5", "home_cs")]
for j, (p_, ys) in zip(J, ((.6, [1, 1, 0, 1]), (.5, [1, 0, 0, 1]), (.45, [1, 0, 0, 0]))):
    P[:, j] = p_
    Y[:, j] = np.array(ys, bool)
en = cx.evaluate_notable(dict(P=P, Y=Y, B=B, season=np.array(["s"] * 4), top=np.zeros((4, 6))))
assert [r["rank"] for r in en["ranks"]] == [1, 2, 3] and all(r["n"] == 4 for r in en["ranks"])
assert [r["actual"] for r in en["ranks"]] == [.75, .5, .25] and en["share_matches_with_any"] == 1.0
assert abs(en["top3_avg_events_hit"] - 1.5) < 1e-12 and abs(en["overall"]["actual"] - .5) < 1e-12 and en["overall"]["n"] == 12
print("OK\n")

print("=" * 70)
print("8) Date sintetice: exotic_frame fără scurgeri din viitor, calibrare și evenimente notabile care chiar ies mai des")
print("=" * 70)


def synthetic(seed=0, n_clubs=14, seasons=8):
    rng = np.random.default_rng(seed)
    strength = rng.normal(0, 0.6, n_clubs)
    ids = [f"ENG:club{i:02d}" for i in range(n_clubs)]
    recs = []
    d0 = pd.Timestamp("2018-08-10")
    for s in range(seasons):
        day = d0 + pd.Timedelta(days=365 * s)
        for rnd in range(2 * (n_clubs - 1)):
            perm = rng.permutation(n_clubs)
            for k in range(0, n_clubs, 2):
                h, a = perm[k], perm[k + 1]
                lam_h = np.exp(0.30 + 0.6 * (strength[h] - strength[a]) + 0.1)
                lam_a = np.exp(0.30 - 0.6 * (strength[h] - strength[a]))
                recs.append(dict(Date=day + pd.Timedelta(days=7 * rnd), Competition="LEAGUE_ENG", Home=ids[h], Away=ids[a],
                                 HomeId=ids[h], AwayId=ids[a], FTHG=int(rng.poisson(lam_h)), FTAG=int(rng.poisson(lam_a)), Stage="", StageType="league"))
    return ci.make_match_rows(recs)


m = synthetic()
feat, _ = cm.build_feature_table(m)
seasons = sorted(feat["Season"].unique())
test_seasons = seasons[4:]
fr = cx.exotic_frame(feat, test_seasons, ("LEAGUE_ENG",))
n_test = int(feat[feat["Season"].isin(test_seasons)].shape[0])
assert fr["P"].shape == (n_test, 28) and fr["Y"].shape == fr["P"].shape and fr["B"].shape == fr["P"].shape and len(fr["season"]) == n_test and fr["top"].shape == (n_test, 6)
assert np.isfinite(fr["P"]).all() and np.isfinite(fr["B"]).all() and (fr["P"] >= 0).all() and (fr["P"] <= 1 + 1e-9).all()
assert (fr["top"][:, 0] <= fr["top"][:, 1]).all() and (fr["top"][:, 1] <= fr["top"][:, 2]).all() and (fr["top"][:, 3] <= fr["top"][:, 4]).all() and (fr["top"][:, 4] <= fr["top"][:, 5]).all()

# fără scurgeri: dacă schimb TOATE scorurile sezonului de test, probabilitățile prezise pentru acel sezon rămân identice (modelul vede doar trecutul)
last = test_seasons[0]
feat_mod = feat.copy()
msk = feat_mod["Season"] == last
feat_mod.loc[msk, "FTHG"] = (feat_mod.loc[msk, "FTHG"] + 3).astype(int)
fr_mod = cx.exotic_frame(feat_mod, [last], ("LEAGUE_ENG",))
fr_one = cx.exotic_frame(feat, [last], ("LEAGUE_ENG",))
assert np.allclose(fr_mod["P"], fr_one["P"], atol=1e-12), "probabilitățile sezonului de test depind de scorurile lui: scurgere din viitor"
assert not np.array_equal(fr_mod["Y"], fr_one["Y"]), "controlul negativ: evenimentele reale trebuie să se schimbe"
# referința «de obicei» vine doar din trecut
tr = feat[feat["Date"] < feat[feat["Season"] == last]["Date"].min()]
exp_base = cx.event_flags(tr["FTHG"].to_numpy(), tr["FTAG"].to_numpy()).mean(axis=0)
assert np.allclose(fr_one["B"][0], exp_base), "referința nu e frecvența din antrenare"

ev = cx.evaluate_exotics(fr, n_boot=100)
# Doar 14 cluburi și ~700 de meciuri: diferențele dintre predicție și realitate sunt zgomot de eșantionare (±4 puncte, cu semn care se schimbă de la un seed la altul),
# deci aici prind doar erori GROSOLANE (matrice greșită, evenimente încurcate). Calibrarea fină se verifică pe datele reale, în secțiunea 9 (JSON).
cal_errs = []
for k, mk in ev["markets"].items():
    assert mk["bins"], k
    assert all(0 <= b["actual"] <= 1 and 0 <= b["avg_pred"] <= 1 and b["n"] >= 20 for b in mk["bins"])
    cal_errs += [abs(b["avg_pred"] - b["actual"]) for b in mk["bins"] if b["n"] >= 100]
    assert abs(mk["mean_pred"] - mk["actual_rate"]) < 0.07, (k, mk["mean_pred"], mk["actual_rate"])
assert cal_errs and np.mean(cal_errs) < 0.05, np.mean(cal_errs)
# modelul știe ceva: pe piețele legate de forța echipelor are câștig pozitiv, iar IC nu include 0
for k in ("home_by2", "home_cs", "away_win_under25"):
    assert ev["markets"][k]["gain"] > 0, k
tiers = {k: cx.signal_tier(v) for k, v in ev["markets"].items()}
assert any(t in ("weak", "good") for t in tiers.values()), tiers
en = cx.evaluate_notable(fr)
ov = en["overall"]
assert ov["n"] > 0 and ov["actual"] > ov["usual"] * 1.1, f"evenimentele notabile ar trebui să iasă mai des decât de obicei ({ov['actual']:.3f} vs {ov['usual']:.3f})"
assert abs(ov["actual"] - ov["avg_prob"]) < 0.08
print(f"  notabile: model {ov['avg_prob']:.1%} | ieșit {ov['actual']:.1%} | de obicei {ov['usual']:.1%}  (n={ov['n']})")
print("OK\n")

print("=" * 70)
print("9) cups_backtest_summary.json: secțiunea `exotics` e prezentă și la zi cu codul")
print("=" * 70)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cups_backtest_summary.json")
S = json.load(open(p, encoding="utf-8"))
assert "exotics" in S, "rulează _check_real_cups_data.py (secțiunea 4e) ca să scrii `exotics` în rezumat"
E = S["exotics"]
assert E["thresholds"] == dict(notable_min_p=cx.NOTABLE_MIN_P, notable_min_lift=cx.NOTABLE_MIN_LIFT), "pragurile din cod nu mai corespund cu cele măsurate"
assert E["cup"]["n"] == S["n"] and E["league"]["n"] == S["leagues"]["n"] and E["euro2"]["n"] == S["extra_cups"]["EL"]["n"] + S["extra_cups"]["ECL"]["n"]


def finite(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            finite(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            finite(v, f"{path}[{i}]")
    elif isinstance(o, float):
        assert math.isfinite(o), f"NaN/inf în rezumat la {path}"


finite(E)
for kind in ("cup", "league", "euro2"):
    d = E[kind]
    assert set(d["markets"]) == set(cx.MARKET_IDS), f"{kind}: piețele din rezumat nu corespund cu cele din cod"
    for k, mk in d["markets"].items():
        assert 0 < mk["base_rate"] < 1 or k in ("over_5.5", "away_by3", "home_by3"), (kind, k)
        assert 0 <= mk["actual_rate"] <= 1 and 0 <= mk["mean_pred"] <= 1
        assert mk["gain_ci95"][0] <= mk["gain"] <= mk["gain_ci95"][1] + 1e-9, (kind, k)
        assert abs(mk["mean_pred"] - mk["actual_rate"]) < 0.06, (kind, k, mk["mean_pred"], mk["actual_rate"])
        for b in mk["bins"]:
            assert b["n"] >= 20 and b["lo"] <= b["avg_pred"] <= b["hi"] + 1e-9
    nb = d["notable"]
    assert 0 < nb["share_matches_with_any"] <= 1 and nb["overall"]["n"] > 0
    assert nb["overall"]["actual"] > nb["overall"]["usual"], (kind, "evenimentele alese ar trebui să iasă mai des decât de obicei")
    assert [r["rank"] for r in nb["ranks"]] == list(range(1, len(nb["ranks"]) + 1))
    es = d["exact_score"]
    assert 0.05 < es["top1_hit"] < 0.25 and es["top1_hit"] <= es["top3_hit"] <= es["top5_hit"] <= 1, (kind, es)
    assert abs(es["top1_hit"] - es["top1_pred"]) < 0.04, (kind, es)
print("  cup:", f"{E['cup']['notable']['overall']['actual']:.1%}", "| campionate:", f"{E['league']['notable']['overall']['actual']:.1%}",
      "| EL+ECL:", f"{E['euro2']['notable']['overall']['actual']:.1%}", "(evenimente notabile ieșite)")
print("OK\n")

print("TOATE TESTELE cups_exotics AU TRECUT.")
