"""
Test offline pentru cups_picks.py: regulile pronosticului (praguri exacte, invarianți pe o grilă mare de probabilități),
potrivirea cu rezultatul (pick_hit), valoarea față de cote, rezumatul unui meci și evaluarea pe un istoric mic cu răspuns calculat de mână.
Verifică și că rezumatul de backtest (cups_backtest_summary.json) nu s-a desprins de praguri / de număr de meciuri.
"""
import json
import os

import numpy as np
import pandas as pd

import cups_picks as cpk

print("=" * 70)
print("1) pick_markets: praguri exacte")
print("=" * 70)
pm = cpk.pick_markets
r = pm(0.60, 0.22, 0.18, 0.85, 0.50)
assert r["main"]["code"] == "1" and abs(r["main"]["prob"] - 0.60) < 1e-12 and r["safer"]["code"] == "1X" and abs(r["safer"]["prob"] - 0.82) < 1e-12
assert r["goals"]["code"] == "Peste 1.5" and r["top_outcome"] == "1"
r = pm(0.55, 0.25, 0.20, 0.5, 0.5)
assert r["main"]["code"] == "1", "exact la prag (>= 55%) trebuie să fie pronostic"
r = pm(0.549, 0.25, 0.201, 0.5, 0.5)
assert r["main"]["code"] == "1X" and r["safer"] is None, "sub 55% dar dubla șansă 79.9% >= 70%: pronostic = 1X, fără «variantă mai sigură»"
r = pm(0.20, 0.25, 0.55, 0.5, 0.5)
assert r["main"]["code"] == "2" and r["safer"]["code"] == "X2" and abs(r["safer"]["prob"] - 0.80) < 1e-12
r = pm(0.38, 0.30, 0.32, 0.5, 0.5)
assert r["main"] is None and r["safer"] is None and r["top_outcome"] == "1", "meci echilibrat: 38% și dublă șansă 68% < 70% => fără pronostic"
r = pm(0.30, 0.40, 0.30, 0.5, 0.5)
assert r["main"] is None and r["top_outcome"] is None, "dacă egalul e favoritul, nu forțez un 1/2"
# goluri
assert pm(0.4, 0.3, 0.3, 0.9, 0.62)["goals"] == dict(code="Peste 2.5", prob=0.62)
g = pm(0.4, 0.3, 0.3, 0.9, 0.35)["goals"]
assert g["code"] == "Sub 2.5" and abs(g["prob"] - 0.65) < 1e-12
assert pm(0.4, 0.3, 0.3, 0.82, 0.5)["goals"]["code"] == "Peste 1.5" and pm(0.4, 0.3, 0.3, 0.79, 0.5)["goals"] is None
assert pm(0.4, 0.3, 0.3, 0.95, 0.60)["goals"]["code"] == "Peste 2.5", "dacă ambele trec, Peste/Sub 2.5 (piața mai informativă) are prioritate"
print("OK\n")

print("=" * 70)
print("2) Invarianți pe 20.000 de triplete de probabilități aleatoare")
print("=" * 70)
rng = np.random.default_rng(0)
n_main = 0
for _ in range(20000):
    ph, pd_, pa = rng.dirichlet([2.0, 1.2, 1.6])
    o25 = rng.uniform(0.2, 0.8)
    o15 = min(0.99, o25 + rng.uniform(0.05, 0.4))
    out = pm(ph, pd_, pa, o15, o25)
    m, sf, gl = out["main"], out["safer"], out["goals"]
    if m:
        n_main += 1
        assert m["code"] in ("1", "2", "1X", "X2")
        if m["code"] in ("1", "2"):
            assert m["prob"] == max(ph, pa) >= cpk.MAIN_MIN_P and sf is not None and sf["prob"] >= m["prob"]
            assert sf["code"] == ("1X" if m["code"] == "1" else "X2")
            assert abs(sf["prob"] - ((ph + pd_) if m["code"] == "1" else (pa + pd_))) < 1e-9
        else:
            assert sf is None and m["prob"] >= cpk.DOUBLE_MIN_P and max(ph, pa) < cpk.MAIN_MIN_P
            assert m["code"] == ("1X" if ph >= pa else "X2"), "dubla șansă conține favoritul"
    else:
        assert sf is None
    if gl:
        assert gl["prob"] >= min(cpk.OU25_MIN_P, cpk.O15_MIN_P)
        assert gl["code"] in ("Peste 2.5", "Sub 2.5", "Peste 1.5")
        if gl["code"] == "Peste 2.5":
            assert abs(gl["prob"] - o25) < 1e-12 and o25 >= cpk.OU25_MIN_P
        elif gl["code"] == "Sub 2.5":
            assert abs(gl["prob"] - (1 - o25)) < 1e-12 and 1 - o25 >= cpk.OU25_MIN_P
        else:
            assert o15 >= cpk.O15_MIN_P and max(o25, 1 - o25) < cpk.OU25_MIN_P
assert 0.3 < n_main / 20000 < 0.95
print(f"OK — {n_main} din 20000 de triplete au pronostic principal (restul: «meci echilibrat»).\n")

print("=" * 70)
print("3) pick_hit")
print("=" * 70)
cases = {"1": [((2, 1), True), ((1, 1), False), ((0, 3), False)], "2": [((0, 3), True), ((1, 1), False)],
         "1X": [((1, 1), True), ((2, 1), True), ((0, 1), False)], "X2": [((1, 1), True), ((0, 2), True), ((2, 1), False)],
         "Peste 2.5": [((2, 1), True), ((1, 1), False), ((0, 3), True), ((1, 2), True)],
         "Sub 2.5": [((1, 1), True), ((0, 0), True), ((2, 1), False)],
         "Peste 1.5": [((1, 1), True), ((1, 0), False), ((0, 0), False), ((2, 0), True)]}
for code, lst in cases.items():
    for (hg, ag), want in lst:
        assert cpk.pick_hit(code, hg, ag) == want, (code, hg, ag)
for hg in range(7):                                   # Peste 2.5 și Sub 2.5 sunt exact complementare
    for ag in range(7):
        assert cpk.pick_hit("Peste 2.5", hg, ag) != cpk.pick_hit("Sub 2.5", hg, ag)
print("OK\n")

print("=" * 70)
print("4) value_picks: EV, pragurile de valoare")
print("=" * 70)
v = cpk.value_picks((0.5, 0.25, 0.25), (2.4, 3.5, 4.0))
assert [round(x["ev"], 4) for x in v["rows"]] == [0.2, -0.125, 0.0] and v["best"]["code"] == "1"
assert cpk.value_picks((0.5, 0.25, 0.25), (2.08, 3.5, 4.0))["best"] is None, "EV +4% < prag"
v2 = cpk.value_picks((0.5, 0.25, 0.25), (2.0, 3.0, 4.4))
assert v2["rows"][2]["ev"] > 0.05 and v2["best"] is None, "EV mare dar probabilitate 25% < 35%: nu e «valoare» (ghinioanele sunt prost calibrate)"
assert cpk.value_picks((0.30, 0.30, 0.40), (3.8, 3.6, 2.9))["best"]["code"] == "2"
print("OK\n")

print("=" * 70)
print("5) recommend / pick_text / pick_summary")
print("=" * 70)
row = pd.Series(dict(Home="Arsenal", Away="Chelsea", PredictedResult="H", ProbHome=0.60, ProbDraw=0.22, ProbAway=0.18, PredictedScore="2-0", ScoreProb=0.13,
                     Confidence=0.60, ConfidenceLabel="bun (~68%)", **{"ProbOver1.5": 0.85, "ProbOver2.5": 0.64}, ProbBTTS=0.5))
tab = pd.DataFrame([dict(Player="B. Saka", P_score=0.34, Pen_taker=True), dict(Player="X", P_score=0.2, Pen_taker=False)])
rec = cpk.recommend(row, tab, pd.DataFrame(), odds=(1.8, 3.8, 5.0))
assert rec["winner"]["team"] == "Arsenal" and rec["winner"]["code"] == "H" and abs(rec["winner"]["prob"] - 0.6) < 1e-12
assert rec["score"] == "2-0" and rec["score_prob"] == 0.13
assert rec["scorer_home"] == dict(player="B. Saka", prob=0.34, pen=True) and rec["scorer_away"] is None, "tabel gol => None, nu inventez un marcator"
assert rec["main"]["code"] == "1" and rec["safer"]["code"] == "1X" and rec["goals"]["code"] == "Peste 2.5"
assert abs(rec["value"]["rows"][0]["ev"] - 0.08) < 1e-9 and rec["value"]["best"]["code"] == "1", "p=60%, cotă 1.8 => EV +8% >= +5% și p >= 35%: valoare pe «1»"
assert cpk.pick_summary(rec, "Arsenal", "Chelsea") == "1 (victorie Arsenal) + Peste 2.5"
assert cpk.pick_text("X2", "A", "B") == "X2 (B nu pierde)" and cpk.pick_text("Peste 2.5", "A", "B") == "Peste 2.5" and cpk.pick_text(None, "A", "B") == ""
# cote invalide -> fără secțiune de valoare
for bad in (None, (0.0, 3.0, 2.0), (1.8, 3.4), (1.0, 3.0, 2.0)):
    assert cpk.recommend(row, tab, tab, odds=bad)["value"] is None, bad
bal = row.copy()
bal["ProbHome"], bal["ProbDraw"], bal["ProbAway"], bal["ProbOver2.5"], bal["ProbOver1.5"] = 0.38, 0.30, 0.32, 0.50, 0.70
rb = cpk.recommend(bal, None, None)
assert rb["main"] is None and rb["goals"] is None and cpk.pick_summary(rb, "A", "B") == "fără pronostic clar" and rb["scorer_home"] is None
away = row.copy()
away["PredictedResult"], away["ProbHome"], away["ProbDraw"], away["ProbAway"] = "A", 0.18, 0.22, 0.60
ra = cpk.recommend(away, tab, tab)
assert ra["winner"]["team"] == "Chelsea" and ra["main"]["code"] == "2" and "victorie Chelsea" in cpk.pick_summary(ra, "Arsenal", "Chelsea")
nosp = row.drop("ScoreProb")
assert cpk.recommend(nosp, tab, tab)["score_prob"] is None, "date vechi fără ScoreProb nu strică rezumatul"
print("OK\n")

print("=" * 70)
print("6) evaluate_picks pe un istoric mic, cu răspuns calculat de mână")
print("=" * 70)
fr = pd.DataFrame([
    dict(pH=.60, pD=.22, pA=.18, pO15=.85, pO25=.50, FTHG=2, FTAG=0),    # 1 (ieșit), 1X (ieșit), Peste 1.5 (ieșit: 2 goluri)
    dict(pH=.60, pD=.22, pA=.18, pO15=.85, pO25=.50, FTHG=0, FTAG=1),    # 1 (ratat), 1X (ratat), Peste 1.5 (ratat: 1 gol)
    dict(pH=.45, pD=.30, pA=.25, pO15=.90, pO25=.70, FTHG=1, FTAG=1),    # 1X (ieșit), Peste 2.5 (ratat: 2 goluri)
    dict(pH=.30, pD=.40, pA=.30, pO15=.60, pO25=.20, FTHG=0, FTAG=0),    # fără principal; Sub 2.5 (ieșit)
])
ev = cpk.evaluate_picks(fr)
assert ev["n"] == 4 and ev["share_with_any_pick"] == 1.0 and ev["share_main"] == 0.75
assert ev["main_1_2"]["n"] == 2 and ev["main_1_2"]["hit"] == 0.5 and abs(ev["main_1_2"]["avg_prob"] - 0.6) < 1e-12
assert ev["main_double"]["n"] == 1 and ev["main_double"]["hit"] == 1.0
assert ev["safer_double"]["n"] == 2 and ev["safer_double"]["hit"] == 0.5
assert ev["Peste 1.5"]["n"] == 2 and ev["Peste 1.5"]["hit"] == 0.5
assert ev["Peste 2.5"]["n"] == 1 and ev["Peste 2.5"]["hit"] == 0.0 and ev["Sub 2.5"]["n"] == 1 and ev["Sub 2.5"]["hit"] == 1.0
assert cpk.evaluate_picks(fr.iloc[0:0])["n"] == 0
print("OK\n")

print("=" * 70)
print("7) cups_backtest_summary.json: secțiunea `picks` e prezentă, la zi cu pragurile și cu restul rezumatului")
print("=" * 70)
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cups_backtest_summary.json")
S = json.load(open(p, encoding="utf-8"))
assert "picks" in S, "rulează _check_real_cups_data.py (secțiunea 4d) ca să scrii `picks` în rezumat"
pk = S["picks"]
th = pk["thresholds"]
assert (th["main_min_p"], th["double_min_p"], th["ou25_min_p"], th["o15_min_p"], th["value_min_ev"], th["value_min_p"]) == \
    (cpk.MAIN_MIN_P, cpk.DOUBLE_MIN_P, cpk.OU25_MIN_P, cpk.O15_MIN_P, cpk.VALUE_MIN_EV, cpk.VALUE_MIN_P), "pragurile din cod nu mai corespund cu cele măsurate"
assert pk["cup"]["n"] == S["n"] and pk["league"]["n"] == S["leagues"]["n"] and pk["euro2"]["n"] == S["extra_cups"]["EL"]["n"] + S["extra_cups"]["ECL"]["n"]
for kind in ("cup", "league", "euro2"):
    d = pk[kind]
    assert 0.5 < d["share_with_any_pick"] < 1.0 and 0.4 < d["share_main"] < 0.95, (kind, d["share_with_any_pick"], d["share_main"])
    for key, b in d.items():
        if not isinstance(b, dict):
            continue
        assert 0 < b["n"] <= d["n"] and 0 <= b["hit"] <= 1 and 0.5 <= b["avg_prob"] <= 1.0, (kind, key, b)
        if b["n"] >= 300:     # cu destule exemple, ce zicea modelul și ce s-a întâmplat trebuie să fie apropiate (altfel «modelul le dădea în medie…» ar induce în eroare)
            assert abs(b["hit"] - b["avg_prob"]) < 0.06, (kind, key, b)
    assert d["main_1_2"]["hit"] > 0.6, "un pronostic «1/2» cu >= 55% ar trebui să iasă mai des de 6 din 10 (altfel pragurile sunt greșite)"
    assert d["main_double"]["hit"] > d["main_1_2"]["hit"] - 0.1
print("  cup:   1/2 ieșit", f"{pk['cup']['main_1_2']['hit']:.1%} din {pk['cup']['main_1_2']['n']}",
      "| campionate:", f"{pk['league']['main_1_2']['hit']:.1%} din {pk['league']['main_1_2']['n']}",
      "| EL+ECL:", f"{pk['euro2']['main_1_2']['hit']:.1%} din {pk['euro2']['main_1_2']['n']}")
print("OK\n")

print("TOATE TESTELE cups_picks AU TRECUT.")
