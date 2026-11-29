"""Teste pentru cups_history.py: regula anti-scurgere, registru (forward/retro), legarea de rezultate, rezumate, învățarea cu poartă, IPF."""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_history as ch

rng = np.random.default_rng(7)


def mk_match(day, t, hid, aid, p=(0.5, 0.25, 0.25), res=None, comp="LEAGUE_ENG", asof=False, main=("1", 0.5), o25=0.55, btts=0.5):
    return dict(id=f"{day}|{comp}|{hid}|{aid}", date=day, t=t, h=dict(name=hid.upper()), a=dict(name=aid.upper()), p=list(p), pred="H",
                ov=dict(o15=0.8, o25=o25, o35=0.3, btts=btts), score="1-0", pick=dict(main=dict(code=main[0], p=main[1]) if main else None, goals=None),
                res=res, asof=asof, missing_result=False)


print("=" * 70)
print("1) Regula anti-scurgere: o predicție «forward» e scrisă doar înainte de meci")
print("=" * 70)
assert ch.is_prematch("2026-11-01 10:00", "2026-11-02", None)                       # ziua dinainte, fără oră: ok
assert not ch.is_prematch("2026-11-02 08:00", "2026-11-02", None)                   # aceeași zi, fără oră: NU
assert ch.is_prematch("2026-11-02 08:00", "2026-11-02", "20:45")                    # aceeași zi, 12h înainte: ok
assert ch.is_prematch("2026-11-02 17:45", "2026-11-02", "20:45")                    # exact marja de 3h: ok
assert not ch.is_prematch("2026-11-02 17:46", "2026-11-02", "20:45")                # sub marjă: NU
assert not ch.is_prematch("2026-11-03 00:10", "2026-11-02", "20:45")                # după meci: NU
assert not ch.is_prematch("2026-11-02 08:00", "2026-11-02", "xx")                   # oră ilizibilă: NU
print("OK\n")

print("=" * 70)
print("2) Registru: forward adăugat o dată, nemodificat; retro o singură dată; meciurile începute nu devin forward")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "ledger.csv"
    now = pd.Timestamp("2026-11-01 09:00")
    ms = [mk_match("2026-11-02", "20:45", "a", "b"), mk_match("2026-11-01", "11:00", "c", "d"),    # a doua începe peste 2h: sub marjă
          mk_match("2026-11-01", "19:00", "e", "f"),
          mk_match("2026-10-30", "18:00", "g", "h", res=dict(hg=2, ag=1, r="H"), asof=True)]
    rep = ch.update_ledger(path, ms, now)
    assert rep == dict(forward_new=2, forward_unchanged=0, forward_too_late=1, retro_new=1), rep
    led = ch.load_ledger(path)
    assert sorted(led["kind"]) == ["forward", "forward", "retro"] and set(led["mid"]) == {ms[0]["id"], ms[2]["id"], ms[3]["id"]}
    raw_before = path.read_text(encoding="utf-8")
    rep2 = ch.update_ledger(path, ms, now + pd.Timedelta(minutes=5))                  # aceeași predicție: nu se dublează
    assert rep2["forward_new"] == 0 and rep2["forward_unchanged"] == 2 and rep2["retro_new"] == 0, rep2
    assert path.read_text(encoding="utf-8") == raw_before
    ms[0]["p"] = [0.55, 0.22, 0.23]                                                   # predicție schimbată: rând nou, vechiul rămâne
    rep3 = ch.update_ledger(path, ms, now + pd.Timedelta(hours=1))
    assert rep3["forward_new"] == 1, rep3
    led = ch.load_ledger(path)
    assert path.read_text(encoding="utf-8").startswith(raw_before)                   # doar adăugat la coadă, nimic rescris
    assert (led["mid"] == ms[0]["id"]).sum() == 2
print("OK\n")

print("=" * 70)
print("3) Legarea de rezultate + rezumate (ultimul rând forward per meci, ±3 zile, fără rezultat = în așteptare)")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "ledger.csv"
    ms = [mk_match("2026-11-02", "20:45", "a", "b", p=(0.6, 0.2, 0.2), main=("1", 0.6)), mk_match("2026-11-02", "21:00", "c", "d", p=(0.2, 0.2, 0.6), main=("2", 0.6)),
          mk_match("2026-11-03", "21:00", "e", "f", p=(0.5, 0.3, 0.2), main=("1", 0.5))]
    ch.update_ledger(path, ms, pd.Timestamp("2026-11-01 09:00"))
    results = pd.DataFrame([dict(Date="2026-11-02", HomeId="a", AwayId="b", FTHG=2, FTAG=0), dict(Date="2026-11-03", HomeId="c", AwayId="d", FTHG=1, FTAG=2)])
    ev = ch.resolve(ch.load_ledger(path), results)
    assert ev["done"].sum() == 2 and not ev.loc[ev["mid"] == ms[2]["id"], "done"].item()
    d = ch.with_outcomes(ev)
    s = ch.summarize(d)
    assert s["n"] == 2 and s["x12"]["hit"] == 1.0 and s["main"]["n"] == 2 and s["main"]["hit"] == 1.0, s       # 2-0 (pred 1) și 1-2 (pred 2, p_a mare): ambele corecte
    hist = ch.build_history(ch.load_ledger(path), results, None)
    assert hist["ledger"]["forward_resolved"] == 2 and hist["ledger"]["forward_pending"] == 1 and hist["forward"]["n"] == 2 and hist["retro"]["n"] == 0
    assert hist["daily_forward"][0]["d"] == "2026-11-02" and hist["daily_forward"][0]["n"] == 2        # ziua = data din registru (meciul c-d a avut rezultat a doua zi)
    assert ch.build_history(ch.load_ledger(Path(td) / "nu_exista.csv"), results, None)["forward"]["n"] == 0     # registru gol: fără erori
print("OK\n")

print("=" * 70)
print("4) IPF: marginalele ajung exact la țintă; ținte = valorile curente => matricea nu se schimbă")
print("=" * 70)
from scipy.stats import poisson
g = np.arange(9)
M = np.outer(poisson.pmf(g, 1.6), poisson.pmf(g, 1.1)); M /= M.sum()
i, j = np.indices(M.shape)
cur = np.array([M[i > j].sum(), M[i == j].sum(), M[i < j].sum()])
o_cur, b_cur = M[(i + j) >= 3].sum(), M[(i > 0) & (j > 0)].sum()
assert np.allclose(ch.ipf(M, cur, o_cur, b_cur), M, atol=1e-6)
tgt = np.array([0.40, 0.30, 0.30])
M2 = ch.ipf(M, tgt, 0.45, 0.52)
got = [M2[i > j].sum(), M2[i == j].sum(), M2[i < j].sum(), M2[(i + j) >= 3].sum(), M2[(i > 0) & (j > 0)].sum()]
assert np.allclose(got, [0.40, 0.30, 0.30, 0.45, 0.52], atol=1e-5) and abs(M2.sum() - 1) < 1e-9, got
print("OK\n")

print("=" * 70)
print("5) Învățare: model supra-încrezător -> poarta trece și recalibrarea ajută pe date noi; model calibrat -> poarta NU trece (fals pozitive rare)")
print("=" * 70)


def world(n, sharp, seed):
    """Probabilități adevărate p; modelul raportează softmax(sharp * log p). sharp=1: model calibrat; >1: supra-încrezător."""
    r = np.random.default_rng(seed)
    z = r.normal(0, 0.8, size=(n, 3)) + np.array([0.3, -0.3, 0.0])
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    y = np.array([r.choice(3, p=row) for row in p])
    q = np.exp(sharp * np.log(p)); q /= q.sum(axis=1, keepdims=True)
    return q, y


def frame(q, y):
    n = len(y)
    d = pd.DataFrame(dict(date=pd.date_range("2026-01-01", periods=n, freq="h").strftime("%Y-%m-%d %H"), comp="LEAGUE_ENG", kindc="league"))
    d["r_h"], d["r_d"], d["r_a"] = q.T
    d["res"] = np.array(["H", "D", "A"])[y]
    gh = np.where(y == 0, 2, np.where(y == 1, 1, 0)); ga = np.where(y == 0, 0, np.where(y == 1, 1, 2))
    d["hg"], d["ag"] = gh, ga
    d["r_o25"], d["r_btts"] = 0.5, 0.5
    return d


q, y = world(1500, 1.5, 1)
cal = ch.learn(frame(q, y))["league"]
g = cal.gates["x12"]
assert g["passed"] and g["delta"] > 0 and g["ci"][0] > 0 and "x12" in cal.theta, g
assert cal.theta["x12"][0] < 0.85, cal.theta["x12"]                                  # a < 1: micșorează încrederea, cum trebuie
q2, y2 = world(4000, 1.5, 2)                                                           # date NOI: recalibrarea învățată bate modelul brut
q2c = ch._apply3(cal.theta["x12"], q2)
assert ch._ll3(q2c, y2).mean() < ch._ll3(q2, y2).mean() - 0.003
fp = 0
for sd in range(20):                                                                   # model calibrat: poarta nu are voie să treacă des
    qq, yy = world(1200, 1.0, 100 + sd)
    fp += ch.learn(frame(qq, yy))["league"].gates["x12"]["passed"]
assert fp <= 3, f"prea multe fals pozitive: {fp}/20"
small = ch.learn(frame(*world(150, 1.5, 3)))["league"].gates["x12"]
assert not small["passed"] and "prea puține" in small["reason"], small
print(f"OK — supra-încrezător: trece (Δ log-loss {g['delta']:.4f}, IC95% {g['ci']}), calibrat: {fp}/20 fals pozitive, 150 meciuri: refuzat\n")

print("=" * 70)
print("6) Aplicarea: 1X2 afișat = ținta învățată; scorul prezis rămâne coerent cu rezultatul prezis; fără calibrare nu se schimbă nimic")
print("=" * 70)
mat = pd.DataFrame(M)
row = pd.Series({"ProbHome": 0.55, "ProbDraw": 0.25, "ProbAway": 0.20, "ProbOver2.5": 0.5, "ProbBTTS": 0.5, "Competition": "LEAGUE_ENG", "PredictedResult": "H",
                 "Confidence": 0.55, "ConfidenceLabel": "x", "P_1X": 0.8, "P_X2": 0.45, "P_12": 0.75, "PredictedScore": "1-0", "ScoreProb": 0.1,
                 "ProbOver1.5": 0.7, "ProbOver3.5": 0.3, "FairOddsHome": 1.8, "FairOddsDraw": 4.0, "FairOddsAway": 5.0})
assert ch.apply_calibration(row, mat, None)[2] is None and ch.apply_calibration(row, mat, ch.Calibration("league"))[2] is None
cal.theta = {"x12": np.array([0.7, 0.05, 0.0])}
r2, m2, raw = ch.apply_calibration(row, mat, cal)
q_exp = ch._apply3(cal.theta["x12"], np.array([[0.55, 0.25, 0.20]]))[0]
assert np.allclose([r2["ProbHome"], r2["ProbDraw"], r2["ProbAway"]], q_exp) and raw["p"] == [0.55, 0.25, 0.20]
assert abs(m2.to_numpy()[i > j].sum() - q_exp[0]) < 1e-5 and abs(r2["ProbHome"] + r2["ProbDraw"] + r2["ProbAway"] - 1) < 1e-9
hh, aa = (int(x) for x in r2["PredictedScore"].split("-"))
assert (hh > aa) == (r2["PredictedResult"] == "H") and (hh == aa) == (r2["PredictedResult"] == "D"), r2["PredictedScore"]
assert abs(r2["P_1X"] - (q_exp[0] + q_exp[1])) < 1e-9 and r2["FairOddsHome"] == round(1 / q_exp[0], 2)
print("OK\n")

print("=" * 70)
print("7) Acuratețe pe ligă și pe săptămână (luni–duminică): numărătoare exactă pe date construite de mână; forward și retro separate; tendința modelului pe ligă")
print("=" * 70)
assert ch.week_start("2026-11-02") == "2026-11-02" and ch.week_start("2026-11-08") == "2026-11-02" and ch.week_start("2026-11-09") == "2026-11-09"   # luni..duminică
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "ledger.csv"
    # săptămâna 2-8 nov.: ENG 2 meciuri (1 corect din 2), ESP 1 (corect); săptămâna 9-15 nov.: ENG 1 (greșit); CL 1 (corect)
    spec = [("2026-11-02", "a", "b", "LEAGUE_ENG", (0.6, 0.2, 0.2), (2, 0)), ("2026-11-04", "c", "d", "LEAGUE_ENG", (0.6, 0.2, 0.2), (0, 1)),
            ("2026-11-08", "e", "f", "LEAGUE_ESP", (0.2, 0.2, 0.6), (0, 3)), ("2026-11-09", "g", "h", "LEAGUE_ENG", (0.6, 0.2, 0.2), (1, 1)),
            ("2026-11-11", "i", "j", "CL", (0.2, 0.2, 0.6), (1, 2))]
    ms = [mk_match(dd, "21:00", h, a, p=pp, comp=cc) for dd, h, a, cc, pp, _ in spec]
    ch.update_ledger(path, ms, pd.Timestamp("2026-11-01 09:00"))
    results = pd.DataFrame([dict(Date=dd, HomeId=h, AwayId=a, FTHG=r[0], FTAG=r[1]) for dd, h, a, cc, pp, r in spec])
    h = ch.build_history(ch.load_ledger(path), results, None)
    lg = h["leagues"]["forward"]
    assert set(lg) == {"LEAGUE_ENG", "LEAGUE_ESP", "CL"} and h["leagues"]["retro"] == {}
    assert lg["LEAGUE_ENG"]["n"] == 3 and lg["LEAGUE_ENG"]["x12"]["hit"] == round(1 / 3, 4)          # 2-0 corect; 0-1 și 1-1 greșite
    assert lg["LEAGUE_ESP"]["n"] == 1 and lg["LEAGUE_ESP"]["x12"]["hit"] == 1.0 and lg["CL"]["x12"]["hit"] == 1.0
    assert lg["LEAGUE_ENG"]["bias"] is None, "sub 30 de meciuri nu se spune nimic despre tendința ligii"
    wk = h["weekly"]["forward"]
    assert [w["w"] for w in wk] == ["2026-11-02", "2026-11-09"] and [w["n"] for w in wk] == [3, 2]
    assert wk[0]["x12"]["hit"] == round(2 / 3, 4) and wk[1]["x12"]["hit"] == 0.5
    assert wk[0]["comps"] == {"LEAGUE_ENG": [1, 2], "LEAGUE_ESP": [1, 1]} and wk[1]["comps"] == {"CL": [1, 1], "LEAGUE_ENG": [0, 1]}, (wk[0]["comps"], wk[1]["comps"])
    assert sum(w["n"] for w in wk) == h["forward"]["n"] == 5, "suma săptămânilor = totalul"
    assert sum(v["n"] for v in lg.values()) == 5, "suma ligilor = totalul"
    assert ch.by_week(ch.with_outcomes(ch.resolve(ch.load_ledger(path), results)), "forward", last_weeks=1)[0]["w"] == "2026-11-09"
    assert h["weekly"]["retro"] == []
# tendința pe ligă: model calibrat -> diferențe mici, rar «semnificative»; model prea optimist cu gazda -> H semnificativ
r = np.random.default_rng(5)
n = 600
pt = np.tile([0.45, 0.27, 0.28], (n, 1))
y = np.array([r.choice(3, p=row) for row in pt])
def bframe(pred, y):
    d = pd.DataFrame(dict(p_h=pred[:, 0], p_d=pred[:, 1], p_a=pred[:, 2], o25=0.5, res=np.array(["H", "D", "A"])[y]))
    d["hg"] = np.where(y == 0, 2, np.where(y == 1, 1, 0)); d["ag"] = np.where(y == 0, 0, np.where(y == 1, 1, 2))
    return d
ok = ch.league_bias(bframe(pt, y))
assert ok["n"] == n and set(ok["markets"]) == {"H", "D", "A", "O25"} and abs(ok["markets"]["H"]["diff"]) < 0.06 and not ok["markets"]["H"]["sig"], ok
opt = np.tile([0.60, 0.20, 0.20], (n, 1))                                               # prea încrezător în gazde: spune 60%, iese ~45%
bad = ch.league_bias(bframe(opt, y))
assert bad["markets"]["H"]["sig"] and bad["markets"]["H"]["diff"] > 0.10 and bad["markets"]["D"]["diff"] < 0, bad
assert ch.league_bias(bframe(pt[:29], y[:29])) is None and ch.BIAS_MIN_N == 30
print("OK\n")
print("TOATE TESTELE cups_history AU TRECUT.")
