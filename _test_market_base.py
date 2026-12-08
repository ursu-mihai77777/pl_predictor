"""
Teste offline pentru «piața ca bază» (README 8.20): metoda Shin, IPF pe matricea de scor, `apply_market`, The Odds API (răspunsuri construite de mână în
formatul documentat; NU răspunsuri reale), economia de credite, cheia care nu apare nicăieri, integrarea în pagină și în registru.
  1. Shin: recalculat independent (căutare cu scipy), suma 1, scade mai mult probabilitățile mici decât proporțional, fără marjă = identitate
  2. ipf_market / apply_market: marginale exacte, schimbare minimă în interiorul fiecărei clase, ponderea modelului (0, 0.5, 1), scor coerent cu rezultatul, golurile așteptate din matrice
  3. odds_api: parse_events, mediana între case, marja, Peste/Sub doar la 2.5, nume de cluburi, gazdă/oaspete inversați, zile
  4. cup_odds: cache, vârsta minimă, orizont, credite rămase, eșec cu răspuns vechi, cheie invalidă, cheia scoasă din mesaje
  5. pagină + registru: piața pe meciurile de cupă de jucat, jurnalul de cote, cote din jurnal pentru meciuri jucate, `market_base=False`, ledger `cal = 2` și probabilități brute
Date sintetice (nume inventate); nimic nu pleacă pe rețea.
"""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import poisson

import cups_history as ch
import cups_inference as ci
import cups_site as cs
import european_cups as ec
import market_base as mb
import odds_api as oa
import odds_benchmark as ob
import odds_data as od

logging.disable(logging.CRITICAL)
TODAY = pd.Timestamp("2026-10-21")

print("=" * 70)
print("1) Shin")
print("=" * 70)


def shin_ref(odds):
    """Implementare independentă: z din ecuația Σp_i(z) = 1 cu brentq."""
    q = 1.0 / np.asarray(odds, float)
    S = q.sum()
    f = lambda z: (((np.sqrt(z * z + 4 * (1 - z) * q * q / S) - z) / (2 * (1 - z))).sum() - 1.0)       # noqa: E731
    z = brentq(f, 0.0, 0.99)
    p = (np.sqrt(z * z + 4 * (1 - z) * q * q / S) - z) / (2 * (1 - z))
    return p / p.sum(), z


for o in ([2.0, 3.5, 4.0], [1.25, 6.0, 12.0], [2.6, 3.1, 2.9], [1.9, 3.4, 4.6]):
    got = od.devig([o], "shin")[0]
    want, z = shin_ref(o)
    assert np.allclose(got, want, atol=1e-8) and abs(got.sum() - 1) < 1e-12 and 0 <= z < 0.2, (o, got, want, z)
    prop = od.devig([o], "proportional")[0]
    assert got[int(np.argmin(prop))] < prop.min() and got[int(np.argmax(prop))] > prop.max(), "Shin scade mai mult probabilitatea mică și o lasă mai mare pe cea mare"
assert np.allclose(od.devig([[2.0, 4.0, 4.0]], "shin"), [[0.5, 0.25, 0.25]]), "fără marjă (suma 1/cotă = 1): identitate"
assert np.allclose(od.devig([[1.9, 1.9]], "shin"), [[0.5, 0.5]])
assert np.allclose(od.devig([[3.0, 4.0, 5.0]], "shin")[0].sum(), 1.0), "suma 1/cotă < 1 (arbitraj): doar normalizat"
many = od.devig(np.array([[2.0, 3.5, 4.0], [1.5, 4.0, 7.0]]), "shin")
assert many.shape == (2, 3) and np.allclose(many.sum(axis=1), 1)
for bad in ([[1.0, 3.0, 4.0]], [[np.nan, 3.0, 4.0]]):
    try:
        od.devig(bad, "shin")
        raise AssertionError("cote invalide trebuie să dea eroare")
    except ValueError:
        pass
print("OK — Shin = implementarea independentă, suma 1, comportament favorit–outsider, cazuri limită.\n")

print("=" * 70)
print("2) ipf_market / apply_market")
print("=" * 70)
N = 11
lam_h, lam_a = 1.7, 1.1
M0 = np.outer(poisson.pmf(np.arange(N), lam_h), poisson.pmf(np.arange(N), lam_a))
M0 = M0 / M0.sum()
MAT = pd.DataFrame(M0)
i_, j_ = np.indices(M0.shape)
cls = [i_ > j_, i_ == j_, i_ < j_]
pm0 = np.array([M0[c].sum() for c in cls])
over0 = float(M0[(i_ + j_) >= 3].sum())
btts0 = float(M0[(i_ > 0) & (j_ > 0)].sum())
ROW = pd.Series({"Competition": "CL", "Home": "A", "Away": "B", "ProbHome": pm0[0], "ProbDraw": pm0[1], "ProbAway": pm0[2], "ProbOver2.5": over0, "ProbBTTS": btts0,
                 "ProbOver1.5": 0.0, "ProbOver3.5": 0.0, "PredictedResult": "H", "Confidence": pm0.max(), "ConfidenceLabel": "x", "P_1X": 0, "P_X2": 0, "P_12": 0,
                 "PredictedScore": "1-0", "ScoreProb": 0.1, "ExpHomeGoals": lam_h, "ExpAwayGoals": lam_a, "FairOddsHome": 0, "FairOddsDraw": 0, "FairOddsAway": 0})
q = np.array([0.30, 0.30, 0.40])
M1 = mb.ipf_market(M0, q)
assert all(abs(M1[c].sum() - q[k]) < 1e-9 for k, c in enumerate(cls)) and abs(M1.sum() - 1) < 1e-12
for k, c in enumerate(cls):                                        # doar 1X2 forțat: în interiorul fiecărei clase raportul față de model e constant (schimbare minimă)
    ratio = M1[c] / M0[c]
    assert np.allclose(ratio, ratio[0], rtol=1e-9), "schimbare minimă: aceeași scalare pentru toate celulele clasei"
M2 = mb.ipf_market(M0, q, 0.62)
assert all(abs(M2[c].sum() - q[k]) < 1e-7 for k, c in enumerate(cls)) and abs(M2[(i_ + j_) >= 3].sum() - 0.62) < 1e-7, "1X2 și Peste 2.5 exact"
mkt = dict(p=[0.30, 0.30, 0.40], po=0.62)
r0, m0, raw0 = mb.apply_market(ROW, MAT, mkt, 0.0)
assert raw0 and np.allclose(raw0["p"], pm0) and abs(raw0["o25"] - over0) < 1e-12 and abs(raw0["btts"] - btts0) < 1e-12, "brutul = modelul dinainte"
assert np.allclose([r0["ProbHome"], r0["ProbDraw"], r0["ProbAway"]], q) and abs(r0["ProbOver2.5"] - 0.62) < 1e-7
assert r0["PredictedResult"] == "A" and abs(r0["P_1X"] - 0.60) < 1e-9 and abs(r0["P_X2"] - 0.70) < 1e-9 and abs(r0["P_12"] - 0.70) < 1e-9
assert r0["FairOddsAway"] == round(1 / 0.4, 2)
Mn = m0.to_numpy()
hh, aa = (int(x) for x in r0["PredictedScore"].split("-"))
assert hh < aa, "scorul prezis e coerent cu rezultatul prezis (2)"
assert abs(r0["ScoreProb"] - Mn[hh, aa]) < 1e-12 and Mn[hh, aa] == Mn[(i_ < j_)].max()
gi = np.arange(N)
assert abs(r0["ExpHomeGoals"] - (Mn.sum(axis=1) * gi).sum()) < 1e-9 and abs(r0["ExpAwayGoals"] - (Mn.sum(axis=0) * gi).sum()) < 1e-9
assert abs(r0["ProbOver1.5"] - Mn[(i_ + j_) >= 2].sum()) < 1e-9 and abs(r0["ProbOver3.5"] - Mn[(i_ + j_) >= 4].sum()) < 1e-9
assert abs(r0["ProbBTTS"] - Mn[(i_ > 0) & (j_ > 0)].sum()) < 1e-9
# fără Peste/Sub în cotă: 1X2 forțat, Peste 2.5 urmează din matrice (nu rămâne la valoarea veche)
r1, m1, _ = mb.apply_market(ROW, MAT, dict(p=[0.30, 0.30, 0.40], po=None), 0.0)
assert np.allclose([r1["ProbHome"], r1["ProbDraw"], r1["ProbAway"]], q) and abs(r1["ProbOver2.5"] - m1.to_numpy()[(i_ + j_) >= 3].sum()) < 1e-9
# ponderea modelului: 1 = modelul, 0.5 = la mijloc
rw1, _, _ = mb.apply_market(ROW, MAT, mkt, 1.0)
assert np.allclose([rw1["ProbHome"], rw1["ProbDraw"], rw1["ProbAway"]], pm0, atol=1e-7) and abs(rw1["ProbOver2.5"] - over0) < 1e-7
rwh, _, _ = mb.apply_market(ROW, MAT, mkt, 0.5)
assert np.allclose([rwh["ProbHome"], rwh["ProbDraw"], rwh["ProbAway"]], 0.5 * q + 0.5 * pm0, atol=1e-7)
# cote invalide / lipsă: nimic nu se schimbă
for badm in (None, {}, dict(p=[0.5, 0.5]), dict(p=[0.5, 0.3, 0.3]), dict(p=[0.5, 0.5, 0.0]), dict(p=[np.nan, 0.5, 0.5])):
    rr, mm_, rawb = mb.apply_market(ROW, MAT, badm, 0.0)
    assert rawb is None and rr is ROW and mm_ is MAT, badm
# ponderea din etalon
assert mb.model_weight(None) == 0.0 and mb.model_weight({"blend_w": 0.25}) == 0.25 and mb.model_weight({"blend_w": 0.25}, 0.5) == 0.5 and mb.model_weight({"blend_w": 7}) == 1.0
assert mb.model_weight({"blend_w": None}) == 0.0
print("OK — marginale exacte, schimbare minimă, coerența scorului / golurilor / Peste / BTTS, ponderea modelului, intrări invalide ignorate.\n")

print("=" * 70)
print("3) odds_api: format, mediană, nume, zile")
print("=" * 70)


def ev(eid, t, home, away, books):
    return dict(id=eid, sport_key="soccer_uefa_champs_league", commence_time=t, home_team=home, away_team=away, bookmakers=books)


def book(key, h, d, a, over=None, under=None, extra_point=True):
    mk = [dict(key="h2h", outcomes=[dict(name=h[0], price=h[1]), dict(name=a[0], price=a[1]), dict(name="Draw", price=d)])]
    if over is not None:
        outs = [dict(name="Over", price=over, point=2.5), dict(name="Under", price=under, point=2.5)]
        if extra_point:
            outs += [dict(name="Over", price=3.2, point=3.5), dict(name="Under", price=1.3, point=3.5)]
        mk.append(dict(key="totals", outcomes=outs))
    return dict(key=key, title=key.upper(), last_update="2026-10-21T08:00:00Z", markets=mk)


def payload_alfa(home="Alfa FC", away="Beta CF"):
    return [ev("e1", "2026-10-22T19:00:00Z", home, away, [
        book("b1", (home, 2.00), 3.40, (away, 3.80), 1.85, 2.00), book("b2", (home, 2.10), 3.60, (away, 3.50), 1.90, 1.95),
        book("b3", (home, 1.95), 3.50, (away, 3.90), 1.80, 2.05), book("b4", (home, 2.05), 3.30, (away, 3.70)),                    # fără Peste/Sub
        book("odd", (home, 9.0), 1.5, (away, 1.2))])]                                                                              # casă cu cote aberante: mediana le ignoră


evs = oa.parse_events(payload_alfa())
assert len(evs) == 1 and evs[0]["home"] == "Alfa FC" and len(evs[0]["books"]) == 5 and evs[0]["t"] == "2026-10-22T19:00Z"
assert evs[0]["books"][0]["h2h"] == [2.0, 3.4, 3.8] and evs[0]["books"][0]["ou"] == [1.85, 2.0], "doar linia 2.5 (nu 3.5)"
assert evs[0]["books"][3]["ou"] is None
c = oa.consensus(evs[0], "power")
med = [float(np.median(x)) for x in zip(*[b["h2h"] for b in evs[0]["books"]])]
assert np.allclose(c["o"], med) and c["n_books"] == 5 and np.allclose(c["o"], [2.05, 3.4, 3.7]), c["o"]
assert np.allclose(c["p"], od.devig([c["o"]], "power")[0]) and abs(c["m"] - ((1 / np.array(c["o"])).sum() - 1)) < 1e-12
assert c["ou"] == [1.85, 2.0] and abs(c["po"] - od.devig([[1.85, 2.0]], "power")[0][0]) < 1e-12, "Peste/Sub: mediana celor 3 case care îl au"
assert "The Odds API" in c["src"] and "5 case" in c["src"]
# 1X2 incomplet / cote ≤ 1 / egalul cu alt nume / format neașteptat
bad = [ev("x", "2026-10-22T19:00:00Z", "A", "B", [dict(key="k", markets=[dict(key="h2h", outcomes=[dict(name="A", price=2.0), dict(name="B", price=3.0)])])]),
       ev("y", "2026-10-22T19:00:00Z", "A", "B", [dict(key="k", markets=[dict(key="h2h", outcomes=[dict(name="A", price=1.0), dict(name="B", price=3.0), dict(name="Draw", price=3.0)])])]),
       ev("z", "2026-10-22T19:00:00Z", "A", "B", [dict(key="k", markets=[dict(key="h2h", outcomes=[dict(name="A", price=2.0), dict(name="B", price=3.0), dict(name="Remiză", price=3.2)])])]),
       dict(id="w", home_team="", away_team="B", commence_time="2026-10-22T19:00:00Z"), "nu e dict"]
pb = oa.parse_events(bad)
assert [oa.consensus(e) is None for e in pb[:2]] == [True, True] and oa.consensus(pb[2]) is not None and np.allclose(oa.consensus(pb[2])["o"], [2.0, 3.2, 3.0]), "egalul = singurul rezultat care nu e o echipă"
assert len(pb) == 3, "evenimentele fără nume sau care nu sunt dict-uri sunt sărite"
for notlist in ({"message": "x"}, None, "x"):
    try:
        oa.parse_events(notlist)
        raise AssertionError("un răspuns care nu e listă trebuie să dea eroare")
    except oa.OddsApiError:
        pass
absurd = [ev("q", "2026-10-22T19:00:00Z", "A", "B", [book("k", ("A", 1.2), 2.0, ("B", 1.3))])]       # marjă ~ +145%
assert oa.consensus(oa.parse_events(absurd)[0]) is None, "marjă nerezonabilă: nu e o piață 1X2"
# legarea de meciuri
mt = [dict(id="2026-10-22|CL|ENG:alfa|ENG:beta", date="2026-10-22", comp="CL", hn="Alfa FC", an="Beta CF", played=False),
      dict(id="2026-10-22|CL|ENG:gama|ENG:alfa2", date="2026-10-22", comp="CL", hn="Gama", an="Alfa FC", played=False)]
mk, rp = oa.match_events({"CL": evs}, mt)
assert list(mk) == [mt[0]["id"]] and rp["matched"] == 1 and rp["no_event"] == ["2026-10-22 CL Gama – Alfa FC"] and rp["unmatched_events"] == []
# alt nume pentru același club
mk2, _ = oa.match_events({"CL": oa.parse_events(payload_alfa("Alfa", "Beta"))}, mt[:1])
assert mt[0]["id"] in mk2, "«Alfa» = «Alfa FC»"
# gazdă și oaspete inversați: nu se potrivesc (nu ghicesc), dar se raportează
mk3, r3 = oa.match_events({"CL": oa.parse_events(payload_alfa("Beta CF", "Alfa FC"))}, mt[:1])
assert not mk3 and r3["swapped"] == ["2026-10-22 CL Alfa FC – Beta CF"] and len(r3["unmatched_events"]) == 1
# zile: ±1 da, 2 zile nu
for dd, ok in (("2026-10-21", True), ("2026-10-23", True), ("2026-10-24", False), ("2026-10-20", False)):
    m_ = dict(mt[0], date=dd)
    assert (m_["id"] in oa.match_events({"CL": evs}, [m_])[0]) == ok, dd
# alt campionat: nu se amestecă
assert not oa.match_events({"EL": evs}, mt[:1])[0]
# un eveniment nu se folosește pentru două meciuri
mk4, _ = oa.match_events({"CL": evs}, [mt[0], dict(mt[0], id="dublura")])
assert len(mk4) == 1
print("OK — format, mediană de mână, linia 2.5, egal cu alt nume, evenimente invalide, nume alternative, inversare, zile.\n")

print("=" * 70)
print("4) cup_odds: cache, orizont, credite, eșecuri, cheia nu apare")
print("=" * 70)
KEY = "SECRETKEY123"


class Resp:
    def __init__(self, status=200, body=None, remaining="480", text=""):
        self.status_code, self._body, self.text = status, body, text
        self.headers = {"x-requests-remaining": remaining, "x-requests-used": "20", "x-requests-last": "2"}

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class Fake:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def __call__(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return r


NOW = pd.Timestamp("2026-10-21 10:00")
ms = [dict(id="2026-10-22|CL|ENG:alfa|ENG:beta", date="2026-10-22", comp="CL", hn="Alfa FC", an="Beta CF", played=False),
      dict(id="2026-10-23|EL|X:a|X:b", date="2026-11-10", comp="EL", hn="Eta", an="Theta", played=False),                  # EL peste 3 zile: nu apelez
      dict(id="2026-10-10|CL|ENG:alfa|ENG:gama", date="2026-10-10", comp="CL", hn="Alfa FC", an="Gama", played=True),      # jucat: nu e cerut
      dict(id="2026-10-22|LEAGUE_ENG|ENG:a|ENG:b", date="2026-10-22", comp="LEAGUE_ENG", hn="Alfa FC", an="Beta CF", played=False)]   # campionat: nu e cerut
with tempfile.TemporaryDirectory() as td:
    lines = []
    f = Fake([Resp(200, payload_alfa())])
    got, rep = oa.cup_odds(ms, None, td, NOW, get=f, log=lines.append)
    assert got == {} and not f.calls and "fără cheie" in rep["status"], "fără cheie: niciun apel"
    got, rep = oa.cup_odds(ms, KEY, td, NOW, get=f, log=lines.append)
    assert len(f.calls) == 1, f.calls                                                                       # doar CL: EL e la 20 de zile, jucatul și campionatul nu se cer
    url, params = f.calls[0]
    assert url == "https://api.the-odds-api.com/v4/sports/soccer_uefa_champs_league/odds/" and params["regions"] == "eu" and params["markets"] == "h2h,totals" and params["oddsFormat"] == "decimal"
    assert list(got) == [ms[0]["id"]] and got[ms[0]["id"]]["n_books"] == 5 and rep["sports"]["CL"]["source"] == "api" and rep["sports"]["EL"]["source"] == "skipped"
    assert rep["remaining"] == 480 and "480" in rep["status"] and rep["matched"] == 1
    assert (Path(td) / oa.CACHE_NAME).exists() and KEY not in (Path(td) / oa.CACHE_NAME).read_text(encoding="utf-8"), "cache-ul nu conține cheia"
    # a doua rulare, la 2 ore distanță: răspunsul salvat, fără apel
    got2, rep2 = oa.cup_odds(ms, KEY, td, NOW + pd.Timedelta(hours=2), get=f, log=lines.append)
    assert len(f.calls) == 1 and got2.keys() == got.keys() and rep2["sports"]["CL"]["source"] == "cache" and rep2["sports"]["CL"]["age_h"] == 2.0
    assert "acum 2 h" in got2[ms[0]["id"]]["src"] and got2[ms[0]["id"]]["asof"] == "2026-10-21T10:00Z"
    # peste 8 ore: apel nou
    f.responses = [Resp(200, payload_alfa(), remaining="478")]
    got3, rep3 = oa.cup_odds(ms, KEY, td, NOW + pd.Timedelta(hours=9), get=f, log=lines.append)
    assert len(f.calls) == 2 and rep3["sports"]["CL"]["source"] == "api" and rep3["remaining"] == 478
    # apel eșuat: răspunsul vechi (< 36 h), cu cheia scoasă din mesaj
    fail = Fake([RuntimeError(f"HTTPSConnectionPool: GET /v4/sports/x/odds/?apiKey={KEY}&regions=eu failed")])
    got4, rep4 = oa.cup_odds(ms, KEY, td, NOW + pd.Timedelta(hours=20), get=fail, log=lines.append)
    assert len(fail.calls) == 1 and rep4["sports"]["CL"]["source"] == "stale-cache" and list(got4) == [ms[0]["id"]], rep4
    assert KEY not in json.dumps(rep4) and "***" in rep4["sports"]["CL"]["note"] and all(KEY not in x for x in lines)
    # peste 36 h fără răspuns bun: nicio cotă, eroare spusă
    got5, rep5 = oa.cup_odds(ms, KEY, td, NOW + pd.Timedelta(hours=60), get=fail, log=lines.append)
    assert got5 == {} and rep5["sports"]["CL"]["source"] == "error" and KEY not in json.dumps(rep5)
    # sub MIN_REMAINING credite: nu mai apelez
    with tempfile.TemporaryDirectory() as td2:
        f2 = Fake([Resp(200, payload_alfa(), remaining="10")])
        oa.cup_odds(ms, KEY, td2, NOW, get=f2, log=lines.append)
        got6, rep6 = oa.cup_odds(ms, KEY, td2, NOW + pd.Timedelta(hours=10), get=f2, log=lines.append)
        assert len(f2.calls) == 1 and rep6["sports"]["CL"]["source"] == "cache" and "credite" in rep6["sports"]["CL"]["note"] and got6
    # HTTP 401 / 429 / 422 / JSON stricat: erori clare, fără cheie
    for status, frag in ((401, "cheie invalidă"), (429, "prea multe"), (422, "respinși"), (500, "HTTP 500")):
        with tempfile.TemporaryDirectory() as td3:
            g, rp_ = oa.cup_odds(ms, KEY, td3, NOW, get=Fake([Resp(status, None, text=f"error for {KEY}")]), log=lines.append)
            assert g == {} and frag in rp_["sports"]["CL"]["note"] and KEY not in json.dumps(rp_), (status, rp_["sports"]["CL"])
    with tempfile.TemporaryDirectory() as td3:
        g, rp_ = oa.cup_odds(ms, KEY, td3, NOW, get=Fake([Resp(200, ValueError("nu e json"))]), log=lines.append)
        assert g == {} and rp_["sports"]["CL"]["source"] == "error"
    # fără director de cache: merge, doar că nu salvează
    f7 = Fake([Resp(200, payload_alfa())])
    g7, _ = oa.cup_odds(ms, KEY, None, NOW, get=f7, log=lines.append)
    assert len(g7) == 1
    assert all(KEY not in x for x in lines)
    sl = oa.slim(rep)
    assert set(sl) == {"status", "remaining", "matched", "sports", "no_event", "swapped"} and oa.slim(None) is None
print("OK — un apel pe sport cu meci apropiat, cache 8 h, răspuns vechi la eșec, nimic sub 15 credite, mesaje de eroare, cheia nu apare nicăieri.\n")

print("=" * 70)
print("5) Pagină + registru")
print("=" * 70)
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta FC", "Epsilon", "Zeta", "Eta", "Theta"]


def make_world():
    rng = np.random.default_rng(11)
    reg = ec.ClubRegistry()
    ids = [reg.resolve(n, "ENG") for n in NAMES]
    strength = rng.normal(0, 0.5, 8)
    recs = []
    for s in range(5):
        base = pd.Timestamp("2022-08-10") + pd.Timedelta(days=364 * s)
        for rnd in range(14):
            perm = rng.permutation(8)
            when = base + pd.Timedelta(days=7 * rnd)
            for k in range(0, 8, 2):
                i, j = perm[k], perm[k + 1]
                hg = int(rng.poisson(np.exp(0.3 + 0.5 * (strength[i] - strength[j]) + 0.1)))
                ag = int(rng.poisson(np.exp(0.2 - 0.5 * (strength[i] - strength[j]))))
                played = when < TODAY - pd.Timedelta(days=7)
                recs.append(dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG", Home=ids[i], Away=ids[j],
                                 HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan,
                                 Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played))
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg


M, REG = make_world()
ENG = ci.CupEngine(M, REG, today=TODAY)
BENCH = ob.load_benchmark()
base_p = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH)
cl_up = [m for m in base_p["matches"] if m["comp"] == "CL" and not m["res"] and not m["missing_result"]]
cl_played = [m for m in base_p["matches"] if m["comp"] == "CL" and m["res"] and m["asof"]]
assert len(cl_up) >= 4 and len(cl_played) >= 2, (len(cl_up), len(cl_played))
assert all(m["base"] == "model" and m["p"] == m["pm"] for m in base_p["matches"]) or all(m["base"] == "model" for m in base_p["matches"]), "fără cote: baza e modelul"
assert base_p["meta"]["market"]["base"]["n_market"] == 0 and base_p["meta"]["market"]["odds_api"] is None


def fake_events(matches, n_books=3, swap=()):
    """Evenimente The Odds API pentru meciurile date, cu cote generate (marja ~5%)."""
    rng = np.random.default_rng(3)
    out = []
    for k, m in enumerate(matches):
        h, a = (m["a"]["name"], m["h"]["name"]) if k in swap else (m["h"]["name"], m["a"]["name"])
        pr = rng.dirichlet([6, 3, 4])
        books = [book(f"b{b}", (h, float(round(1 / (pr[0] * 1.05), 2))), float(round(1 / (pr[1] * 1.05), 2)), (a, float(round(1 / (pr[2] * 1.05), 2))), 1.9, 1.95) for b in range(n_books)]
        out.append(ev(f"ev{k}", f"{m['date']}T19:00:00Z", h, a, books))
    return out


assert all(pd.Timestamp(m["date"]) > TODAY + pd.Timedelta(days=3) for m in cl_up), "în lumea sintetică meciurile de cupă de jucat sunt la peste 3 zile de «azi»"
NOW0 = pd.Timestamp("2026-10-21 08:00")                      # meciurile sunt la 7 zile: sub orizontul de 3 zile nu e nimic de cerut
NOW5 = pd.Timestamp("2026-10-26 08:00")                      # cu 2 zile înainte: apelez
with tempfile.TemporaryDirectory() as td:
    hd = Path(td) / "hist"
    api0 = Fake([Resp(200, fake_events(cl_up))])
    P0 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=Path(td) / "h0", now=NOW0, odds_api_key=KEY, odds_api_get=api0)
    assert not api0.calls and P0["meta"]["market"]["base"]["n_market"] == 0 and P0["meta"]["market"]["odds_api"]["sports"]["CL"]["source"] == "skipped", "meciuri la 7 zile: niciun credit consumat"
    api = Fake([Resp(200, fake_events(cl_up, swap={0}))])           # primul meci cu gazdă/oaspete inversați -> fără cote, raportat
    lines = []
    PB = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=hd, now=NOW5, odds_api_key=KEY, odds_api_get=api, log=lines.append)
    assert len(api.calls) == 1, "un singur apel (CL), nu pentru fiecare meci"
    mk_ids = {m["id"] for m in PB["matches"] if m.get("mkt")}
    want_ids = {m["id"] for m in cl_up[1:]}
    assert mk_ids == want_ids, (len(mk_ids), len(want_ids))
    bs = PB["meta"]["market"]["base"]
    w_m = bs["w_model"]
    assert bs["on"] and bs["n_market"] == len(want_ids) and bs["by_kind"]["cup"] + bs["by_kind"]["euro2"] == len(want_ids) and bs["by_kind"]["league"] == 0
    assert w_m == (BENCH or {}).get("blend_w", 0.0) and bs["w_measured"] is True
    oar = PB["meta"]["market"]["odds_api"]
    assert oar["matched"] == len(want_ids) and oar["sports"]["CL"]["source"] == "api" and oar["remaining"] == 480 and len(oar["swapped"]) == 1
    for m in PB["matches"]:
        if m["id"] in want_ids:
            k = m["mkt"]
            assert m["base"] == "market" and "The Odds API" in k["src"] and k["ou"] == [1.9, 1.95] and abs(sum(k["p"]) - 1) < 1e-9
            assert np.allclose(m["p"], (1 - w_m) * np.array(k["p"]) + w_m * np.array(m["pm"]), atol=1e-6), (m["p"], k["p"], m["pm"])
            assert abs(m["ov"]["o25"] - ((1 - w_m) * k["po"] + w_m * m["pmo"])) < 1e-6, "Peste 2.5 = cel al pieței (cu ponderea modelului)"
            assert m["pm"] != m["p"] or w_m == 1.0, "modelul brut e păstrat separat"
            assert m["pred"] == ["H", "D", "A"][int(np.argmax(m["p"]))]
            hs, as_ = (int(x) for x in m["score"].split("-"))
            assert {"H": hs > as_, "D": hs == as_, "A": hs < as_}[m["pred"]], "scorul prezis e coerent cu rezultatul prezis"
            assert abs(m["dc"][0] - (m["p"][0] + m["p"][1])) < 1e-9 and sum(m["tdist"]) > 0.99
        elif m["id"] in {x["id"] for x in cl_up}:
            assert m["base"] == "model" and "mkt" not in m
    # nimic nu depinde de cheie în pagină / log
    txt = cs.to_json_text(PB)
    assert KEY not in txt and all(KEY not in x for x in lines)
    assert any("Cote cupe (The Odds API)" in x for x in lines)
    # jurnalul de cote și registrul
    olog = od.load_odds_log(hd / "odds_log.csv")
    assert set(olog["mid"]) == want_ids, "cotele cupelor se înregistrează înainte de meci"
    led = ch.load_ledger(hd / "ledger.csv")
    fw = led[(led["kind"] == "forward") & led["mid"].isin(want_ids)]
    assert len(fw) == len(want_ids) and (fw["cal"] == 2).all(), "cal = 2: probabilitățile din registru sunt ale pieței"
    byid = {m["id"]: m for m in PB["matches"]}
    for r in fw.itertuples(index=False):
        m = byid[r.mid]
        assert np.allclose([r.p_h, r.p_d, r.p_a], m["p"], atol=1e-9) and np.allclose([r.r_h, r.r_d, r.r_a], m["pm"], atol=1e-9), "p_* = afișat (piață), r_* = modelul brut"
    # fără cheie, a doua zi: cotele din jurnal (mai vechi de 72 h nu se folosesc; mai noi da)
    PL = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=hd, now=NOW5 + pd.Timedelta(hours=30))
    got_log = {m["id"] for m in PL["matches"] if m.get("mkt")}
    assert got_log == want_ids and all("înainte de meci" in byid_["mkt"]["src"] for byid_ in PL["matches"] if byid_.get("mkt")), "fără API: ultimele cote înregistrate"
    assert all(m["base"] == "market" for m in PL["matches"] if m["id"] in want_ids)
    PL2 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=hd, now=NOW5 + pd.Timedelta(hours=80))
    assert not any(m.get("mkt") for m in PL2["matches"]), "cote mai vechi de 72 h: nu mai sunt «piața de acum»"
    PL3 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=hd, now=NOW5 + pd.Timedelta(hours=30), odds_log=False)
    assert not any(m.get("mkt") for m in PL3["matches"]), "odds_log=False: fără cote din jurnal"
    # cote din jurnal pentru un meci JUCAT (înregistrate înainte de meci): piața ca bază și în fereastra «din trecut»
    pm_ = cl_played[0]
    pd.DataFrame([dict(mid=pm_["id"], made_at=(pd.Timestamp(pm_["date"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%dT10:00"), oh=2.2, od=3.3, oa=3.4, o_over=np.nan, o_under=np.nan)])[od.ODDS_LOG_COLUMNS] \
        .to_csv(hd / "odds_log.csv", mode="a", header=not (hd / "odds_log.csv").exists(), index=False)       # cotele cupelor stau acum în odds_log_api.csv; fișierul principal poate lipsi
    PP = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=hd, now=NOW5 + pd.Timedelta(hours=80))
    mp = next(m for m in PP["matches"] if m["id"] == pm_["id"])
    assert mp["base"] == "market" and mp["res"] and mp["mkt"]["o"] == [2.2, 3.3, 3.4] and np.allclose(mp["mkt"]["p"], od.devig([[2.2, 3.3, 3.4]], PP["meta"]["market"]["method"])[0])
    assert PP["meta"]["market"]["window"]["n"] >= 1, "meciul jucat cu cote intră în comparația model–piață (modelul brut vs piață)"
    # market_base=False: aceleași cote, dar probabilitățile rămân ale modelului
    PM = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=Path(td) / "h2", now=NOW5, odds_api_key=KEY,
                          odds_api_get=Fake([Resp(200, fake_events(cl_up))]), market_base=False)
    assert PM["meta"]["market"]["base"]["on"] is False and PM["meta"]["market"]["base"]["n_market"] == 0
    for m in PM["matches"]:
        if m["id"] in {x["id"] for x in cl_up}:
            assert m["base"] == "model" and m.get("mkt") and np.allclose(m["p"], m["pm"]), "cote atașate, probabilități ale modelului"
    base_by = {m["id"]: m for m in base_p["matches"]}
    assert all(np.allclose(m["p"], base_by[m["id"]]["p"], atol=1e-9) for m in PM["matches"] if m["id"] in base_by), "market_base=False dă exact predicțiile fără cote"
    # etalon lipsă: ponderea implicită 0 (piața singură)
    PNB = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, history_dir=Path(td) / "h3", now=NOW5, odds_api_key=KEY, odds_api_get=Fake([Resp(200, fake_events(cl_up))]))
    assert PNB["meta"]["market"]["base"]["w_model"] == 0.0 and PNB["meta"]["market"]["base"]["w_measured"] is False
    PW = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark=BENCH, history_dir=Path(td) / "h4", now=NOW5, odds_api_key=KEY,
                          odds_api_get=Fake([Resp(200, fake_events(cl_up))]), model_w=0.5)
    m5 = next(m for m in PW["matches"] if m["id"] == cl_up[2]["id"])
    assert np.allclose(m5["p"], 0.5 * np.array(m5["mkt"]["p"]) + 0.5 * np.array(m5["pm"]), atol=1e-6) and PW["meta"]["market"]["base"]["w_measured"] is False
    # forward_vs_market folosește modelul BRUT, nu probabilitățile afișate
    led_m = ch.load_ledger(hd / "ledger.csv")
    led_m = led_m[(led_m["cal"] == 2) & (led_m["mid"] == cl_up[1]["id"])]              # ultimele rânduri ale meciului din registru pot fi fără piață (rulările de mai sus cu odds_log=False)
    assert len(led_m) >= 1
    ev_ = ch.resolve(led_m, pd.DataFrame(dict(Date=[pd.Timestamp(cl_up[1]["date"])], HomeId=[cl_up[1]["id"].split("|")[2]], AwayId=[cl_up[1]["id"].split("|")[3]], FTHG=[2], FTAG=[0])))
    fv = ob.forward_vs_market(ev_, od.load_odds_log(hd / "odds_log.csv"), "power")
    r_ = ev_[ev_["mid"] == cl_up[1]["id"]].iloc[0]
    assert fv["n"] == 1 and abs(fv["model"]["ll"] - (-np.log(r_["r_h"]))) < 1e-4, (fv, r_["r_h"], r_["p_h"])
    d_ = ch.with_outcomes(ev_)
    assert "x12_model" in d_ and int(ch.summarize(d_)["n_market"]) == 1
print("OK — piața ca bază în pagină, registru cu cal = 2 și r_* brute, cote din jurnal, market_base=False identic cu rularea fără cote, ponderi.\n")

print("=" * 70)
print("6) Browser (400 px): insigna «piață», nota «Bază», cota ta față de piață, panourile din Istoric")
print("=" * 70)
try:
    from playwright.sync_api import sync_playwright
except Exception:
    sync_playwright = None
if sync_playwright is None:
    print("SKIP — Playwright nu e instalat.\n")
else:
    mk_match = next(m for m in PB["matches"] if m.get("base") == "market")
    mo_match = next((m for m in PB["matches"] if m.get("base") == "model" and m["date"] == mk_match["date"]), None)
    with tempfile.TemporaryDirectory() as td:
        page_path = Path(td) / "index.html"
        page_path.write_text(cs.render_html(PB, standalone=True), encoding="utf-8")
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(page_path.as_uri())
                page.wait_for_selector("article.row", timeout=10000)
                page.click(f'button.day[data-d="{mk_match["date"]}"]')
                page.click("#toggleall")
                day = page.inner_text("#day")
                low = day.lower()
                assert page.locator(".badges .badge", has_text="piață").count() >= 1, "insigna «piață» pe meciurile cu bază de piață"
                assert "bază: piața." in low and "modelul singur ar fi zis" in low and "ponderea modelului în amestec: 0" in low
                assert "pentru cupe ponderea e preluată din campionate" in low, "pentru cupe: ponderea e extrapolată, scris în pagină"
                assert "cota = the odds api" in low or "the odds api" in low
                assert "model = modelul singur, fără cote" in low
                # comparatorul: cota ta față de piața mea
                box = page.locator(f'.cmpbox[data-mid="{mk_match["id"]}"]')
                for i, v in enumerate(("2.10", "3.40", "3.50")):
                    box.locator(f'input[data-i="{i}"]').fill(v)
                out = box.locator(".cmpout").inner_text().lower()
                assert "cota ta față de piața mea" in out and "cota corectă a pieței" in out and "nu am măsurat dacă asemenea diferențe aduc profit" in out, out[:400]
                got_ev = [float(x.replace(",", ".").replace("−", "-").replace("%", "")) for x in page.locator(f'.cmpbox[data-mid="{mk_match["id"]}"] table.cmp').nth(1).locator("tr td:last-child").all_inner_texts()]
                want_ev = [round(mk_match["mkt"]["p"][i] * o - 1, 3) * 100 for i, o in enumerate((2.10, 3.40, 3.50))]
                assert np.allclose(got_ev, want_ev, atol=0.06), (got_ev, want_ev)
                if mo_match:
                    pass
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal cu detaliile deschise"
                page.click('.tabs button[data-tab="hist"]')
                d = page.inner_text("#dash").lower()
                assert "baza probabilităților din pagină" in d and f"cotele casei la {PB['meta']['market']['base']['n_market']} din " in d
                assert "cote pentru cupe (the odds api)" in d
                html = page.inner_html("#dash").lower().replace("<br>", " ")
                assert "480" in html and "cl: api" in html and "gazdă/oaspete inversați" in html
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal în Istoric"
                assert not errors, errors
                # o pagină fără cheie / fără piață: nota «Bază: modelul», fără erori
                p0 = Path(td) / "base.html"
                p0.write_text(cs.render_html(base_p, standalone=True), encoding="utf-8")
                page.goto(p0.as_uri())
                page.wait_for_selector(".tabs button", timeout=10000)
                page.click('.tabs button[data-tab="match"]')                      # taburile se rețin în browser (localStorage): revin la «Meciuri»
                page.wait_for_selector("article.row", timeout=10000)
                page.click(f'button.day[data-d="{cl_up[0]["date"]}"]')
                page.click("#toggleall")
                assert page.locator(".badges .badge", has_text="piață").count() == 0
                assert not errors, errors
                browser.close()
            print("OK — insigna, nota de bază, comparația de prețuri recalculată de mână, panourile din Istoric; fără erori JS, fără scroll orizontal.\n")
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
                print("SKIP — Chromium indisponibil:", str(exc).splitlines()[0], "\n")
            else:
                raise

print("TOATE TESTELE «piața ca bază» AU TRECUT")
