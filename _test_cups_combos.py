"""
Teste pentru combinații (README 8.21): `cups_combos` (probabilități comune din matrice) + `cups_bets.build_combos` / jurnal / evaluare + integrare în pagină.
  1. probabilitatea comună: verificată cu o sumă independentă pe matrice, cu simulare Monte Carlo și cu marginile Fréchet; corelația NU e ignorată (≠ produs)
  2. regulile de alegere: praguri, meciuri diferite, numărul de selecții, ordinea, cota corectă / minimă
  3. rezultate: `hit` pe fiecare selecție și pe combinație
  4. jurnal: scriere, fără dubluri, ultima versiune a fiecărei combinații, fișiere vechi fără `combos`, rezolvare, suprapunere în pagină, evaluare pe fel de combinație
  5. pagină: `sgp` în fiecare meci, `bets[zi]["combos"]`, JSON valid
"""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import poisson

import cups_bets as cb
import cups_combos as cc
import cups_inference as ci
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
REF = {"league": {"picks": {"main_1_2": dict(n=7378, hit=0.65, avg_prob=0.67), "main_double": dict(n=6339, hit=0.745, avg_prob=0.747),
                            "safer_double": dict(n=7378, hit=0.857, avg_prob=0.87), "Peste 2.5": dict(n=1802, hit=0.654, avg_prob=0.649)}}}

print("=" * 70)
print("1) Probabilitatea comună din matrice")
print("=" * 70)


def mat(lh, la, rho=0.0):
    M = np.outer(poisson.pmf(np.arange(9), lh), poisson.pmf(np.arange(9), la))
    if rho:
        M[0, 0] *= 1 - lh * la * rho; M[0, 1] *= 1 + lh * rho; M[1, 0] *= 1 + la * rho; M[1, 1] *= 1 - rho
    return M / M.sum()


diffs = []
for lh, la in ((1.8, 0.9), (1.1, 1.3), (0.8, 0.6), (2.6, 1.9)):
    M = mat(lh, la, 0.05)
    P = cc.sgp_probs(M)
    assert set(P) == set(cc.SGP_CODES) == set(cc.SGP_DEFS)
    brute = {"1X&O15": sum(M[i, j] for i in range(9) for j in range(9) if i >= j and i + j >= 2), "X2&O15": sum(M[i, j] for i in range(9) for j in range(9) if j >= i and i + j >= 2),
             "1&O15": sum(M[i, j] for i in range(9) for j in range(9) if i > j and i + j >= 2), "2&O15": sum(M[i, j] for i in range(9) for j in range(9) if j > i and i + j >= 2),
             "O25&BTTS": sum(M[i, j] for i in range(1, 9) for j in range(1, 9) if i + j >= 3),
             "1X&U35": sum(M[i, j] for i in range(9) for j in range(9) if i >= j and i + j <= 3), "X2&U35": sum(M[i, j] for i in range(9) for j in range(9) if j >= i and i + j <= 3)}
    assert all(abs(P[k] - brute[k]) < 1e-12 for k in P), (lh, la)
    # marginale din aceeași matrice + marginile Fréchet: max(0, a+b-1) ≤ comună ≤ min(a, b)
    I, J = np.indices(M.shape)
    p1x, px2, p1, p2 = M[I >= J].sum(), M[J >= I].sum(), M[I > J].sum(), M[J > I].sum()
    o15, o25, btts, u35 = M[I + J >= 2].sum(), M[I + J >= 3].sum(), M[(I > 0) & (J > 0)].sum(), M[I + J <= 3].sum()
    for k, (a, b) in {"1X&O15": (p1x, o15), "X2&O15": (px2, o15), "1&O15": (p1, o15), "2&O15": (p2, o15), "O25&BTTS": (o25, btts), "1X&U35": (p1x, u35), "X2&U35": (px2, u35)}.items():
        assert max(0, a + b - 1) - 1e-12 <= P[k] <= min(a, b) + 1e-12, (k, P[k], a, b)
    diffs.append((abs(P["O25&BTTS"] - o25 * btts), abs(P["1X&O15"] - p1x * o15)))
    assert sum(1 for _ in cc.SGP_CODES) == 7
assert max(d[0] for d in diffs) > 0.03 and max(d[1] for d in diffs) > 0.01, ("evenimentele dintr-un meci sunt corelate: probabilitatea comună nu e produsul", diffs)
# simulare Monte Carlo din aceeași matrice
M = mat(1.7, 1.0, 0.04)
rng = np.random.default_rng(1)
cells = rng.choice(81, size=400_000, p=M.ravel())
hg, ag = cells // 9, cells % 9
P = cc.sgp_probs(M)
for k, (_t, fn) in cc.SGP_DEFS.items():
    mc = float(np.mean(fn(hg, ag)))
    assert abs(mc - P[k]) < 0.004, (k, mc, P[k])
# hit pe fiecare scor = masca (consistență între probabilitate și evaluare)
for k in cc.SGP_CODES:
    for h in range(9):
        for a in range(9):
            assert cc.sgp_hit(k, h, a) == bool(cc._MASKS[k][h, a]), (k, h, a)
assert cc.sgp_hit("1X&O15", 1, 1) and not cc.sgp_hit("1X&O15", 1, 0) and not cc.sgp_hit("1X&O15", 0, 2) and cc.sgp_hit("O25&BTTS", 2, 1) and not cc.sgp_hit("O25&BTTS", 3, 0)
assert cc.sgp_text("1X&O15", "Arsenal", "Chelsea") == "Arsenal nu pierde + Peste 1.5 goluri" and cc.sgp_text("X2&U35", "A", "B") == "B nu pierde + Sub 3.5 goluri"
try:
    cc.sgp_probs(np.ones((5, 5)) / 25)
    raise AssertionError("matrice de altă mărime trebuie respinsă")
except ValueError:
    pass
assert abs(cc.sgp_probs(pd.DataFrame(M))["1&O15"] - P["1&O15"]) < 1e-15, "acceptă și DataFrame"
print("OK — probabilitatea comună = suma pe matrice (verificată independent, Monte Carlo ±0,4 pp, Fréchet); nu e produsul; hit = masca.\n")

print("=" * 70)
print("2) Reguli de alegere")
print("=" * 70)
D = "2026-11-03"


def mk(i, dc=None, goals=None, main=None, sgp=None, notable=(), res=None, t=None, comp="LEAGUE_ENG"):
    h, a = f"h{i}", f"a{i}"
    return dict(id=f"{D}|{comp}|{h}|{a}", date=D, t=t or f"{14 + i}:00", h=dict(name=h.upper()), a=dict(name=a.upper()), dc=dc,
                pick=dict(main=None if not main else dict(code=main[0], text=f"{main[0]} ({h.upper()})", p=main[1]), goals=None if not goals else dict(code=goals[0], p=goals[1])),
                sgp=sgp, notable=[dict(id=n, text=f"{n} text", p=p, base=b, lift=p / b) for n, p, b in notable], res=res, missing_result=False)


NOW = "2026-11-02 09:00"
ms = [mk(1, dc=[0.90, 0.30, 0.8], goals=("Peste 1.5", 0.88), main=("1", 0.80), sgp={"1X&O15": 0.72, "O25&BTTS": 0.40}),
      mk(2, dc=[0.40, 0.84, 0.8], goals=("Peste 2.5", 0.70), main=("2", 0.66), sgp={"X2&O15": 0.60}),
      mk(3, dc=[0.78, 0.30, 0.7], goals=("Sub 2.5", 0.66), main=("1", 0.65), sgp={"1X&U35": 0.55, "1X&O15": 0.49}),
      mk(4, dc=[0.76, 0.35, 0.7], goals=("Peste 1.5", 0.64), main=("1", 0.62), sgp={"1X&O15": 0.50}),       # goals 0.64 < 0.65; sgp exact 0.50 (intră)
      mk(5, dc=[0.74, 0.33, 0.7], goals=("Peste 2.5", 0.50), main=("1", 0.45), sgp={"1X&O15": 0.45}),       # sub toate pragurile
      mk(6, dc=None, goals=None, main=None, sgp=None, notable=[("home_by2", 0.30, 0.15)]),
      mk(7, dc=[0.20, 0.2, 0.1], notable=[("draw_goals", 0.20, 0.10)])]
b = cb.day_bets(ms, REF, now=NOW)
C = {c["key"]: c for c in b["combos"]}
assert [c["kind"] for c in b["combos"]] == ["dc2", "dc3", "goals2", "sgp", "sgp", "sgp", "weird2"], [c["key"] for c in b["combos"]]   # long4: doar 3 meciuri au pronostic ≥ 0.65
dc2, dc3 = C["dc2"], C["dc3"]
assert [(l["code"], l["p"]) for l in dc2["legs"]] == [("1X", 0.9), ("X2", 0.84)]
assert [(l["code"], l["p"]) for l in dc3["legs"]] == [("1X", 0.9), ("X2", 0.84), ("1X", 0.78)], "a patra dublă (0.76) nu intră în triplă; sub 0.75 nu intră deloc (meciul 5: 0.74)"
assert dc2["p"] == round(0.9 * 0.84, 4) and dc2["fair"] == round(1 / dc2["p"], 2) and dc2["min_odds"] == round(1.05 / dc2["p"], 2) and dc2["corr"] is False
assert all(len({l["mid"] for l in c["legs"]}) == len(c["legs"]) for c in b["combos"]), "meciuri diferite în fiecare combinație"
g2 = C["goals2"]
assert [(l["code"], l["p"]) for l in g2["legs"]] == [("Peste 1.5", 0.88), ("Peste 2.5", 0.70)], "al treilea (Sub 2.5, 0.66) nu intră în dublă; 0.64 < 0.65 nu intră"
l4s = cb.day_bets([mk(i, main=("1", p)) for i, p in enumerate((0.90, 0.80, 0.70, 0.66, 0.65, 0.64), 1)], REF, now=NOW)
l4 = next(c for c in l4s["combos"] if c["kind"] == "long4")
assert [l["p"] for l in l4["legs"]] == [0.90, 0.80, 0.70, 0.66] and l4["p"] == round(0.9 * 0.8 * 0.7 * 0.66, 4), "pronosticul cel mai probabil pe meci, ≥ 0.65, primele 4"
assert not any(c["kind"] == "long4" for c in cb.day_bets([mk(i, main=("1", p)) for i, p in enumerate((0.90, 0.80, 0.70, 0.64), 1)], REF, now=NOW)["combos"]), "sub 4 selecții ≥ 0.65: nu există long4"
sg = [c for c in b["combos"] if c["kind"] == "sgp"]
assert [c["key"] for c in sg] == [f"sgp:{D}|LEAGUE_ENG|h{i}|a{i}" for i in (1, 2, 3)], [c["key"] for c in sg]
assert [c["p"] for c in sg] == [0.72, 0.60, 0.55] and all(len(c["legs"]) == 1 and c["legs"][0]["kind"] == "sgp" and c["corr"] for c in sg), "meciul 4 (0.50) e al 4-lea: doar 3 pe zi"
assert sg[0]["legs"][0]["text"] == "H1 nu pierde + Peste 1.5 goluri" and sg[0]["p"] == sg[0]["legs"][0]["p"], "pentru «același meci» p e probabilitatea comună, nu un produs"
assert sg[2]["legs"][0]["code"] == "1X&U35", "pentru fiecare meci se alege combinația cu cea mai mare probabilitate comună"
w2 = C["weird2"]
assert [l["event"] for l in w2["legs"]] == ["home_by2", "draw_goals"] or sorted(l["event"] for l in w2["legs"]) == ["draw_goals", "home_by2"]
assert w2["p"] == round(w2["legs"][0]["p"] * w2["legs"][1]["p"], 4)
assert all(c["mode"] == "forward" and c["hit"] is None for c in b["combos"])
# fără destule selecții: nu se completează cu selecții mai slabe
b1 = cb.day_bets([mk(1, dc=[0.90, 0.3, 0.8], goals=("Peste 1.5", 0.88), main=("1", 0.80))], REF, now=NOW)
assert b1["combos"] == [], b1["combos"]
b2 = cb.day_bets([mk(1, dc=[0.90, 0.3, 0.8]), mk(2, dc=[0.4, 0.8, 0.8])], REF, now=NOW)
assert [c["kind"] for c in b2["combos"]] == ["dc2"], "doar 2 duble: dublă da, triplă nu"
# meci fără `dc` / `sgp` (payload vechi): nu cade
assert cb.day_bets([mk(1), mk(2)], REF, now=NOW)["combos"] == []
# un meci început nu intră (regula «înainte de meci»)
started = cb.day_bets([mk(1, dc=[0.9, 0.3, 0.8], t="11:00"), mk(2, dc=[0.4, 0.84, 0.8], t="12:00")], REF, now=D + " 10:00")
assert started["combos"] == [] and started["skipped_started"] == 2
print("OK — praguri, meciuri diferite, numărul de selecții, ordinea, cote corecte / minime, p comună pentru «același meci».\n")

print("=" * 70)
print("3) Rezultate")
print("=" * 70)
res = {1: dict(hg=2, ag=1), 2: dict(hg=0, ag=1), 3: dict(hg=1, ag=1), 4: dict(hg=0, ag=0), 5: dict(hg=1, ag=0), 6: dict(hg=3, ag=0), 7: dict(hg=2, ag=2)}
msr = [dict(mk(i, dc=m["dc"], goals=None if not m["pick"]["goals"] else (m["pick"]["goals"]["code"], m["pick"]["goals"]["p"]),
               main=None if not m["pick"]["main"] else (m["pick"]["main"]["code"], m["pick"]["main"]["p"]), sgp=m["sgp"], notable=[(n["id"], n["p"], n["base"]) for n in m["notable"]],
               res=res[i]), date="2026-10-30", id=m["id"].replace(D, "2026-10-30")) for i, m in enumerate(ms, 1)]
r = cb.day_bets(msr, REF, now=NOW)
assert r["mode"] == "retro" and all(c["mode"] == "retro" for c in r["combos"])
R = {c["key"]: c for c in r["combos"]}
assert [l["hit"] for l in R["dc2"]["legs"]] == [True, True] and R["dc2"]["hit"] is True, "1X pe 2-1, X2 pe 0-1"
assert [l["hit"] for l in R["dc3"]["legs"]] == [True, True, True] and R["dc3"]["hit"] is True
assert [l["hit"] for l in R["goals2"]["legs"]] == [True, False] and R["goals2"]["hit"] is False, "Peste 1.5 pe 2-1 da; Peste 2.5 pe 0-1 nu"
assert "long4" not in R
sgr = [c for c in r["combos"] if c["kind"] == "sgp"]
assert [c["hit"] for c in sgr] == [True, False, True], [(c["key"], c["legs"][0]["code"], c["hit"]) for c in sgr]
assert R["weird2"]["hit"] in (True, False)
ev = cb.evaluate({"2026-10-30": r})
assert ev["combos"]["dc2"] == dict(n=1, hit=1.0, avg_p=dc2["p"], ci=ev["combos"]["dc2"]["ci"]) and ev["combos"]["sgp"]["n"] == 3 and abs(ev["combos"]["sgp"]["hit"] - 2 / 3) < 1e-3
assert set(ev["combos"]) == set(cb.COMBO_KINDS) and ev["combos"]["goals2"]["hit"] == 0.0
# zile fără combinații / dicționare vechi fără cheia `combos`
old = {"singles": [], "odd": [], "ticket": None, "tiers": {}}
assert cb.evaluate({"2026-10-29": old})["combos"]["dc2"] is None
print("OK — hit pe selecții și pe combinații (inclusiv «același meci» cu scorul real); evaluarea pe fel de combinație; compatibil cu dicționare vechi.\n")

print("=" * 70)
print("4) Jurnal")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "proposals.jsonl"
    bets = {D: b}
    assert cb.update_proposals(path, bets, "2026-11-02 09:00") == 1
    txt = path.read_text(encoding="utf-8")
    assert cb.update_proposals(path, bets, "2026-11-02 10:00") == 0 and path.read_text(encoding="utf-8") == txt, "aceeași propunere: nimic nou"
    rec = json.loads(txt.splitlines()[0])
    assert [c["key"] for c in rec["combos"]] == [c["key"] for c in b["combos"]]
    # o combinație se schimbă (meciul 2 dispare din dc2 între timp): rând nou
    ms2 = [m for m in ms if not m["id"].endswith("|h2|a2")]
    b_late = cb.day_bets(ms2, REF, now=NOW)
    assert {c["kind"] for c in b_late["combos"]} < {c["kind"] for c in b["combos"]} or b_late["combos"] != b["combos"]
    assert cb.update_proposals(path, {D: b_late}, "2026-11-02 12:00") == 1
    props = cb.load_proposals(path)
    merged = cb.merge_proposals(props, set())[D]
    keys = [c["key"] for c in merged["combos"]]
    assert len(keys) == len(set(keys)), "o singură versiune pe cheie"
    dc2m = next(c for c in merged["combos"] if c["key"] == "dc2")
    assert [l["mid"] for l in dc2m["legs"]] == [l["mid"] for l in next(c for c in b_late["combos"] if c["key"] == "dc2")["legs"]], "cea mai recentă versiune a fiecărei combinații"
    gone = {c["key"] for c in b["combos"]} - {c["key"] for c in b_late["combos"]}
    assert gone and gone <= set(keys), "o combinație care a dispărut din ultima versiune (meciuri începute) rămâne cu ultima ei versiune"
    order = [cb.COMBO_KINDS.index(c["kind"]) for c in merged["combos"]]
    assert order == sorted(order)
    # rezolvare
    results = {m["id"]: (res[i]["hg"], res[i]["ag"]) for i, m in enumerate(ms, 1)}
    resolved = cb.resolve_proposals(props, results)[D]
    assert all(c["hit"] in (True, False) for c in resolved["combos"] if all(l["mid"] in results for l in c["legs"]))
    rd2 = next(c for c in resolved["combos"] if c["key"] == "dc2")
    assert [l["mid"].split("|")[2] for l in rd2["legs"]] == ["h1", "h3"] and [l["hit"] for l in rd2["legs"]] == [True, True] and rd2["hit"] is True, "1X pe 2-1 și 1X pe 1-1"
    part = cb.resolve_proposals(props, {ms[0]["id"]: (2, 1)})[D]
    assert next(c for c in part["combos"] if c["key"] == "dc2")["hit"] is None, "o selecție fără rezultat: combinația rămâne nerezolvată"
    # overlay: zi trecută = jurnalul; azi = combinațiile curente + cele deja jucate
    cur = cb.day_bets(ms, REF, now=NOW)
    past = cb.overlay_logged({D: dict(cur, mode="retro")}, props, results, "2026-11-10")[D]
    assert [c["key"] for c in past["combos"]] == [c["key"] for c in cb.resolve_proposals(props, results)[D]["combos"]] and past["combos_done"] == []
    today = cb.overlay_logged({D: cur}, props, {ms[0]["id"]: (2, 1), ms[1]["id"]: (0, 1)}, D)[D]
    assert [c["key"] for c in today["combos"]] == [c["key"] for c in cur["combos"]], "ziua de azi: combinațiile curente"
    # ziua de azi: ce s-a propus dimineața (dc2 = meciurile 1 și 2) s-a jucat; acum combinația curentă are alte meciuri (2 a început) -> apare la «propuse mai devreme, între timp jucate»
    p3 = Path(td) / "today.jsonl"
    cb.update_proposals(p3, {D: b}, "2026-11-02 09:00")
    cur2 = cb.day_bets(ms2, REF, now=NOW)
    t2 = cb.overlay_logged({D: cur2}, cb.load_proposals(p3), {ms[0]["id"]: (2, 1), ms[1]["id"]: (0, 1)}, D)[D]
    done = {c["key"]: c for c in t2["combos_done"]}
    assert "dc2" in done and done["dc2"]["hit"] is True and [l["mid"].split("|")[2] for l in done["dc2"]["legs"]] == ["h1", "h2"], list(done)
    assert [l["mid"].split("|")[2] for l in next(c for c in t2["combos"] if c["key"] == "dc2")["legs"]] == ["h1", "h3"], "combinația curentă rămâne cea nouă"
    assert all(c["hit"] is not None for c in t2["combos_done"])
    # fișier vechi (fără `combos`): se citește și se completează
    old_line = json.dumps(dict(day="2026-10-01", made_at="2026-10-01T09:00", singles=[], ticket=None, odd=[], tiers={}))
    p2 = Path(td) / "old.jsonl"
    p2.write_text(old_line + "\n", encoding="utf-8")
    assert cb.merge_proposals(cb.load_proposals(p2), set())["2026-10-01"]["combos"] == []
    assert cb.resolve_proposals(cb.load_proposals(p2), {})["2026-10-01"]["combos"] == []
    assert cb.update_proposals(p2, {D: b}, "2026-11-02 09:00") == 1
print("OK — jurnal: fără dubluri, ultima versiune pe cheie, combinația dispărută rămâne, rezolvare doar cu toate rezultatele, fișier vechi fără `combos`.\n")

print("=" * 70)
print("5) Pagină: `sgp` în meciuri, combinații pe zile")
print("=" * 70)
TODAY = pd.Timestamp("2026-10-21")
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
with tempfile.TemporaryDirectory() as td:
    P = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, history_dir=Path(td) / "h", now=pd.Timestamp("2026-10-21 08:00"))
    n_comb = 0
    for m in P["matches"]:
        assert set(m["sgp"]) == set(cc.SGP_CODES) and all(0 <= v <= 1 for v in m["sgp"].values())
        assert m["sgp"]["O25&BTTS"] <= min(m["ov"]["o25"], m["ov"]["btts"]) + 1e-4, "comună ≤ fiecare marginală (din aceeași matrice)"
        assert m["sgp"]["1X&O15"] <= min(m["dc"][0], m["ov"]["o15"]) + 1e-4 and m["sgp"]["X2&O15"] <= min(m["dc"][1], m["ov"]["o15"]) + 1e-4
        assert m["sgp"]["1&O15"] <= m["sgp"]["1X&O15"] + 1e-9
    for day, bb in P["bets"].items():
        assert isinstance(bb["combos"], list)
        for c in bb["combos"]:
            n_comb += 1
            assert c["kind"] in cb.COMBO_KINDS and 0 < c["p"] <= 1 and abs(c["fair"] - 1 / c["p"]) < 0.01 + 0.005 * c["fair"] and c["min_odds"] >= c["fair"]
            assert len({l["mid"] for l in c["legs"]}) == len(c["legs"])
    assert n_comb > 0, "în lumea sintetică trebuie să iasă măcar o combinație"
    json.dumps(P, allow_nan=False, default=float)
    print(f"  {n_comb} combinații în {len(P['bets'])} zile; evaluate.combos:", {k: (v and v['n']) for k, v in (P['history']['bets']['retro']['combos'].items() if P.get('history') else [])})
print("OK — `sgp` în fiecare meci (≤ marginale), combinații pe zile, JSON valid.\n")
print("TOATE TESTELE combinațiilor AU TRECUT")
