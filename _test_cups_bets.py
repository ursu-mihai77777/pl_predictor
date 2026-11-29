"""Teste pentru cups_bets.py: reguli de alegere, forward/retro, rezultate, jurnalul propunerilor."""
import tempfile
from pathlib import Path

import pandas as pd

import cups_bets as cb
import cups_picks as cpk

REF = {"league": {"picks": {"main_1_2": dict(n=7378, hit=0.65, avg_prob=0.67), "main_double": dict(n=6339, hit=0.745, avg_prob=0.747),
                            "safer_double": dict(n=7378, hit=0.857, avg_prob=0.87), "Peste 2.5": dict(n=1802, hit=0.654, avg_prob=0.649)}}}


def mk(day, t, hid, aid, main=None, goals=None, notable=(), res=None, comp="LEAGUE_ENG", missing=False):
    return dict(id=f"{day}|{comp}|{hid}|{aid}", date=day, t=t, h=dict(name=hid.upper()), a=dict(name=aid.upper()),
                pick=dict(main=None if not main else dict(code=main[0], text=f"{main[0]} ({hid.upper()})", p=main[1]), goals=None if not goals else dict(code=goals[0], p=goals[1])),
                notable=[dict(id=i, text=f"{i} text", p=p, base=b, lift=p / b) for i, p, b in notable], res=res, missing_result=missing)


print("=" * 70)
print("1) Reguli: un pronostic per meci (cel mai probabil), prag 60%, top 5 pe zi, bilet din cele ≥70%, câte 1 eveniment ciudat per meci")
print("=" * 70)
d = "2026-11-02"
ms = [mk(d, "15:00", "a1", "b1", main=("1", 0.80)), mk(d, "16:00", "a2", "b2", main=("1X", 0.78), goals=("Peste 2.5", 0.82)),
      mk(d, "17:00", "a3", "b3", main=("2", 0.72)), mk(d, "18:00", "a4", "b4", main=("1", 0.66)), mk(d, "19:00", "a5", "b5", main=("X2", 0.64)),
      mk(d, "20:00", "a6", "b6", main=("1", 0.61)), mk(d, "20:30", "a7", "b7", main=("1", 0.55)),                       # 55% < 60%: nu intră
      mk(d, "21:00", "a8", "b8", notable=[("home_by2", 0.30, 0.15), ("over_3.5", 0.25, 0.24)])]
b = cb.day_bets(ms, REF, now="2026-11-01 09:00")
assert b["mode"] == "forward" and len(b["singles"]) == 5, [t["code"] for t in b["singles"]]
assert [t["p"] for t in b["singles"]] == sorted((t["p"] for t in b["singles"]), reverse=True) and b["singles"][0]["p"] == 0.82 and b["singles"][0]["code"] == "Peste 2.5"
assert all(t["p"] >= cb.SINGLE_MIN_P for t in b["singles"]) and not any(t["home"] == "A7" for t in b["singles"])
tk = b["ticket"]
assert len(tk["legs"]) == 3 and tk["p"] == round(0.82 * 0.80 * 0.72, 4) and tk["fair"] == round(1 / tk["p"], 2), tk
assert len({l["mid"] for l in tk["legs"]}) == 3
assert tk["min_odds"] == round(1.05 / tk["p"], 2)
s0 = b["singles"][1]
assert s0["fair"] == round(1 / 0.80, 2) and s0["min_odds"] == round(1.05 / 0.80, 2) and s0["value_ok"] and s0["rel"] == dict(n=7378, hit=0.65)
assert b["singles"][0]["rel"] == dict(n=1802, hit=0.654)
assert [t["event"] for t in b["odd"]] == ["home_by2"] and b["odd"][0]["base"] == 0.15           # over_3.5 are lift ~1.04, home_by2 lift 2.0 (dar doar un meci cu evenimente)
assert not b["odd"][0]["value_ok"]                                                                  # p < 35%: nu pretind «valoare» pe un eveniment rar
one = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.9)), mk(d, "16:00", "c", "d", main=("1", 0.65))], REF, now="2026-11-01 09:00")
assert one["ticket"] is None and len(one["singles"]) == 2          # doar o selecție ≥70%: nu propun bilet
only = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.9))], REF, now="2026-11-01 09:00")
assert only["ticket"] is None and len(only["singles"]) == 1
assert cb.day_bets([], REF)["singles"] == []
print("OK\n")

print("=" * 70)
print("2) Meci început (aceeași zi, sub marjă) nu e propus; meci fără rezultat din trecut nu e propus; jucat -> retro cu rezultat")
print("=" * 70)
today = "2026-11-02"
ms = [mk(today, "11:00", "x1", "y1", main=("1", 0.9)), mk(today, "21:00", "x2", "y2", main=("1", 0.8)), mk("2026-11-02", None, "x3", "y3", main=("1", 0.7)),
      mk("2026-11-02", "12:00", "x4", "y4", main=("1", 0.9), missing=True)]
b = cb.day_bets(ms, REF, now="2026-11-02 09:00")
assert [t["home"] for t in b["singles"]] == ["X2"] and b["skipped_started"] == 2, b                 # x1 începe în <3h, x3 fără oră în aceeași zi
played = [mk("2026-10-30", "18:00", "p1", "q1", main=("1", 0.75), res=dict(hg=2, ag=0, r="H")),
          mk("2026-10-30", "20:00", "p2", "q2", main=("2", 0.70), res=dict(hg=1, ag=1, r="D"), notable=[("draw_goals", 0.30, 0.12)]),
          mk("2026-10-30", "20:00", "p3", "q3", main=("1X", 0.72), res=dict(hg=0, ag=1, r="A"))]
r = cb.day_bets(played, REF, now="2026-11-02 09:00")
assert r["mode"] == "retro" and [t["hit"] for t in r["singles"]] == [True, False, False] and all(t["mode"] == "retro" for t in r["singles"])
assert r["ticket"]["hit"] is False and r["ticket"]["mode"] == "retro" and [l["hit"] for l in r["ticket"]["legs"]] == [True, False, False]
assert r["odd"][0]["event"] == "draw_goals" and r["odd"][0]["hit"] is True                          # 1-1 = egal cu goluri
ev = cb.evaluate({"2026-10-30": r})
assert ev["singles"]["n"] == 3 and ev["singles"]["hit"] == round(1 / 3, 4) and ev["ticket"]["n"] == 1 and ev["odd"]["hit"] == 1.0
print("OK\n")

print("=" * 70)
print("3) Jurnalul propunerilor: se adaugă doar ce e nou, rândurile vechi rămân, rezultatele se leagă după meci")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "proposals.jsonl"
    day = {"2026-11-03": cb.day_bets([mk("2026-11-03", "20:00", "m1", "n1", main=("1", 0.8)), mk("2026-11-03", "21:00", "m2", "n2", main=("2", 0.75), notable=[("home_by2", 0.3, 0.15)])],
                                     REF, now="2026-11-02 09:00")}
    assert cb.update_proposals(path, day, "2026-11-02 09:00") == 1
    before = path.read_text(encoding="utf-8")
    assert cb.update_proposals(path, day, "2026-11-02 10:00") == 0 and path.read_text(encoding="utf-8") == before            # aceeași propunere: nimic nou
    day2 = {"2026-11-03": cb.day_bets([mk("2026-11-03", "20:00", "m1", "n1", main=("1", 0.8)), mk("2026-11-03", "21:00", "m2", "n2", main=("2", 0.85))],
                                      REF, now="2026-11-02 12:00")}
    assert cb.update_proposals(path, day2, "2026-11-02 12:00") == 1 and path.read_text(encoding="utf-8").startswith(before)
    path.write_text(path.read_text(encoding="utf-8") + "linie stricată\n", encoding="utf-8")                                    # o linie coruptă nu oprește citirea
    props = cb.load_proposals(path)
    assert len(props) == 2
    res = {"2026-11-03|LEAGUE_ENG|m1|n1": (2, 1), "2026-11-03|LEAGUE_ENG|m2|n2": (0, 1)}
    out = cb.resolve_proposals(props, res)["2026-11-03"]                                                                         # se folosește ultima propunere (cu 85%)
    assert [t["p"] for t in out["singles"]] == [0.85, 0.8] and [t["hit"] for t in out["singles"]] == [True, True] and out["ticket"]["hit"] is True
    part = cb.resolve_proposals(props, {"2026-11-03|LEAGUE_ENG|m1|n1": (2, 1)})["2026-11-03"]
    assert part["ticket"]["hit"] is None and cb.evaluate({"2026-11-03": part})["singles"]["n"] == 1                                     # lipsă rezultat: nu se numără
    mixed = cb.day_bets([mk("2026-11-02", "21:00", "u1", "v1", main=("1", 0.8)), mk("2026-11-02", "15:00", "u2", "v2", main=("1", 0.8), res=dict(hg=1, ag=0, r="H"))],
                        REF, now="2026-11-02 08:00")
    path2 = Path(td) / "p2.jsonl"
    cb.update_proposals(path2, {"2026-11-02": mixed}, "2026-11-02 08:00")
    logged = cb.load_proposals(path2)[0]
    assert [t["home"] for t in logged["singles"]] == ["U1"], "în jurnal intră doar selecțiile forward, nu cele deja jucate"
print("OK\n")
print("=" * 70)
print("4) O rulare mai târziu în aceeași zi nu șterge selecțiile deja jucate; fila de pariuri arată ce s-a propus de fapt")
print("=" * 70)
D = "2026-11-03"
def day_ms(res=None):
    r = res or {}
    return [mk(D, "15:00", "m1", "n1", main=("1", 0.85), res=r.get("m1")), mk(D, "18:00", "m2", "n2", main=("1", 0.80), res=r.get("m2")), mk(D, "21:00", "m3", "n3", main=("1", 0.75), res=r.get("m3"))]
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "pr.jsonl"
    A = cb.day_bets(day_ms(), REF, now="2026-11-02 09:00")
    assert len(A["singles"]) == 3 and len(A["ticket"]["legs"]) == 3 and A["mode"] == "forward"
    assert cb.update_proposals(path, {D: A}, "2026-11-02 09:00") == 1
    B = cb.day_bets(day_ms(), REF, now="2026-11-03 16:30")                      # m1 și m2 încep în < 3h: ies din propuneri
    assert [t["home"] for t in B["singles"]] == ["M3"] and B["skipped_started"] == 2 and B["ticket"] is None
    assert cb.update_proposals(path, {D: B}, "2026-11-03 16:30") == 1
    props = cb.load_proposals(path)
    mids = {k: f"{D}|LEAGUE_ENG|{k}|n{k[1]}" for k in ("m1", "m2", "m3")}
    r1 = cb.resolve_proposals(props, {mids["m1"]: (2, 0), mids["m2"]: (0, 1)})[D]                # m3 încă nejucat
    assert sorted(t["home"] for t in r1["singles"]) == ["M1", "M2", "M3"], "m1 și m2 au fost propuse înainte de meci și rămân în evaluare"
    assert {t["home"]: t["hit"] for t in r1["singles"]} == {"M1": True, "M2": False, "M3": None}
    assert r1["ticket"] is None, "biletul din prima rulare are încă un meci nejucat: nu e evaluat"
    ev1 = cb.evaluate({D: r1})
    assert ev1["singles"]["n"] == 2 and ev1["singles"]["hit"] == 0.5                                # doar cele cu rezultat
    r2 = cb.resolve_proposals(props, {mids["m1"]: (2, 0), mids["m2"]: (0, 1), mids["m3"]: (3, 0)})[D]
    assert r2["ticket"] is not None and r2["ticket"]["hit"] is False and len(r2["ticket"]["legs"]) == 3           # toate meciurile jucate: biletul inițial intră în evaluare
    assert cb.evaluate({D: r2})["singles"]["n"] == 3 and cb.evaluate({D: r2})["ticket"]["n"] == 1
    # un meci nejucat scos din clasament la rularea a doua NU se păstrează
    C = cb.day_bets([mk(D, "20:00", "m3", "n3", main=("1", 0.75)), mk(D, "21:00", "m4", "n4", main=("1", 0.9))], REF, now="2026-11-03 10:00")
    path3 = Path(td) / "pr3.jsonl"
    cb.update_proposals(path3, {D: A}, "2026-11-02 09:00"); cb.update_proposals(path3, {D: C}, "2026-11-03 10:00")
    r3 = cb.resolve_proposals(cb.load_proposals(path3), {})[D]
    assert sorted(t["home"] for t in r3["singles"]) == ["M3", "M4"], [t["home"] for t in r3["singles"]]
    # afișare: ziua trecută = propunerea din jurnal; ziua de azi = ce e acum + selecțiile deja jucate
    res = {mids["m1"]: (2, 0), mids["m2"]: (0, 1)}
    shown_today = cb.overlay_logged({D: B}, props, res, today=D)[D]
    assert [t["home"] for t in shown_today["singles"]] == ["M1", "M2", "M3"] and [t["hit"] for t in shown_today["singles"]] == [True, False, None]
    assert shown_today["mode"] == "forward"
    past = cb.day_bets(day_ms(dict(m1=dict(hg=2, ag=0, r="H"), m2=dict(hg=0, ag=1, r="A"), m3=dict(hg=3, ag=0, r="H"))), REF, now="2026-11-05 09:00")
    assert past["mode"] == "retro"
    shown_past = cb.overlay_logged({D: past}, props, {**res, mids["m3"]: (3, 0)}, today="2026-11-05")[D]
    assert shown_past["mode"] == "forward" and all(t["mode"] == "forward" for t in shown_past["singles"]) and shown_past["ticket"]["hit"] is False
    assert cb.overlay_logged({D: past}, [], {}, today="2026-11-05")[D]["mode"] == "retro", "fără jurnal rămâne reconstrucția, etichetată ca atare"
print("OK\n")

print("=" * 70)
print("5) Cele 3 propuneri ale zilei: sigur (cea mai probabilă, ≥70%), mediu (bilet de 2 din alte meciuri, ≥60%), riscant (cel mai neobișnuit eveniment)")
print("=" * 70)
d = "2026-11-02"
ms = [mk(d, "15:00", "a1", "b1", main=("1", 0.80)), mk(d, "16:00", "a2", "b2", main=("1X", 0.78), goals=("Peste 2.5", 0.82)),
      mk(d, "17:00", "a3", "b3", main=("2", 0.72)), mk(d, "18:00", "a4", "b4", main=("1", 0.66)),
      mk(d, "21:00", "a8", "b8", notable=[("home_by2", 0.30, 0.15)])]
T = cb.day_bets(ms, REF, now="2026-11-01 09:00")["tiers"]
assert set(T) == {"safe", "medium", "risky"}
sf, md, rk = T["safe"], T["medium"], T["risky"]
assert [l["home"] for l in sf["legs"]] == ["A2"] and sf["legs"][0]["code"] == "Peste 2.5" and sf["p"] == 0.82 and sf["fair"] == round(1 / 0.82, 2) and sf["mode"] == "forward"
assert [l["home"] for l in md["legs"]] == ["A1", "A3"], "mediu = următoarele două ca probabilitate, din ALTE meciuri decât «sigur»"
assert md["p"] == round(0.80 * 0.72, 4) and md["min_odds"] == round(1.05 / md["p"], 2)
assert [l["home"] for l in rk["legs"]] == ["A8"] and rk["legs"][0]["kind"] == "odd" and rk["p"] == 0.30
assert sf["p"] > md["p"] > rk["p"], "cele trei niveluri sunt ordonate după probabilitate (sigur > mediu > riscant)"
assert not ({l["mid"] for l in sf["legs"]} & {l["mid"] for l in md["legs"]}), "«sigur» și «mediu» nu folosesc același meci"
# sub pragurile fixe: nivelul lipsește, nu se completează cu altceva
weak = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.69)), mk(d, "16:00", "c", "d", main=("1", 0.65))], REF, now="2026-11-01 09:00")["tiers"]
assert weak["safe"] is None and [l["home"] for l in weak["medium"]["legs"]] == ["A", "C"] and weak["risky"] is None
few = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.90)), mk(d, "16:00", "c", "d", main=("1", 0.65))], REF, now="2026-11-01 09:00")["tiers"]
assert few["safe"] is not None and few["medium"] is None, "după ce «sigur» ia un meci, mai e unul singur ≥60%: nu e bilet de 2"
assert cb.day_bets([], REF)["tiers"] == {"safe": None, "medium": None, "risky": None}
# riscant: se preferă un meci neluat; dacă nu există, se folosește cel mai bun eveniment oricum
same = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.9), notable=[("home_by2", 0.30, 0.15)])], REF, now="2026-11-01 09:00")["tiers"]
assert same["risky"]["legs"][0]["mid"] == same["safe"]["legs"][0]["mid"]
two = cb.day_bets([mk(d, "15:00", "a", "b", main=("1", 0.9), notable=[("home_by2", 0.40, 0.15)]), mk(d, "16:00", "c", "d", notable=[("draw_goals", 0.20, 0.12)])],
                  REF, now="2026-11-01 09:00")["tiers"]
assert two["risky"]["legs"][0]["home"] == "C", "evenimentul din alt meci decât «sigur» e preferat"
# rezultate: nivelul iese doar dacă ies TOATE selecțiile lui
ps = [mk("2026-11-03", "15:00", "a1", "b1", main=("1", 0.80), res=dict(hg=2, ag=0, r="H")), mk("2026-11-03", "16:00", "a2", "b2", main=("1", 0.78), res=dict(hg=1, ag=0, r="H")),
      mk("2026-11-03", "17:00", "a3", "b3", main=("2", 0.72), res=dict(hg=0, ag=0, r="D")),
      mk("2026-11-03", "18:00", "a8", "b8", notable=[("draw_goals", 0.30, 0.12)], res=dict(hg=2, ag=2, r="D"))]
R = cb.day_bets(ps, REF, now="2026-11-10 09:00")
rt = R["tiers"]
assert R["mode"] == "retro" and rt["safe"]["mode"] == "retro"
assert [l["hit"] for l in rt["medium"]["legs"]] == [True, False] and rt["medium"]["hit"] is False and rt["safe"]["hit"] is True and rt["risky"]["hit"] is True
ev = cb.evaluate({"2026-11-03": R})                                  # 3 nov. 2026 = marți -> săptămâna începe luni 2 nov.
assert ev["tiers"]["safe"]["n"] == 1 and ev["tiers"]["safe"]["hit"] == 1.0 and ev["tiers"]["medium"]["hit"] == 0.0 and ev["tiers"]["risky"]["hit"] == 1.0
assert cb.week_start("2026-11-03") == "2026-11-02" and cb.week_start("2026-11-08") == "2026-11-02" and cb.week_start("2026-11-09") == "2026-11-09"
wk = ev["weekly"]
assert len(wk) == 1 and wk[0]["w"] == "2026-11-02"
assert wk[0]["tiers"]["medium"] == dict(n=1, hits=0, p=rt["medium"]["p"]), wk[0]["tiers"]["medium"]
assert wk[0]["tiers"]["safe"]["hits"] == 1 and wk[0]["singles"]["n"] == len([t for t in R["singles"] if t.get("hit") is not None])
two_weeks = cb.evaluate({"2026-11-03": R, "2026-11-10": R})
assert [w["w"] for w in two_weeks["weekly"]] == ["2026-11-02", "2026-11-09"] and two_weeks["tiers"]["safe"]["n"] == 2
print("OK\n")

print("=" * 70)
print("6) Nivelurile în jurnalul propunerilor: doar forward, ultima versiune a fiecărui nivel, rezultat = toate selecțiile; ziua de azi păstrează nivelul deja jucat")
print("=" * 70)
D = "2026-11-03"
def tms(res=None):
    r = res or {}
    return [mk(D, "15:00", "m1", "n1", main=("1", 0.90), res=r.get("m1")), mk(D, "18:00", "m2", "n2", main=("1", 0.85), res=r.get("m2")),
            mk(D, "21:00", "m3", "n3", main=("1", 0.75), res=r.get("m3")), mk(D, "21:00", "m4", "n4", main=("1", 0.70), res=r.get("m4")),
            mk(D, "21:00", "m5", "n5", notable=[("home_by2", 0.30, 0.15)], res=r.get("m5"))]
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "pt.jsonl"
    A = cb.day_bets(tms(), REF, now="2026-11-02 09:00")
    assert A["tiers"]["safe"]["legs"][0]["home"] == "M1" and [l["home"] for l in A["tiers"]["medium"]["legs"]] == ["M2", "M3"]
    assert cb.update_proposals(path, {D: A}, "2026-11-02 09:00") == 1
    assert cb.update_proposals(path, {D: A}, "2026-11-02 09:30") == 0, "aceleași niveluri: nimic nou"
    B = cb.day_bets(tms(), REF, now="2026-11-03 16:00")                    # m1 (15:00) și m2 (18:00) sunt prea aproape de start: «sigur» devine m3, «mediu» are doar m4
    assert B["tiers"]["safe"]["legs"][0]["home"] == "M3" and B["tiers"]["medium"] is None
    assert cb.update_proposals(path, {D: B}, "2026-11-03 16:00") == 1
    props = cb.load_proposals(path)
    assert all(set(r["tiers"]) <= set(cb.TIERS) and all(tr["mode"] == "forward" for tr in r["tiers"].values()) for r in props)
    mids = {k: f"{D}|LEAGUE_ENG|{k}|n{k[1]}" for k in ("m1", "m2", "m3", "m4", "m5")}
    merged = cb.merge_proposals(props, set())[D]["tiers"]
    assert merged["safe"]["legs"][0]["home"] == "M3", "ultima versiune a nivelului «sigur»"
    assert [l["home"] for l in merged["medium"]["legs"]] == ["M2", "M3"], "«mediu» lipsește din versiunea nouă: rămâne ultima care îl avea"
    res = {mids["m1"]: (2, 0), mids["m2"]: (0, 1), mids["m3"]: (1, 0), mids["m4"]: (2, 2), mids["m5"]: (3, 0)}
    r1 = cb.resolve_proposals(props, res)[D]["tiers"]
    assert r1["safe"]["hit"] is True and r1["medium"]["hit"] is False and r1["risky"]["hit"] is True
    r_part = cb.resolve_proposals(props, {mids["m3"]: (1, 0)})[D]["tiers"]
    assert r_part["safe"]["hit"] is True and r_part["medium"]["hit"] is None, "un meci fără rezultat: nivelul rămâne neevaluat"
    ev = cb.evaluate({D: cb.resolve_proposals(props, res)[D]})
    assert ev["tiers"]["safe"]["n"] == 1 and ev["tiers"]["medium"]["n"] == 1 and ev["weekly"][0]["w"] == "2026-11-02"
    shown = cb.overlay_logged({D: B}, props, res, today=D)[D]
    assert shown["tiers"]["safe"]["legs"][0]["home"] == "M3"
    assert [t["tier"] for t in shown["tiers_done"]] == ["medium"] and shown["tiers_done"][0]["hit"] is False, shown["tiers_done"]     # «mediu» propus dimineața (M2+M3), încheiat; azi nu mai e propus altul
    past = cb.day_bets(tms(dict(m1=dict(hg=2, ag=0, r="H"), m2=dict(hg=0, ag=1, r="A"), m3=dict(hg=1, ag=0, r="H"), m4=dict(hg=2, ag=2, r="D"), m5=dict(hg=3, ag=0, r="H"))),
                       REF, now="2026-11-09 09:00")
    sp = cb.overlay_logged({D: past}, props, res, today="2026-11-09")[D]
    assert sp["mode"] == "forward" and sp["tiers"]["safe"]["legs"][0]["home"] == "M3" and sp["tiers"]["safe"]["mode"] == "forward", "zi trecută: ce s-a propus de fapt, nu reconstrucția"
    # jurnal vechi, fără nivele: nu cade nimic
    old = Path(td) / "old.jsonl"
    old.write_text('{"day": "%s", "made_at": "2026-11-02T09:00", "singles": [], "ticket": null, "odd": []}\n' % D, encoding="utf-8")
    assert cb.merge_proposals(cb.load_proposals(old), set())[D]["tiers"] == {}
print("OK\n")
print("TOATE TESTELE cups_bets AU TRECUT.")
