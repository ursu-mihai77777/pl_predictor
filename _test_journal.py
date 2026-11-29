"""
Test jurnal CLV (cups_bets.clv_stats / clv_verdict) și exportul public al istoricului (cups_history.export_public / export_csv_text). Fără rețea.
  * CLV: valori calculate de mână (medie, abatere standard cu ddof=1, interval 95%, profit realizat, profit așteptat), intrări invalide ignorate,
    verdicte few/pos/neg/unclear, «câte pariuri îmi trebuie»;
  * export: doar predicții «forward» (reconstituirile nu apar), ultima actualizare dinainte de meci, prima oră + numărul de actualizări,
    meci în așteptare = rezultat și «a ieșit» goale, meci jucat = rezultat și indicatori corecți, CSV cu ghilimele pentru virgulă, fără rânduri pentru registru gol.
"""
import io
import math

import numpy as np
import pandas as pd

import cups_bets as cb
import cups_history as ch

# ---------------- CLV ----------------
E = [dict(p=0.5, taken=2.10, closing=2.00, hit=True),
     dict(p=0.4, taken=1.80, closing=1.90, hit=False),
     dict(p=0.6, taken=3.00, closing=None, hit=None),
     dict(p=0.7, taken=1.00, closing=1.50, hit=True),            # cotă ≤ 1: ignorată
     dict(p=0.7, taken=None, closing=1.50, hit=True)]            # fără cota luată: ignorată
st = cb.clv_stats(E)
a, b = 2.10 / 2.00 - 1, 1.80 / 1.90 - 1
m = (a + b) / 2
sd = abs(a - b) / math.sqrt(2)                                    # ddof=1 pentru două valori
se = sd / math.sqrt(2)
assert (st["n_taken"], st["n_clv"], st["n_resolved"], st["hits"]) == (3, 2, 2, 1), st
assert abs(st["clv"]["mean"] - m) < 1e-12 and abs(st["clv"]["sd"] - sd) < 1e-12 and abs(st["clv"]["se"] - se) < 1e-12
assert abs(st["clv"]["ci"][0] - (m - 1.96 * se)) < 1e-12 and abs(st["clv"]["ci"][1] - (m + 1.96 * se)) < 1e-12
assert abs(st["clv_pos"] - 0.5) < 1e-12
assert abs(st["roi"]["mean"] - ((2.10 - 1) + (-1)) / 2) < 1e-12                                           # (1.10 − 1) / 2
assert abs(st["exp_roi"] - ((0.5 * 2.10 - 1) + (0.4 * 1.80 - 1) + (0.6 * 3.00 - 1)) / 3) < 1e-12
assert st["verdict"] == "few" and cb.clv_verdict(st) == "few"
assert st["need_n"] == math.ceil((1.96 * sd / cb.CLV_HALF_WIDTH) ** 2)
# gol
e0 = cb.clv_stats([])
assert e0["n_taken"] == 0 and e0["clv"] is None and e0["roi"] is None and e0["exp_roi"] is None and e0["verdict"] == "few" and e0["need_n"] is None
one = cb.clv_stats([E[0]])
assert one["clv"]["ci"] is None and one["verdict"] == "few"
# verdicte cu destule pariuri
rng = np.random.default_rng(1)
def mk(mean_clv, n=80, noise=0.04):
    out = []
    for i in range(n):
        c = mean_clv + rng.normal(0, noise)
        taken = 1.6 + (i % 7) * 0.25
        out.append(dict(p=0.5, taken=taken, closing=taken / (1 + c), hit=bool(i % 2)))
    return out
assert cb.clv_stats(mk(+0.05))["verdict"] == "pos"
assert cb.clv_stats(mk(-0.05))["verdict"] == "neg"
assert cb.clv_stats(mk(0.0, noise=0.08))["verdict"] == "unclear"
assert cb.clv_stats(mk(+0.05, n=cb.CLV_MIN_N - 1))["verdict"] == "few"
assert cb.clv_stats(mk(+0.05, n=cb.CLV_MIN_N))["verdict"] == "pos"
u = cb.clv_stats(mk(0.0, noise=0.08))
assert u["need_n"] == math.ceil((1.96 * u["clv"]["sd"] / cb.CLV_HALF_WIDTH) ** 2) and u["need_n"] > u["n_clv"]
print("CLV ok")

# ---------------- export public ----------------
def row(mid, date, t, home, away, kind, made, ph, pd_, pa, o25, btts, pick="1", pickp=0.7, score="2-1"):
    d, comp, hid, aid = mid.split("|")
    return dict(mid=mid, date=date, t=t, comp=comp, hid=hid, aid=aid, home=home, away=away, made_at=made, kind=kind, cal=0, p_h=ph, p_d=pd_, p_a=pa,
                r_h=ph, r_d=pd_, r_a=pa, o15=0.8, o25=o25, o35=0.3, btts=btts, r_o25=o25, r_btts=btts, pred="H", score=score,
                pick_main=pick, pick_main_p=pickp, pick_goals="Peste 1.5", pick_goals_p=0.8)
L = pd.DataFrame([
    row("2026-11-05|EL|X:a|X:b", "2026-11-05", "21:00", "Alfa, FC", "Beta", "forward", "2026-11-03T10:00", 0.50, 0.25, 0.25, 0.60, 0.55),
    row("2026-11-05|EL|X:a|X:b", "2026-11-05", "21:00", "Alfa, FC", "Beta", "forward", "2026-11-04T09:00", 0.55, 0.25, 0.20, 0.62, 0.52),
    row("2026-11-06|EL|X:c|X:d", "2026-11-06", "18:45", "Gamma", "Delta", "forward", "2026-11-04T09:00", 0.20, 0.30, 0.50, 0.40, 0.45, pick="2", pickp=0.5, score="0-1"),
    row("2026-10-20|EL|X:e|X:f", "2026-10-20", "21:00", "Epsilon", "Zeta", "retro", "2026-11-04T09:00", 0.40, 0.30, 0.30, 0.50, 0.50),
], columns=ch.LEDGER_COLUMNS)
R = pd.DataFrame(dict(Date=["2026-11-05", "2026-10-20"], HomeId=["X:a", "X:e"], AwayId=["X:b", "X:f"], FTHG=[2, 0], FTAG=[1, 0]))
ev = ch.resolve(L, R)
X = ch.export_public(L, ev)
assert X["cols"] == ch.EXPORT_COLUMNS and len(X["rows"]) == 2, X["rows"]                                    # retro nu apare
r1, r2 = (dict(zip(X["cols"], r)) for r in X["rows"])
assert r1["home"] == "Alfa, FC" and r1["n_updates"] == 2 and r1["first_made_at_utc"] == "2026-11-03T10:00" and r1["made_at_utc"] == "2026-11-04T09:00"
assert (r1["p_home"], r1["p_draw"], r1["p_away"]) == (0.55, 0.25, 0.2) and r1["pick_1x2"] == "1" and r1["pred_score"] == "2-1"
assert (r1["home_goals"], r1["away_goals"], r1["result_1x2"]) == (2, 1, "1")
assert r1["hit_1x2"] == 1 and r1["hit_over25"] == 1 and r1["hit_btts"] == 1 and r1["hit_main"] == 1                # 2-1: peste 2.5 da (3 goluri), ambele marchează da
assert r2["home"] == "Gamma" and r2["n_updates"] == 1 and r2["pick_1x2"] == "2"
assert all(r2[k] is None for k in ("home_goals", "away_goals", "result_1x2", "hit_1x2", "hit_over25", "hit_btts", "hit_main")), r2
txt = ch.export_csv_text(X)
assert txt.startswith(",".join(ch.EXPORT_COLUMNS) + "\n") and '"Alfa, FC"' in txt, txt[:300]                    # ghilimele pentru virgulă
back = pd.read_csv(io.StringIO(txt))
assert len(back) == 2 and back.loc[0, "home"] == "Alfa, FC" and pd.isna(back.loc[1, "result_1x2"]) and str(back.loc[0, "result_1x2"]) in ("1", "1.0")
# registru gol / doar retro -> fără rânduri
assert ch.export_public(L.iloc[0:0], ev.iloc[0:0])["rows"] == []
only_retro = L[L["kind"] == "retro"]
assert ch.export_public(only_retro, ch.resolve(only_retro, R))["rows"] == []
# build_history include exportul
h = ch.build_history(L, R, {}, {})
assert h["export"]["cols"] == ch.EXPORT_COLUMNS and len(h["export"]["rows"]) == 2
print("export ok")
print("TOATE TESTELE jurnal CLV + export AU TRECUT")
