"""Test cap-coadă al istoricului pe date sintetice: trei «zile» de rulare cu același folder de istoric.
Rularea 1 (13.10): meciurile din 14.10 / 21.10 / 28.10 sunt viitoare -> «forward». Rularea 2 (20.10): rezultatele din 14.10 au apărut -> se evaluează.
Rularea 3 (21.10 seara, DUPĂ începutul meciurilor): nu mai are voie să scrie «forward» pentru ele."""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_history as ch
import cups_inference as ci
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]


def world(known_until, seed=11):
    rng = np.random.default_rng(seed)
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
                hg = int(rng.poisson(np.exp(0.4 + 0.5 * (strength[i] - strength[j]))))
                ag = int(rng.poisson(np.exp(0.2 - 0.5 * (strength[i] - strength[j]))))
                played = when < pd.Timestamp(known_until)
                recs.append(dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG",
                                 Home=ids[i], Away=ids[j], HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan,
                                 Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played))
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg


def run(hd, today, known_until, now):
    M, reg = world(known_until)
    eng = ci.CupEngine(M, reg, today=pd.Timestamp(today))
    return cs.build_payload(eng, today=today, days_back=14, days_ahead=15, summary={}, history_dir=hd, now=now), M


print("=" * 70)
print("Istoric cap-coadă: forward ≠ retro, rânduri vechi nemodificate, evaluare pe rezultate reale, regula anti-scurgere, propuneri evaluate")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    hd = Path(td) / "history"
    # rularea 1: 13.10 dimineața; rezultate cunoscute până la 14.10 (exclusiv): rundele din 30.09 și 07.10 sunt jucate
    p1, M1 = run(hd, "2026-10-13", "2026-10-14", "2026-10-13 09:00")
    led1 = ch.load_ledger(hd / "ledger.csv")
    fwd1 = led1[led1["kind"] == "forward"]
    assert len(fwd1) > 0 and set(fwd1["date"]) == {"2026-10-14", "2026-10-21", "2026-10-28"}, sorted(set(fwd1["date"]))
    assert (led1["kind"] == "retro").sum() > 0 and set(led1.loc[led1["kind"] == "retro", "date"]) <= {"2026-09-30", "2026-10-07", "2026-09-23"}
    assert p1["history"]["forward"]["n"] == 0 and p1["history"]["ledger"]["forward_pending"] == len(fwd1)         # încă nimic de evaluat
    assert p1["history"]["retro"]["n"] == int((led1["kind"] == "retro").sum())
    raw1 = (hd / "ledger.csv").read_text(encoding="utf-8")
    assert p1["bets"]["2026-10-14"]["mode"] == "forward" and p1["bets"]["2026-10-07"]["mode"] == "retro"
    prop1 = (hd / "proposals.jsonl").read_text(encoding="utf-8")
    assert len(prop1.splitlines()) >= 1

    # rularea 2: 20.10; rezultatele din 14.10 au apărut (cunoscute până la 15.10)
    p2, M2 = run(hd, "2026-10-20", "2026-10-15", "2026-10-20 10:00")
    assert (hd / "ledger.csv").read_text(encoding="utf-8").startswith(raw1), "rândurile vechi trebuie să rămână neatinse"
    assert (hd / "proposals.jsonl").read_text(encoding="utf-8").startswith(prop1)
    h2 = p2["history"]
    n14 = int((fwd1["date"] == "2026-10-14").sum())
    assert h2["forward"]["n"] == n14 and h2["ledger"]["forward_resolved"] == n14, (h2["forward"]["n"], n14)
    # cifrele forward = recalculate de mână din rândurile scrise la 13.10 și rezultatele reale
    res = M2[M2["Played"] & (M2["Date"] == "2026-10-14")]
    exp_hit, exp_n = 0, 0
    for r in fwd1[fwd1["date"] == "2026-10-14"].itertuples(index=False):
        m = res[(res["HomeId"] == r.hid) & (res["AwayId"] == r.aid)]
        assert len(m) == 1
        out = "H" if m.iloc[0]["FTHG"] > m.iloc[0]["FTAG"] else ("A" if m.iloc[0]["FTHG"] < m.iloc[0]["FTAG"] else "D")
        exp_hit += (np.array(["H", "D", "A"])[int(np.argmax([r.p_h, r.p_d, r.p_a]))] == out)
        exp_n += 1
    assert h2["forward"]["x12"]["n"] == exp_n and abs(h2["forward"]["x12"]["hit"] - exp_hit / exp_n) < 1e-3, (h2["forward"]["x12"], exp_hit, exp_n)
    assert h2["daily_forward"][0]["d"] == "2026-10-14" and h2["daily_forward"][0]["n"] == exp_n
    # propunerile din 14.10 (făcute la 13.10) sunt evaluate din rezultate reale
    bf = h2["bets"]["forward"]
    assert bf["singles"] is None or bf["singles"]["n"] <= 5
    fl = ch.load_ledger(hd / "ledger.csv")
    assert (fl[fl["date"] == "2026-10-21"]["kind"] == "forward").all() and fl[fl["date"] == "2026-10-21"]["made_at"].nunique() >= 2   # r11: rând din 13.10 + rând nou din 20.10 (ratinguri schimbate)
    # forward și retro nu se amestecă: meciurile din 14.10 sunt «forward» și acum, nu «retro»
    assert not ((fl["date"] == "2026-10-14") & (fl["kind"] == "retro")).any()

    # rularea 3: 21.10 seara (meciurile încep la 19:00/20:00): nu se mai scrie nimic «forward» pentru ele
    n_before = len(ch.load_ledger(hd / "ledger.csv"))
    p3, _ = run(hd, "2026-10-21", "2026-10-15", "2026-10-21 18:30")
    fl3 = ch.load_ledger(hd / "ledger.csv")
    late = fl3[(fl3["date"] == "2026-10-21") & (fl3["made_at"] >= "2026-10-21T00:00")]
    assert late.empty, "după începutul meciurilor nu se mai scriu predicții «forward»"
    assert p3["history"]["ledger"]["update"]["forward_too_late"] > 0
    assert p3["bets"]["2026-10-21"]["skipped_started"] > 0 and not p3["bets"]["2026-10-21"]["singles"], "meciuri începute: fără pariuri propuse"
    assert p3["bets"]["2026-10-28"]["mode"] == "forward"
    # pagina rămâne JSON-serializabilă
    json.loads(cs.to_json_text(p3))
    print(f"OK — forward evaluat pe {exp_n} meciuri ({h2['forward']['x12']['hit']:.2f} 1X2), registru neatins, meci început: fără forward/pariuri")

print("\nTOATE TESTELE istoric cap-coadă AU TRECUT.")
