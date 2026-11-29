"""Teste offline pentru lineup_experiment.py: scurgerea de informație (minute jucate în meciul evaluat) și lipsa de acces la viitor."""
import numpy as np
import pandas as pd

import lineup_experiment as le


def make_table(last_match_players, n_prev=6):
    """O echipă, n_prev meciuri anterioare cu aceiași 11 titulari (id 1..11, preț 50 + id), apoi un meci final cu `last_match_players`."""
    rows = []
    for k in range(n_prev):
        pl = [(i, 90, 1, "GK" if i == 1 else ("DEF" if i < 6 else ("MID" if i < 9 else "FWD")), 50 + i) for i in range(1, 12)]
        rows.append(dict(fixture=100 + k, team="X", date=pd.Timestamp("2024-09-01") + pd.Timedelta(days=7 * k), was_home=True, season="2024-25", GW=k + 1, gf=1, ga=0, players=pl))
    rows.append(dict(fixture=200, team="X", date=pd.Timestamp("2024-09-01") + pd.Timedelta(days=7 * n_prev), was_home=True, season="2024-25", GW=n_prev + 1, gf=0, ga=3, players=last_match_players))
    return pd.DataFrame(rows)


def last_row(t, **kw):
    r = le.add_missing_shares(t, **kw)
    return r[r["fixture"] == 200].iloc[0]


def test_no_leak_with_real_starts():
    # jucătorul 9 (atacant) începe meciul, dar iese accidentat în minutul 20 -> cu `starts` NU e «lipsă»; cu minute ≥ 60 ar părea lipsă = scurgere
    pl = [(i, 90, 1, "GK" if i == 1 else ("DEF" if i < 6 else ("MID" if i < 9 else "FWD")), 50 + i) for i in range(1, 12)]
    pl[8] = (9, 20, 1, "FWD", 59)
    t = make_table(pl)
    ok = last_row(t, use_starts=True)
    leaky = last_row(t, use_starts=False)
    assert ok["n_missing"] == 0 and ok["M"] == 0, ok
    assert leaky["n_missing"] == 1 and leaky["M"] > 0, leaky      # controlul: varianta cu minute «vede» ce s-a întâmplat în meci


def test_real_absence_detected_with_starts():
    # jucătorul 10 nu începe (starts=0, intră în min. 70): lipsește din primul unsprezece, indiferent de metodă
    pl = [(i, 90, 1, "GK" if i == 1 else ("DEF" if i < 6 else ("MID" if i < 9 else "FWD")), 50 + i) for i in range(1, 12)]
    pl[9] = (10, 20, 0, "FWD", 60)
    ok = last_row(le_table := make_table(pl), use_starts=True)
    assert ok["n_missing"] == 1
    tot = sum(50 + i for i in range(1, 12))
    assert abs(ok["M"] - 60 / tot) < 1e-9 and abs(ok["M_att"] - 60 / tot) < 1e-9 and ok["M_def"] == 0
    assert abs(ok["M_cnt"] - 1 / 11) < 1e-9


def test_only_past_is_used():
    # schimbăm TOT ce se întâmplă DUPĂ meciul 200 (un meci viitor): M al meciului 200 rămâne identic
    pl = [(i, 90, 1, "GK" if i == 1 else ("DEF" if i < 6 else ("MID" if i < 9 else "FWD")), 50 + i) for i in range(1, 12)]
    pl[9] = (10, 0, 0, "FWD", 60)
    t = make_table(pl)
    fut = t.iloc[[-1]].copy(); fut["fixture"] = 300; fut["date"] = fut["date"] + pd.Timedelta(days=7)
    fut["players"] = [[(99, 90, 1, "FWD", 70)] * 1]
    r1 = last_row(t, use_starts=True)
    r2 = le.add_missing_shares(pd.concat([t, fut], ignore_index=True), use_starts=True)
    r2 = r2[r2["fixture"] == 200].iloc[0]
    assert r1["M"] == r2["M"] and r1["n_missing"] == r2["n_missing"]


def test_first_matches_not_evaluated():
    t = make_table([(1, 90, 1, "GK", 51)], n_prev=3)
    r = le.add_missing_shares(t, use_starts=True)
    assert r["M"].isna().all()                           # fewer than 5 previous matches -> NaN, not evaluated


def test_season_is_not_mixed():
    # două sezoane: istoricul nu trece peste sezon (rosterul se schimbă vara)
    t1 = make_table([(i, 90, 1, "DEF", 50) for i in range(1, 12)])
    t2 = t1.copy(); t2["season"] = "2025-26"; t2["fixture"] = t2["fixture"] + 1000; t2["date"] = t2["date"] + pd.Timedelta(days=365)
    r = le.add_missing_shares(pd.concat([t1, t2], ignore_index=True), use_starts=True)
    first_2526 = r[(r["season"] == "2025-26")].sort_values("date").head(5)
    assert first_2526["M"].isna().all()


if __name__ == "__main__":
    import sys
    fails = 0
    for k, v in sorted(globals().items()):
        if k.startswith("test_") and callable(v):
            try:
                v(); print("ok  ", k)
            except Exception as e:
                fails += 1; print("FAIL", k, repr(e))
    sys.exit(1 if fails else 0)
