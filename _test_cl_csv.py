"""
Test: Champions League 2026-27 fără cheia football-data.org (fișierul livrat europa_2026_27.csv + ESPN `uefa.champions`).
  1. structura celor 144 de meciuri CL (8 etape × 18; fiecare club 4 acasă + 4 în deplasare; nicio pereche dublă / din aceeași țară);
  2. parse_euro_csv: 90 jucate + 54 de jucat, fără erori; singurele cluburi CL create sunt Viking și Sabah; etapa 6 (8-9 dec.) are ora UEFA;
  3. euro_fetch: ESPN cere slug-ul `uefa.champions`, completează scorul și ora, nu adaugă meciuri necunoscute, nu atinge un scor existent;
  4. CupEngine.build cu CSV ȘI football-data.org (mock): Viking/Sabah nu apar ca «nerecunoscute», fiecare meci apare O SINGURĂ DATĂ în program,
     (rămâne rândul din CSV, cu ora UEFA).
(se sare, onest, dacă nu există cache openfootball și nici rețea GitHub)
"""
import logging
import tempfile
from collections import Counter
from pathlib import Path
from unittest import mock

import pandas as pd
import requests

import cups_inference as ci
import cups_site as cs
import euro_fetch as ef
import european_cups as ec

logging.disable(logging.CRITICAL)
SHIPPED = Path(__file__).resolve().parent / "europa_2026_27.csv"

rows = ef.read_rows(SHIPPED)
cl = [r for r in rows if r["Competition"] == "CL"]

# ---------------------------------------------------------------------------
print("1. structura celor 144 de meciuri CL")
assert len(cl) == 144, len(cl)
by_md = Counter(r["Stage"] for r in cl)
assert by_md == {f"Matchday {i}": 18 for i in range(1, 9)}, by_md
for md in range(1, 9):
    teams = [t for r in cl if r["Stage"] == f"Matchday {md}" for t in (r["Home"], r["Away"])]
    assert len(set(teams)) == 36 and len(teams) == 36, f"etapa {md}: un club apare de două ori sau lipsește"
clubs = {r["Home"] for r in cl} | {r["Away"] for r in cl}
assert len(clubs) == 36, len(clubs)
home, away = Counter(r["Home"] for r in cl), Counter(r["Away"] for r in cl)
assert all(home[c] == 4 and away[c] == 4 for c in clubs), "fiecare club: 4 meciuri acasă și 4 în deplasare"
pairs = [frozenset((r["Home"], r["Away"])) for r in cl]
assert len(set(pairs)) == 144, "pereche dublă"
assert all(r["HomeCountry"] != r["AwayCountry"] for r in cl), "UEFA nu pune față în față cluburi din aceeași asociație în faza de ligă"
assert ef.duplicate_pairs(rows) == [], ef.duplicate_pairs(rows)
for r in cl:
    played = r["FTHG"] != "" and r["FTAG"] != ""
    assert played == (int(r["Stage"].split()[-1]) <= 5), f"{r['Stage']} {r['Home']}-{r['Away']}: jucat/de jucat nepotrivit cu etapa"
assert Counter(r["Date"] for r in cl if r["Stage"] == "Matchday 6") == {"2026-12-08": 9, "2026-12-09": 9}
# rezultate-cheie, transcrise din UEFA.com (verificate și pe Wikipedia pentru etapele 1-3)
res = {(r["Home"], r["Away"]): (r["FTHG"], r["FTAG"]) for r in cl}
assert res[("Lens", "Como")] == ("1", "9") and res[("LASK", "Liverpool")] == ("3", "6") and res[("Napoli", "Arsenal")] == ("0", "1")
assert res[("Real Madrid", "Inter")] == ("2", "1") and res[("Bayern München", "Bodø/Glimt")] == ("5", "0")
print("   OK")

# ---------------------------------------------------------------------------
try:
    matches, reg = ec.load_matches(first_season=2011)
except Exception as exc:
    print("SKIP 2-4 — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:100])
    raise SystemExit(0)

print("2. parse_euro_csv")
played, upcoming, rep = ci.parse_euro_csv(SHIPPED, reg)
assert rep["n_errors"] == 0 and rep["unknown_names"] == [], rep
assert rep["by_competition"]["CL"] == dict(played=90, upcoming=54, last_played="2026-11-25", next_date="2026-12-08", last_date="2027-01-27"), rep["by_competition"]["CL"]
cl_names = clubs
created_cl = {c["name"] for c in rep["created"] if c["name"] in cl_names}
assert created_cl == {"Viking", "Sabah"}, f"cluburi CL create (nu sunt în openfootball): {created_cl}"
up_cl = upcoming[upcoming["Competition"] == "CL"]
d8 = up_cl[up_cl["Date"] == pd.Timestamp("2026-12-08")]
assert len(d8) == 9 and set(d8["Kickoff"].dt.strftime("%H:%M")) == {"18:45", "21:00"}, d8["Kickoff"].tolist()
early = d8[d8["Kickoff"].dt.strftime("%H:%M") == "18:45"]
assert sorted(zip(early["Home"], early["Away"])) == [("Viking", "Feyenoord"), ("Villarreal", "Sabah")], early[["Home", "Away"]]
print("   OK")

# ---------------------------------------------------------------------------
print("3. ESPN uefa.champions: cerere, completare scor/oră, fără adăugări, fără suprascrieri")
urls = []


def ev(date_utc, home, away, state="post", completed=True, status="STATUS_FULL_TIME", hs="2", as_="0"):
    return {"date": date_utc, "status": {"type": {"state": state, "completed": completed, "name": status}},
            "competitions": [{"competitors": [{"homeAway": "home", "score": hs, "team": {"displayName": home}},
                                              {"homeAway": "away", "score": as_, "team": {"displayName": away}}]}]}


EVENTS = {   # ziua cerută (AAAAMMZZ) -> evenimentele întoarse
    "20261208": [ev("2026-12-08T20:00Z", "Bayern Munich", "Slavia Prague", hs="3", as_="1"),             # FT, în CSV fără scor
                 ev("2026-12-08T17:45Z", "Viking FK", "Feyenoord", state="in", completed=False, status="STATUS_IN_PROGRESS", hs="1", as_="0"),
                 ev("2026-12-08T20:00Z", "Man United", "RB Leipzig", status="STATUS_FINAL_AET", hs="2", as_="2"),   # prelungiri: nu se completează
                 ev("2026-12-08T20:00Z", "Echipa Necunoscută", "Alt Club Necunoscut")],                    # nu e în CSV: «de adăugat», nu se adaugă
}


def fake_get(url, timeout=15.0):
    urls.append(url)
    day = url.split("dates=")[1]
    if "/uefa.champions/" in url:
        return {"events": EVENTS.get(day, [])}
    return {"events": []}


with tempfile.TemporaryDirectory() as td:
    work = Path(td) / "europa.csv"
    r1 = ef.update(work, SHIPPED, today="2026-12-08", get=fake_get, log=lambda *a: None)
    assert r1["ok"], r1
    cl_urls = [u for u in urls if "/uefa.champions/" in u]
    assert len(cl_urls) == 18 and cl_urls[0].endswith("dates=20261205") and cl_urls[-1].endswith("dates=20261222"), (len(cl_urls), cl_urls[:1], cl_urls[-1:])
    assert {u.split("/soccer/")[1].split("/")[0] for u in urls} == {"uefa.champions", "uefa.europa", "uefa.europa.conf"}
    a = r1["apply"]
    assert a["filled_scores"] == 1 and a["live"] == 1 and len(a["needs_review"]) == 1 and len(a["to_add"]) == 1, a
    assert "Echipa Necunoscută" in a["to_add"][0] and "AET" not in a["to_add"][0]
    assert not a["conflicts"] and not a["weak"] and not a["ambiguous"], a
    got = {(r["Home"], r["Away"]): r for r in ef.read_rows(work) if r["Competition"] == "CL"}
    assert len(got) == 144, "ESPN nu adaugă rânduri"
    b = got[("Bayern München", "Slavia Praha")]
    assert (b["FTHG"], b["FTAG"], b["Time"]) == ("3", "1", "21:00"), b
    assert (got[("Manchester United", "RB Leipzig")]["FTHG"], got[("Manchester United", "RB Leipzig")]["FTAG"]) == ("", ""), "scor după prelungiri: nu se pune"
    assert (got[("Viking", "Feyenoord")]["FTHG"], got[("Viking", "Feyenoord")]["Time"]) == ("", "18:45"), "meci în desfășurare: fără scor, ora rămâne"
    # a doua rulare cu scor diferit: CSV-ul are prioritate (conflict raportat, nimic suprascris)
    EVENTS["20261208"][0] = ev("2026-12-08T20:00Z", "Bayern Munich", "Slavia Prague", hs="4", as_="1")
    r2 = ef.update(work, SHIPPED, today="2026-12-08", get=fake_get, log=lambda *a: None)
    assert len(r2["apply"]["conflicts"]) == 1 and r2["apply"]["filled_scores"] == 0, r2["apply"]
    assert {(r["Home"], r["FTHG"]) for r in ef.read_rows(work) if r["Home"] == "Bayern München" and r["Competition"] == "CL" and r["Stage"] == "Matchday 6"} == {("Bayern München", "3")}
    # fișierul livrat nu se atinge, iar la fiecare rulare un meci din copia de lucru care are deja scor din ESPN nu e șters de merge_shipped
    r3 = ef.merge_shipped(work, SHIPPED)
    assert r3["added"] == 0 and r3["filled_scores"] == 0, r3
print("   OK")

# ---------------------------------------------------------------------------
print("4. CupEngine.build cu CSV + football-data.org (mock): fără «nerecunoscute», fără meciuri duble")


def fdorg_match(utc, home, away, md=6):
    return {"utcDate": utc, "status": "TIMED", "stage": "LEAGUE_STAGE", "matchday": md, "homeTeam": {"name": home}, "awayTeam": {"name": away}, "score": {}}


FD_CL = [fdorg_match("2026-12-08T17:45:00Z", "Viking FK", "Feyenoord"), fdorg_match("2026-12-08T17:45:00Z", "Villarreal", "Sabah"),
         fdorg_match("2026-12-08T20:00:00Z", "Bayern München", "Slavia Praha"), fdorg_match("2026-12-08T20:00:00Z", "Barcelona", "Manchester City"),
         fdorg_match("2026-12-09T20:00:00Z", "Arsenal", "Real Madrid")]


def fake_requests_get(url, headers=None, params=None, timeout=None):
    code = url.rstrip("/").split("/")[-2]

    class R:
        def raise_for_status(self):
            return None

        def json(self):
            return {"matches": FD_CL if code == "CL" else []}
    return R()


with mock.patch.object(ci, "bridge_team_mapping", return_value={}), mock.patch.object(requests, "get", fake_requests_get):
    eng = ci.CupEngine.build(fd_couk=False, fdorg_key="SECRET", euro_csv=SHIPPED, today=pd.Timestamp("2026-12-08"))
st = ci.fdorg_status(eng.report)
assert st["comps"]["CL"]["ok"] and st["comps"]["CL"]["n_unresolved"] == 0, f"Viking / Sabah trebuie recunoscute și de football-data.org: {st['comps']['CL']}"
assert {c["name"] for c in eng.report["euro_csv"]["created"]} >= {"Viking", "Sabah"}, "raportul păstrează cluburile create"
sched, srep = cs.collect_schedule(eng, "2026-12-08", "2026-12-09")
c = sched[sched["Competition"] == "CL"]
assert len(c) == 18, f"fiecare meci o singură dată (fd + CSV): {len(c)}"
assert srep["duplicates"] >= len(FD_CL), srep
assert Counter(c["Source"]) == {"csv": 18}, Counter(c["Source"])     # prioritatea e a CSV-ului verificat (SOURCE_PRIORITY): football-data.org doar îl dublează
vk = c[(c["HomeId"] == reg.find("Viking")) & (c["AwayId"] == reg.find("Feyenoord", "NED"))]
assert len(vk) == 1 and vk.iloc[0]["Kickoff"] == pd.Timestamp("2026-12-08 18:45"), vk
print("   OK")

print("OK — Champions League fără cheie: 144 de meciuri în CSV, ESPN uefa.champions, fără dubluri când cheia merge.")
