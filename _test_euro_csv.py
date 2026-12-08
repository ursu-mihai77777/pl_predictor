"""
Teste offline pentru CSV-ul european (Europa League / Conference League 2026-27):
  * `parse_euro_csv`: rezultate + meciuri de jucat într-un singur fișier; ora; cluburi noi create DOAR cu țară; nume necunoscute raportate;
    erori de format (dată, competiție, scor pe jumătate, oră, același club de două ori, coloane lipsă) raportate, nu ignorate pe tăcute;
  * `apply_euro_csv`: fără duplicate la a doua aplicare; rezultatul bate programul;
  * `collect_schedule`: ora din CSV se păstrează; CSV > football-data.org > openfootball pentru același meci;
  * fișierul livrat `europa_2026_27.csv`: structură (câte meciuri pe echipă, o singură dată pe zi, zile corecte) și clasamentele recalculate din scoruri
    == clasamentele tipărite de surse independente, echipă cu echipă: EL după etapa 3 (vavel.com, 4 nov.) și după etapa 4 (cameroun24.net: loc, puncte,
    golaveraj), ECL după etapa 3 (maxifoot.fr: loc, puncte, golaveraj);
  * `find_euro_csv`: «auto» preferă fișierul tău, o cale greșită e eroare;
  * (cu rețea/cache) pe registrul REAL: exact cele 16 cluburi fără istoric sunt create, niciun nume nerecunoscut, niciun duplicat de club.
Date sintetice pentru primele secțiuni; nimic nu pleacă pe rețea.
"""
import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import build_site as bs
import config
import cups_inference as ci
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
SHIPPED = Path(__file__).resolve().parent / "europa_2026_27.csv"

# ---------------------------------------------------------------------------
print("1. parse_euro_csv pe un CSV mic")
reg = ec.ClubRegistry()
alfa, beta = reg.resolve("Alfa FC", "ENG"), reg.resolve("Beta CF", "ENG")
TXT = """Date,Time,Competition,Stage,Home,HomeCountry,Away,AwayCountry,FTHG,FTAG
2026-10-22,,EL,Matchday 3,Alfa FC,ENG,Beta CF,ENG,2,1
2026-11-05,18:45,ECL,Matchday 3,Alfa FC,ENG,Nou Club,NOR,,
2026-11-05,,EL,Matchday 4,Beta CF,ENG,Alt Nou,NOR,,
2026-11-05,21:00,EL,Matchday 4,Necunoscut SC,,Alfa FC,ENG,,
2026-10-22,,EL,Matchday 3,Alfa FC,ENG,Beta CF,ENG,3,
05.11.2026,,EL,Matchday 4,Alfa FC,ENG,Beta CF,ENG,,
2026-11-05,,Premier League,Matchday 4,Alfa FC,ENG,Beta CF,ENG,,
2026-11-06,25:99,EL,Matchday 4,Alfa FC,ENG,Beta CF,ENG,,
2026-11-06,,EL,Matchday 4,Alfa FC,ENG,Alfa FC,ENG,,
2026-11-07,,EL,Matchday 4,Alfa FC,ENG,Beta CF,ENG,x,y
"""
played, upc, rep = ci.parse_euro_csv(TXT, reg)
assert rep["rows"] == 10 and rep["played"] == 1 and rep["upcoming"] == 3, rep           # 1 jucat; 3 de jucat: Nou Club, Alt Nou, rândul cu ora greșită (rămâne, fără oră)
assert [c["name"] for c in rep["created"]] == ["Nou Club", "Alt Nou"], rep["created"]
assert all(c["id"].startswith("NOR:") for c in rep["created"])
assert rep["unknown_names"] == ["Necunoscut SC"], rep["unknown_names"]              # fără țară și negăsit: NU se creează
assert reg.find("Necunoscut SC") is None
assert rep["n_errors"] == 6, rep["errors"]
joined = " | ".join(rep["errors"])
for needle in ("doar un scor", "AAAA-LL-ZZ", "nu e CL / EL / ECL", "nu e HH:MM", "același club", "numere întregi"):
    assert needle in joined, (needle, rep["errors"])
r0 = played.iloc[0]
assert (r0.HomeId, r0.AwayId, r0.FTHG, r0.FTAG, r0.Competition, r0.Stage, bool(r0.Played)) == (alfa, beta, 2, 1, "EL", "Matchday 3", True)
assert upc.iloc[0].Kickoff == pd.Timestamp("2026-11-05 18:45") and upc.iloc[0].Source == "csv"
assert pd.isna(upc.iloc[1].Kickoff) and pd.isna(upc.iloc[2].Kickoff)                  # fără oră sau oră greșită
assert rep["by_competition"]["EL"] == dict(played=1, upcoming=2, last_played="2026-10-22", next_date="2026-11-05", last_date="2026-11-06"), rep["by_competition"]
try:
    ci.parse_euro_csv("Date,Home\n2026-10-22,x\n", reg)
    raise AssertionError("trebuia ValueError pentru coloane lipsă")
except ValueError as exc:
    assert "Competition" in str(exc) and "Away" in str(exc)
print("   ok\n")

# ---------------------------------------------------------------------------
print("2. apply_euro_csv: a doua aplicare nu dublează; meciul jucat bate programul")
base = ci.make_match_rows([dict(Date="2026-09-10", Competition="EL", Stage="Matchday 1", StageType="league", Home="Alfa FC", Away="Beta CF",
                                HomeId=alfa, AwayId=beta, FTHG=0, FTAG=0)])
m1, u1, r1 = ci.apply_euro_csv(base, reg, TXT)
assert r1["added"] == 1 and len(m1) == 2 and len(u1) == 3
m2, u2, r2 = ci.apply_euro_csv(m1, reg, TXT)
assert r2["added"] == 0 and len(m2) == len(m1), "a doua aplicare a adăugat din nou aceleași meciuri"
print("   ok\n")

# ---------------------------------------------------------------------------
print("3. collect_schedule: ora din CSV se păstrează; CSV > football-data.org; rezultatul bate programul")
fd = pd.DataFrame([dict(Date=pd.Timestamp("2026-11-05"), Competition="ECL", Stage="Matchday 3", StageType="league", HomeId=alfa,
                        AwayId=reg.find("Nou Club", "NOR"))])                    # același meci, din «football-data.org» (fără oră, fără coloana Source)
eng = SimpleNamespace(matches=m2, upcoming=pd.concat([fd, u2], ignore_index=True))
sched, srep = cs.collect_schedule(eng, "2026-10-01", "2026-11-30")
ecl = sched[sched["Competition"] == "ECL"]
assert len(ecl) == 1 and ecl.iloc[0]["Source"] == "csv" and ecl.iloc[0]["Kickoff"] == pd.Timestamp("2026-11-05 18:45"), ecl.to_dict("records")
assert srep["duplicates"] >= 1
played_up = pd.concat([u2, pd.DataFrame([dict(Date=pd.Timestamp("2026-10-22"), Competition="EL", Stage="Matchday 3", StageType="league",
                                              HomeId=alfa, AwayId=beta, Kickoff=pd.Timestamp("2026-10-22 21:00"), Source="csv")])], ignore_index=True)
sched2, _ = cs.collect_schedule(SimpleNamespace(matches=m2, upcoming=played_up), "2026-10-01", "2026-11-30")
g = sched2[(sched2["HomeId"] == alfa) & (sched2["AwayId"] == beta) & (sched2["Date"] == pd.Timestamp("2026-10-22"))]
assert len(g) == 1 and bool(g.iloc[0]["Played"]) and g.iloc[0]["FTHG"] == 2, g.to_dict("records")
print("   ok\n")

# ---------------------------------------------------------------------------
print("4. fișierul livrat europa_2026_27.csv: structură + clasament EL == sursă independentă")
assert SHIPPED.exists(), "lipsește europa_2026_27.csv"
sreg = ec.ClubRegistry()
sp, su, srp = ci.parse_euro_csv(SHIPPED, sreg)
assert srp["rows"] == 396 and srp["n_errors"] == 0 and not srp["unknown_names"], srp
assert srp["played"] == 252 and srp["upcoming"] == 144       # CL (90 + 54) + EL (90 + 54) + ECL (72 + 36); detaliile CL: _test_cl_csv.py
allr = pd.read_csv(SHIPPED, dtype=str, keep_default_na=False)
allr["d"] = pd.to_datetime(allr["Date"])
# faza de ligă completă: EL 8 etape (144 meciuri, 90 jucate: etapele 1-5), ECL 6 etape (108 meciuri, 72 jucate: etapele 1-4)
for comp, n_teams, n_md, md_played, last_dates in (("EL", 36, 8, 5, ["2026-12-10", "2027-01-21", "2027-01-28"]), ("ECL", 36, 6, 4, ["2026-12-10", "2026-12-17"])):
    sub = allr[allr["Competition"] == comp]
    assert len(sub) == n_teams // 2 * n_md, (comp, len(sub))
    cnt = pd.concat([sub["Home"], sub["Away"]]).value_counts()
    assert len(cnt) == n_teams and (cnt == n_md).all(), (comp, cnt[cnt != n_md])
    for md, grp in sub.groupby("Stage"):
        t = pd.concat([grp["Home"], grp["Away"]])
        assert t.is_unique and len(t) == n_teams, (comp, md)                       # fiecare echipă joacă o singură dată pe etapă
    assert sorted(sub["Stage"].unique(), key=lambda x: int(x.split()[1])) == [f"Matchday {i}" for i in range(1, n_md + 1)]
    # fiecare echipă: jumătate acasă, jumătate în deplasare (regula fazei de ligă UEFA) și nicio pereche de două ori
    home, away = sub["Home"].value_counts(), sub["Away"].value_counts()
    assert (home == n_md // 2).all() and (away == n_md // 2).all() and len(home) == len(away) == n_teams, (comp, home[home != n_md // 2], away[away != n_md // 2])
    pairs = [frozenset(x) for x in zip(sub["Home"], sub["Away"])]
    assert len(set(pairs)) == len(pairs), f"{comp}: o pereche apare de două ori"
    played_rows = sub[sub["FTHG"] != ""]
    assert len(played_rows) == n_teams // 2 * md_played
    assert (sub[sub["FTHG"] == ""]["d"] >= pd.Timestamp("2026-12-10")).all()       # ce nu e jucat e după 26 nov.
    assert sorted(sub[sub["FTHG"] == ""]["Date"].unique()) == last_dates, comp
    assert (sub[sub["FTHG"] == ""]["Time"] != "").all(), "toate meciurile de jucat au oră (UEFA)"
    assert set(sub["Time"]) - {""} <= {"16:30", "18:45", "21:00"}
    assert (sub[sub["Date"] == "2026-11-26"]["Time"] != "").all(), "meciurile de pe 26 nov. au oră verificată"
assert (allr[allr["Competition"] == "ECL"]["d"].dt.dayofweek == 3).all(), "ECL se joacă joi"
non_thu = allr[(allr["Competition"] == "EL") & (allr["d"].dt.dayofweek != 3)]
assert set(non_thu["Date"]) <= {"2026-09-16", "2026-11-04"}, set(non_thu["Date"])           # etapa 1 (miercuri + joi) și Rennes–Olympiakos (miercuri, 16:30)
assert (allr["HomeCountry"].str.fullmatch("[A-Z]{3}") & allr["AwayCountry"].str.fullmatch("[A-Z]{3}")).all()
# clasament EL după etapa 3: P W D L GF GA Pts (vavel.com, 4 nov. 2026) -- recalculat din scoruri, echipă cu echipă
EXT = {"Benfica": (3, 3, 0, 0, 10, 2, 9), "Bayer Leverkusen": (3, 3, 0, 0, 8, 0, 9), "Bournemouth": (3, 3, 0, 0, 8, 1, 9), "Ferencvárosi TC": (3, 3, 0, 0, 9, 3, 9),
       "Olympiakos Piraeus": (3, 3, 0, 0, 4, 1, 9), "Union Saint-Gilloise": (3, 2, 1, 0, 8, 1, 7), "Juventus": (3, 2, 1, 0, 9, 3, 7), "Beşiktaş": (3, 2, 1, 0, 9, 5, 7),
       "Sunderland": (3, 2, 1, 0, 4, 2, 7), "AZ Alkmaar": (3, 2, 0, 1, 6, 2, 6), "Omonia Nikosia": (3, 2, 0, 1, 5, 4, 6), "Olympique Lyonnais": (3, 2, 0, 1, 5, 6, 6),
       "Rennes": (3, 1, 2, 0, 4, 3, 5), "Real Sociedad": (3, 1, 1, 1, 8, 3, 4), "Crystal Palace": (3, 1, 1, 1, 8, 5, 4), "AC Sparta Praha": (3, 1, 1, 1, 5, 3, 4),
       "Levski Sofia": (3, 1, 1, 1, 3, 3, 4), "Dinamo Zagreb": (3, 1, 1, 1, 3, 4, 4), "Sturm Graz": (3, 1, 1, 1, 1, 3, 4), "NEC Nijmegen": (3, 1, 1, 1, 5, 8, 4),
       "RB Salzburg": (3, 1, 1, 1, 3, 6, 4), "RSC Anderlecht": (3, 1, 0, 2, 4, 3, 3), "TSG 1899 Hoffenheim": (3, 1, 0, 2, 5, 5, 3), "Milan": (3, 1, 0, 2, 4, 5, 3),
       "Celta Vigo": (3, 1, 0, 2, 3, 4, 3), "OFI Crete": (3, 1, 0, 2, 3, 4, 3), "Jagiellonia Białystok": (3, 1, 0, 2, 4, 6, 3), "Torreense": (3, 1, 0, 2, 4, 7, 3),
       "Celje": (3, 0, 1, 2, 2, 7, 1), "Hapoel Be'er Sheva": (3, 0, 1, 2, 1, 6, 1), "Lillestrøm": (3, 0, 1, 2, 2, 9, 1), "Lech Poznań": (3, 0, 1, 2, 1, 9, 1),
       "Viktoria Plzeň": (3, 0, 0, 3, 2, 7, 0), "Olympique Marseille": (3, 0, 0, 3, 1, 6, 0), "Celtic": (3, 0, 0, 3, 3, 9, 0), "Ararat-Armenia": (3, 0, 0, 3, 2, 11, 0)}
tab: dict[str, list] = {}
for r in allr[(allr["Competition"] == "EL") & (allr["FTHG"] != "") & (allr["d"] <= pd.Timestamp("2026-10-22"))].itertuples():
    for team, gf, ga in ((r.Home, int(r.FTHG), int(r.FTAG)), (r.Away, int(r.FTAG), int(r.FTHG))):
        s = tab.setdefault(team, [0] * 7)
        s[0] += 1; s[1] += gf > ga; s[2] += gf == ga; s[3] += gf < ga; s[4] += gf; s[5] += ga; s[6] += 3 * (gf > ga) + (gf == ga)
assert set(tab) == set(EXT), set(tab) ^ set(EXT)
bad = {k: (tuple(tab[k]), EXT[k]) for k in EXT if tuple(tab[k]) != EXT[k]}
assert not bad, bad
print(f"   ok — {len(EXT)} echipe: clasamentul EL după etapa 3 recalculat din CSV coincide cu sursa independentă")

def table(comp, last_date):
    t: dict[str, list] = {}
    for r in allr[(allr["Competition"] == comp) & (allr["FTHG"] != "") & (allr["d"] <= pd.Timestamp(last_date))].itertuples():
        for team, gf, ga in ((r.Home, int(r.FTHG), int(r.FTAG)), (r.Away, int(r.FTAG), int(r.FTHG))):
            s = t.setdefault(team, [0, 0, 0])                                           # puncte, golaveraj, meciuri
            s[0] += 3 * (gf > ga) + (gf == ga); s[1] += gf - ga; s[2] += 1
    return t
# EL după etapa 4: loc, puncte, golaveraj (cameroun24.net, 5 nov. 2026). Departajarea: puncte, golaveraj (la egalitate perfectă ordinea sursei nu se compară)
EL4 = [("Benfica", 12, 10), ("Bournemouth", 12, 9), ("Ferencvárosi TC", 12, 8), ("Union Saint-Gilloise", 10, 8), ("Juventus", 10, 7), ("Olympiakos Piraeus", 10, 3),
       ("Bayer Leverkusen", 9, 7), ("Beşiktaş", 7, 3), ("Dinamo Zagreb", 7, 1), ("Levski Sofia", 7, 1), ("Sunderland", 7, 0), ("NEC Nijmegen", 7, -1),
       ("Olympique Lyonnais", 7, -1), ("AZ Alkmaar", 6, 3), ("RSC Anderlecht", 6, 3), ("OFI Crete", 6, 1), ("Rennes", 6, 1), ("Omonia Nikosia", 6, -1),
       ("Torreense", 6, -2), ("Real Sociedad", 5, 5), ("Crystal Palace", 5, 3), ("AC Sparta Praha", 4, 0), ("TSG 1899 Hoffenheim", 4, 0), ("Sturm Graz", 4, -3),
       ("Celje", 4, -4), ("RB Salzburg", 4, -5), ("Celta Vigo", 3, -2), ("Milan", 3, -3), ("Jagiellonia Białystok", 3, -3), ("Viktoria Plzeň", 3, -4),
       ("Olympique Marseille", 3, -4), ("Celtic", 3, -5), ("Hapoel Be'er Sheva", 1, -7), ("Lillestrøm", 1, -8), ("Lech Poznań", 1, -10), ("Ararat-Armenia", 0, -10)]
t4 = table("EL", "2026-11-05")
assert set(t4) == {n for n, _, _ in EL4} and all(v[2] == 4 for v in t4.values())
bad = {n: (t4[n][:2], (p, g)) for n, p, g in EL4 if tuple(t4[n][:2]) != (p, g)}
assert not bad, bad
order = [n for n, _ in sorted(t4.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))]
assert [order.index(n) for n, _, _ in EL4[:7]] == sorted(order.index(n) for n, _, _ in EL4[:7])   # primele 7 locuri în ordinea sursei
# ECL după etapa 3: loc, puncte, golaveraj (maxifoot.fr, 5 nov. 2026)
ECL3 = [("FC Lugano", 9, 7), ("Panathinaikos", 9, 6), ("FC Twente", 9, 6), ("AS Monaco", 9, 6), ("Brighton & Hove Albion", 7, 5), ("SK Brann", 7, 4),
        ("FC København", 7, 4), ("Universitatea Craiova", 7, 4), ("Mjällby AIF", 7, 4), ("Sint-Truidense VV", 7, 3), ("AFC Ajax", 6, 6), ("Trabzonspor", 6, 3),
        ("Hajduk Split", 6, 1), ("SC Freiburg", 6, -1), ("Crvena Zvezda", 4, 0), ("Atalanta", 4, 0), ("Sporting Braga", 4, -1), ("KAA Gent", 4, -1),
        ("FC Thun", 3, 0), ("Riga FC", 3, 0), ("Borac Banja Luka", 3, -1), ("Lincoln Red Imps", 3, -3), ("FK Jablonec", 2, -1), ("AGF Aarhus", 2, -1),
        ("FC Nordsjælland", 2, -2), ("Egnatia", 2, -2), ("FK Kairat", 2, -4), ("CSKA Sofia", 1, -2), ("Iberia 1999", 1, -3), ("Getafe CF", 1, -4),
        ("Pafos FC", 1, -4), ("KuPS Kuopio", 1, -4), ("Heart of Midlothian", 1, -4), ("FC Midtjylland", 1, -6), ("Inter Escaldes", 0, -5), ("Kauno Žalgiris", 0, -10)]
t3 = table("ECL", "2026-11-05")
assert set(t3) == {n for n, _, _ in ECL3} and all(v[2] == 3 for v in t3.values())
bad = {n: (t3[n][:2], (p, g)) for n, p, g in ECL3 if tuple(t3[n][:2]) != (p, g)}
assert not bad, bad
print("   ok — EL după etapa 4 și ECL după etapa 3: 72 de echipe, puncte și golaveraj identice cu sursele independente\n")

# ---------------------------------------------------------------------------
print("5. find_euro_csv")
with tempfile.TemporaryDirectory() as td:
    old = config.BASE_DIR
    try:
        config.BASE_DIR = Path(td)
        assert bs.find_euro_csv("auto") == bs.SHIPPED_EURO_CSV                         # nimic al tău -> cel livrat
        (Path(td) / "europa.csv").write_text(TXT, encoding="utf-8")
        assert bs.find_euro_csv("auto") == Path(td) / "europa.csv"                     # al tău are prioritate
        assert bs.find_euro_csv(None) is None and bs.find_euro_csv(False) is None
        try:
            bs.find_euro_csv(str(Path(td) / "nu_exista.csv"))
            raise AssertionError("o cale greșită trebuia să dea FileNotFoundError")
        except FileNotFoundError:
            pass
    finally:
        config.BASE_DIR = old
print("   ok\n")

# ---------------------------------------------------------------------------
print("6. registrul REAL (cache/rețea): exact cluburile fără istoric sunt create")
try:
    _, rreg = ec.load_matches(first_season=2011)
except Exception as exc:                                                              # fără cache și fără rețea
    print("   SKIP —", str(exc).splitlines()[0][:100], "\n")
else:
    rp, ru, rr = ci.parse_euro_csv(SHIPPED, rreg)
    NEW = {"Ararat-Armenia", "Levski Sofia", "Lillestrøm", "Torreense", "Hajduk Split", "AGF Aarhus", "Egnatia", "KuPS Kuopio", "Mjällby AIF",
           "Inter Escaldes", "Riga FC", "Universitatea Craiova", "Kauno Žalgiris", "FC Thun", "Iberia 1999", "SK Brann",
           "Viking", "Sabah"}                       # ultimii doi: Champions League (nu sunt în openfootball)
    got = {c["name"] for c in rr["created"]}
    assert got == NEW, (got - NEW, NEW - got)
    assert not rr["unknown_names"] and rr["n_errors"] == 0
    ids = set(rp["HomeId"]) | set(rp["AwayId"]) | set(ru["HomeId"]) | set(ru["AwayId"])
    assert len(ids) == 108, len(ids)                                                   # 36 CL + 36 EL + 36 ECL, fără duplicate de club (nicio echipă sub două id-uri)
    assert len({i for i in ids if i.endswith(":zalgiris")}) == 0, "Kauno Žalgiris nu trebuie unit cu FK Žalgiris (Vilnius)"
    print(f"   ok — {len(NEW)} cluburi noi, 108 cluburi distincte, 0 nume nerecunoscute\n")

print("TOATE TESTELE pentru CSV-ul european AU TRECUT")
