"""
Teste offline (fără rețea) pentru european_cups.py: parser + registru de cluburi.

Fiecare caz de aici vine dintr-o problemă REALĂ găsită pe fișierele openfootball
(nu din imaginație): formatul B (scor între echipe), marcatori pe mai multe
rânduri, `[awarded]`, `[cancelled]`, `--:--`, `(*)`, prelungiri/penalty-uri,
date fără an care trec peste Anul Nou, și potrivirile de nume care îmbinau
greșit Espanyol cu Barcelona / Lazio cu Roma / Cercle cu Club Brugge.
"""
import logging

import pandas as pd

import european_cups as ec

logging.disable(logging.CRITICAL)

print("=" * 70)
print("1) Format A (CL): date fără an, trecere peste Anul Nou, prelungiri/penalty")
print("=" * 70)
TXT_A = """\
= UEFA Champions League 2025/26

# Date       Tue Sep 16 2025 - Sat May 30 2026
# Matches    6

▪ League, Matchday 1
  Tue Sep 16 2025
    18:45  Athletic Club (ESP)     v Arsenal FC (ENG)         0-2 (0-0)
           PSV (NED)               v Royale Union Saint-Gilloise (BEL)  1-3 (0-2)
  Wed Dec 10
    21:00  FC Barcelona (ESP)      v Chelsea FC (ENG)         3-0 (1-0)

▪ Round of 16
  Tue Jan 13
    21:00  Real Madrid CF (ESP)    v FC Bayern München (GER)  4-3 pen. 1-1 a.e.t. (1-1, 0-1)
  Wed Jan 14
    21:00  Chelsea FC (ENG)        v SSC Napoli (ITA)         4-1 a.e.t. (3-1, 1-0)
  Sat May 30
    18:00  Paris Saint-Germain FC (FRA) v Liverpool FC (ENG)
"""
a = ec.parse_footballtxt(TXT_A, "2025-26", "CL")
assert len(a) == 6, len(a)
assert str(a.loc[2, "Date"].date()) == "2025-12-10"
assert str(a.loc[3, "Date"].date()) == "2026-01-13", "FAIL: data fără an NU a trecut în 2026 după decembrie"
assert str(a.loc[5, "Date"].date()) == "2026-05-30"
assert (a.loc[0, "FTHG"], a.loc[0, "FTAG"], a.loc[0, "HTHG"]) == (0, 2, 0)
assert a.loc[0, "HomeCountry"] == "ESP" and a.loc[0, "Away"] == "Arsenal FC"
# penalty: FT (90') = 1-1, nu 4-3 (penalty-urile) și nu scorul de la prelungiri
assert (a.loc[3, "FTHG"], a.loc[3, "FTAG"]) == (1, 1) and a.loc[3, "Penalties"] and a.loc[3, "ExtraTime"]
assert (a.loc[3, "PenHome"], a.loc[3, "PenAway"]) == (4, 3)
# prelungiri fără penalty: 90' = 3-1 (primul număr din paranteză), nu 4-1
assert (a.loc[4, "FTHG"], a.loc[4, "FTAG"], a.loc[4, "HTHG"]) == (3, 1, 1)
assert a.loc[3, "StageType"] == "knockout" and a.loc[0, "StageType"] == "league"
assert not a.loc[5, "Played"] and a.loc[5, "FTHG"] != a.loc[5, "FTHG"], "meciul fără scor trebuie să fie nejucat (NaN)"
print("OK — 6 meciuri, date corecte peste Anul Nou, FT=90' la prelungiri/penalty, meci viitor = nejucat.\n")

print("=" * 70)
print("2) Format B (scor între echipe) + marcatori pe mai multe rânduri")
print("=" * 70)
TXT_B = """\
= English Premier League 2025/26

# Matches 5

▪ Regular Season - 1
Fri Aug 15 2025
  19:00   Liverpool  4-2 (1-0)  Bournemouth
                  (Hugo EKITIKE 37', Cody GAKPO 49', Federico Chiesa 88', MOHAMED SALAH 90+4';
                   Antoine SEMENYO 64', 76')
Sat Aug 16
  12:30   Aston Villa  0-0 (0-0)  Newcastle United
  14:00   Sunderland  3-0 (0-0)  West Ham United
                  (Eliezer Mayenda 61', Daniel BALLARD 73', Wilson Isidor 90+2')
  20:45   Atalanta  1-1 (0-1)  Pisa
                  (Gianluca Scamacca 50'; Isak HIEN 26'(og))
  21:00   Sassuolo  0-2 (0-1)  Napoli
                  (Scott McTominay 17', Kevin DE BRUYNE 57'(p))
"""
b = ec.parse_footballtxt(TXT_B, "2025-26", "LEAGUE_ENG", default_country="ENG")
assert len(b) == 5, len(b)
assert b.loc[0, "Home"] == "Liverpool" and b.loc[0, "Away"] == "Bournemouth" and b.loc[0, "HomeCountry"] == "ENG"
assert (b.loc[0, "FTHG"], b.loc[0, "FTAG"], b.loc[0, "HTHG"]) == (4, 2, 1)
hs, as_ = b.loc[0, "HomeScorers"], b.loc[0, "AwayScorers"]
assert [x["player"] for x in hs] == ["Hugo EKITIKE", "Cody GAKPO", "Federico Chiesa", "MOHAMED SALAH"], hs
assert [x["minute"] for x in as_] == ["64", "76"] and all(x["player"] == "Antoine SEMENYO" for x in as_), as_
assert b.loc[1, "HomeScorers"] == [] and b.loc[1, "AwayScorers"] == []          # 0-0, fără marcatori
assert len(b.loc[2, "HomeScorers"]) == 3 and b.loc[2, "AwayScorers"] == []        # fără ';': doar gazda a marcat
assert b.loc[3, "AwayScorers"][0]["kind"] == "og" and b.loc[3, "AwayScorers"][0]["player"] == "Isak HIEN"
assert [x["player"] for x in b.loc[4, "AwayScorers"]] == ["Scott McTominay", "Kevin DE BRUYNE"] and b.loc[4, "HomeScorers"] == []
assert b.loc[4, "AwayScorers"][1]["kind"] == "pen"
# NUMĂRUL de marcatori trebuie să corespundă scorului (validare pe care am rulat-o și pe datele reale: 1356/1356)
for _, r in b.iterrows():
    assert len(r.HomeScorers) == r.FTHG and len(r.AwayScorers) == r.FTAG, (r.Home, r.FTHG, r.FTAG)
print("OK — format B, marcatori multi-rând, un singur partid fără ';' atribuit după scor, autogol/penalty marcate.\n")

print("=" * 70)
print("3) [awarded] / [cancelled] / '--:--' / '(*)' nu intră în numele echipelor")
print("=" * 70)
TXT_C = """\
= Belgian Pro League 2023/24

▪ Matchday 1
Sat Jul 29 2023
  --:--  STVV                    v KAA Gent                 1-0 (0-0)
  20:30  Standard Liège          v RSC Anderlecht           5-0    [awarded]
  20:30  Lommel SK (*)           v Club Brugge KV           [cancelled]
"""
c = ec.parse_footballtxt(TXT_C, "2023-24", "LEAGUE_BEL", default_country="BEL")
assert len(c) == 3
assert c.loc[0, "Home"] == "STVV" and pd.isna(c.loc[0, "Kickoff"])
assert c.loc[1, "Awarded"] and c.loc[1, "Played"] and c.loc[1, "Away"] == "RSC Anderlecht"
assert c.loc[2, "Home"] == "Lommel SK" and c.loc[2, "Away"] == "Club Brugge KV", (c.loc[2, "Home"], c.loc[2, "Away"])
assert c.loc[2, "Cancelled"] and not c.loc[2, "Played"]
print("OK — marcajele din paranteze drepte nu mai intră în numele clubului; awarded/cancelled marcate.\n")

print("=" * 70)
print("4) Registru de cluburi: regresii pentru unirile GREȘITE găsite pe date reale")
print("=" * 70)
reg = ec.ClubRegistry()
distinct = [("ESP", "Espanyol Barcelona", "FC Barcelona"), ("ITA", "AS Roma", "SS Lazio"),
            ("BEL", "Cercle Brugge", "Club Brugge KV"), ("ENG", "Manchester City FC", "Manchester United FC"),
            ("POR", "Sporting CP", "Sporting Braga"), ("GER", "1. FC Heidenheim 1846", "TSG 1899 Hoffenheim")]
for cc, x, y in distinct:
    assert reg.resolve(x, cc) != reg.resolve(y, cc), f"FAIL: {x!r} și {y!r} sunt cluburi DIFERITE"
same = [("ENG", "Arsenal", "Arsenal FC"), ("ESP", "Atlético de Madrid", "Club Atlético de Madrid"),
        ("ITA", "Inter", "FC Internazionale Milano"), ("POR", "Sporting CP", "Sporting Clube de Portugal"),
        ("POR", "Sport Lisboa e Benfica", "Benfica"), ("GER", "Bayern München", "FC Bayern München"),
        ("ESP", "Real Madrid C.F.", "Real Madrid CF"), ("ITA", "Genoa", "Genoa CFC"),
        ("GER", "Bayer 04 Leverkusen", "Bayer Leverkusen"), ("NED", "PSV", "PSV Eindhoven"),
        ("GER", "Borussia M'gladbach", "Bor. Mönchengladbach")]
for cc, x, y in same:
    assert reg.resolve(x, cc) == reg.resolve(y, cc), f"FAIL: {x!r} și {y!r} sunt ACELAȘI club"
# găsite pe datele REALE: același club apărea de două ori (istoric și rating împărțite)
real_same = [("FRA", "Lille", "Lille OSC"), ("FRA", "RC Lens", "Racing Club de Lens"), ("FRA", "RC Strasbourg", "RC Strasbourg Alsace"),
             ("GRE", "PAOK", "PAOK Saloniki"), ("GRE", "PAOK Thessaloniki FC", "PAOK"), ("GRE", "AEK", "AEK Athen"), ("GRE", "AEK Athens FC", "AEK Athen"),
             ("NED", "AZ", "AZ Alkmaar"), ("NED", "NEC", "NEC Nijmegen"), ("TUR", "Konyaspor", "Atiker Konyaspor"),
             ("TUR", "Gaziantep FK", "Gazişehir Gaziantep FK"), ("TUR", "Beşiktaş", "Beşiktaş JK"), ("POR", "SC Braga", "Sporting Braga"),
             ("CYP", "Paphos FC", "Pafos FC")]
for cc, x, y in real_same:
    assert reg.resolve(x, cc) == reg.resolve(y, cc), f"FAIL: {x!r} și {y!r} sunt ACELAȘI club"
# AS Monaco: etichetat (MCO) în CL, dar joacă în campionatul Franței -> UN singur club
assert reg.resolve("AS Monaco FC", "MCO") == reg.resolve("AS Monaco", "FRA") == "FRA:monaco"
real_distinct = [("FRA", "AC Ajaccio", "Gazélec FC Ajaccio"), ("FRA", "Paris FC", "Paris Saint-Germain"), ("SCO", "Dundee FC", "Dundee United"),
                 ("FRA", "Lille OSC", "RC Lens"), ("GRE", "PAOK", "AEK Athen")]
for cc, x, y in real_distinct:
    assert reg.resolve(x, cc) != reg.resolve(y, cc), f"FAIL: {x!r} și {y!r} sunt cluburi DIFERITE"
# aceeași denumire în țări diferite NU se unește (două "Dinamo")
assert reg.resolve("Dinamo Zagreb", "CRO") != reg.resolve("Dinamo Zagreb", "UNK")
# find(): fără țară, doar dacă e unic
assert reg.find("Arsenal FC") == reg.resolve("Arsenal", "ENG")
assert reg.find("Clubul Inexistent FC") is None
print("OK — perechi diferite rămân diferite, variantele aceluiași club se unesc (inclusiv cele găsite pe date reale: Lille, Lens, PAOK, AZ, Monaco…), `find` nu ghicește.\n")

print("5) Europa League / Conference League din openfootball: fișiere, primul sezon existent, sezoane lipsă (404) sărite, format german al fazelor")
EL_SAMPLE = """= UEFA Europa League 2022/23

# Date       Thu Sep 8 2022 - Wed May 31 2023 (265d)
# Teams      4
# Matches    5

▪ Gruppe G
  Thu Sep 8 2022
    18:45  FC Zürich (SUI)         v Arsenal FC (ENG)         1-2 (1-1)
           PSV Eindhoven (NED)     v FK Bodø/Glimt (NOR)      1-1 (0-1)

▪ Sechzehntelfinale
  Thu Feb 16 2023
    21:00  Arsenal FC (ENG)        v PSV Eindhoven (NED)      1-0 (0-0)
           FK Bodø/Glimt (NOR)     v FC Zürich (SUI)          2-1 (0-0)

▪ Final
  Wed May 31 2023
    21:00  Arsenal FC (ENG)        v FK Bodø/Glimt (NOR)      2-1 (1-0)
"""
df_el = ec.parse_footballtxt(EL_SAMPLE, "2022-23", "EL")
assert len(df_el) == 5 and set(df_el["Competition"]) == {"EL"}
st = dict(zip(df_el["Stage"], df_el["StageType"]))
assert st["Gruppe G"] == "league" and st["Sechzehntelfinale"] == "knockout" and st["Final"] == "knockout", st
assert (df_el.iloc[-1].FTHG, df_el.iloc[-1].FTAG) == (2, 1) and df_el.iloc[-1].Home == "Arsenal FC"
assert df_el["HomeCountry"].notna().all() and set(df_el["HomeCountry"]) <= {"SUI", "ENG", "NED", "NOR"}

import unittest.mock as _mock  # noqa: E402
requested = []


def _fake_fetch(url, cache_name, refresh=False, timeout=40):
    requested.append((url.rsplit("/", 2)[-2] + "/" + url.rsplit("/", 1)[-1], cache_name))
    if "/champions-league/" in url and url.endswith("el.txt") and "2022-23" in url:
        return EL_SAMPLE
    return None                                          # tot restul: 404


with _mock.patch.object(ec, "fetch_text", _fake_fetch):
    m_all, _reg = ec.load_matches(first_season=2011, last_season=2025, domestic=False, competitions=("CL", "EL", "ECL"))
assert set(m_all["Competition"]) == {"EL"} and len(m_all) == 5
el_files = sorted(f for f, _c in requested if f.endswith("el.txt"))
conf_files = sorted(f for f, _c in requested if f.endswith("conf.txt"))
assert el_files[0] == "2020-21/el.txt" and el_files[-1] == "2025-26/el.txt" and len(el_files) == 6, el_files        # EL există din 2020-21
assert conf_files[0] == "2021-22/conf.txt" and len(conf_files) == 5, conf_files                                    # ECL din 2021-22
assert ("2022-23/el.txt", "EL_2022-23.txt") in requested and ("2022-23/conf.txt", "ECL_2022-23.txt") in requested, "numele din cache trebuie să difere între competiții"
requested.clear()
with _mock.patch.object(ec, "fetch_text", _fake_fetch):
    try:
        ec.load_matches(first_season=2011, last_season=2025, domestic=False, competitions=("CL",))
    except RuntimeError:
        pass                                             # nu există meciuri în mock -> eroare așteptată; contează ce s-a cerut
assert not any(f.endswith(("el.txt", "conf.txt")) for f, _c in requested), "competitions=('CL',) nu trebuie să ceară EL/ECL"
print("OK — EL/ECL se parsează (Gruppe/Sechzehntelfinale/Final), cer fișierele de la primul sezon existent (EL 2020-21, ECL 2021-22), cache separat, `competitions` respectat.\n")

print("TOATE TESTELE european_cups AU TRECUT.")
