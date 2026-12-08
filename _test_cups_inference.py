"""
Teste offline pentru cups_inference.py + cups_players.py: rezultate recente din surse cu NUME DIFERITE,
dedupe, JSON football-data.org (cu prelungiri/penalty/echipe necunoscute), motorul, marcatorii, jurnalul.
Cazurile vin din ce se întâmplă REAL: 'Man City' vs 'Manchester City FC', două surse care raportează același meci
cu o zi diferență, `regularTime` la prelungiri, echipe cu nume necunoscut.
"""
import logging
import os
import tempfile

import numpy as np
import pandas as pd

import cups_inference as ci
import cups_model as cm
import cups_players as cp
import european_cups as ec

logging.disable(logging.CRITICAL)

print("=" * 70)
print("1) Nume din football-data.co.uk se leagă de cluburile din openfootball (nu apar dubluri)")
print("=" * 70)
OF = """\
= English Premier League 2025/26
▪ Regular Season - 1
Fri Aug 15 2025
  19:00   Manchester City FC  2-1 (1-0)  Manchester United FC
Sat Aug 16
  14:00   Nottingham Forest FC  1-1 (0-0)  Brighton & Hove Albion FC
                  (Chris WOOD 10'; Danny WELBECK 70')
"""
df_of = ec.parse_footballtxt(OF, "2025-26", "LEAGUE_ENG", default_country="ENG")
reg = ec.ClubRegistry()
df_of["HomeId"] = [reg.resolve(n, "ENG") for n in df_of["Home"]]
df_of["AwayId"] = [reg.resolve(n, "ENG") for n in df_of["Away"]]
n_before = len(reg.all_ids())
rep = ci.bridge_team_mapping(reg)
assert rep["linked"] >= 4, rep
CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR
E0,15/08/2025,20:00,Man City,Man United,2,1,H
E0,16/08/2025,15:00,Nott'm Forest,Brighton,1,1,D
E0,23/08/2025,15:00,Man United,Brighton,0,3,A
E0,30/08/25,15:00,Man City,Nott'm Forest,,,
E0,31/08/2025,15:00,Cosmic FC,Man City,0,4,A
"""
extra, new = ci.parse_fd_couk_csv(CSV, "ENG", reg)
assert len(extra) == 4, len(extra)                                 # rândul fără scor (meci viitor) NU intră
ids = set(extra["HomeId"]) | set(extra["AwayId"])
assert reg.find("Manchester City FC") in ids and reg.find("Manchester United FC") in ids
assert reg.find("Brighton & Hove Albion FC") in ids and reg.find("Nottingham Forest FC") in ids
assert new == ["ENG:cosmic"], new                                   # DOAR clubul cu adevărat necunoscut e creat (și raportat)
assert len(reg.all_ids()) == n_before + 1
print("OK — 'Man City'/'Man United'/'Nott'm Forest'/'Brighton' -> aceleași ID-uri; clubul necunoscut e raportat, nu ascuns.\n")

print("=" * 70)
print("2) Deduplicare: același meci raportat de două surse (±1 zi) nu se numără de două ori")
print("=" * 70)
merged, added = ci.merge_matches(df_of, extra)
assert added == 2, added          # City-United și Forest-Brighton există deja în openfootball; rămân 2 noi
assert len(merged) == len(df_of) + 2
again, added2 = ci.merge_matches(merged, extra)
assert added2 == 0 and len(again) == len(merged), "FAIL: a doua îmbinare ar trebui să nu adauge nimic"
shifted = extra.copy()
shifted["Date"] = shifted["Date"] + pd.Timedelta(days=1)
_, added3 = ci.merge_matches(merged, shifted)
assert added3 == 0, "FAIL: același meci cu data +1 zi (fus orar) trebuie recunoscut ca duplicat"
print("OK — 2 noi adăugate, a doua rulare adaugă 0, data decalată cu o zi tot e duplicat.\n")

print("=" * 70)
print("3) JSON football-data.org: 90 de minute la prelungiri, viitoare, nume necunoscute, echipe nedefinite")
print("=" * 70)
reg3 = ec.ClubRegistry()
for n, c in (("Real Madrid CF", "ESP"), ("Arsenal FC", "ENG"), ("FC Bayern München", "GER"), ("Paris Saint-Germain FC", "FRA"),
             ("Liverpool FC", "ENG"), ("Inter", "ITA")):
    reg3.resolve(n, c)
js = {"matches": [
    {"utcDate": "2026-10-20T19:00:00Z", "status": "FINISHED", "stage": "LEAGUE_STAGE", "matchday": 3,
     "homeTeam": {"name": "Real Madrid CF"}, "awayTeam": {"name": "Arsenal FC"},
     "score": {"duration": "REGULAR", "fullTime": {"home": 2, "away": 1}}},
    {"utcDate": "2027-03-10T20:00:00Z", "status": "FINISHED", "stage": "LAST_16",
     "homeTeam": {"name": "FC Bayern München"}, "awayTeam": {"name": "Paris Saint-Germain FC"},
     "score": {"duration": "EXTRA_TIME", "fullTime": {"home": 3, "away": 2}, "regularTime": {"home": 2, "away": 2}}},
    {"utcDate": "2027-03-11T20:00:00Z", "status": "FINISHED", "stage": "LAST_16",
     "homeTeam": {"name": "Liverpool FC"}, "awayTeam": {"name": "Inter"},
     "score": {"duration": "PENALTY_SHOOTOUT", "fullTime": {"home": 5, "away": 4}}},          # fără regularTime -> nu inventăm scorul
    {"utcDate": "2026-10-21T19:00:00Z", "status": "TIMED", "stage": "LEAGUE_STAGE", "matchday": 3,
     "homeTeam": {"name": "Inter"}, "awayTeam": {"name": "FC Kairat"}, "score": {}},
    {"utcDate": "2026-10-21T19:00:00Z", "status": "SCHEDULED", "stage": "LEAGUE_STAGE", "matchday": 3,
     "homeTeam": {"name": "Liverpool FC"}, "awayTeam": {"name": "Arsenal FC"}, "score": {}},
    {"utcDate": "2026-10-22T19:00:00Z", "status": "POSTPONED", "stage": "LEAGUE_STAGE",
     "homeTeam": {"name": "Liverpool FC"}, "awayTeam": {"name": "Inter"}, "score": {}},
    {"utcDate": "2027-04-01T19:00:00Z", "status": "SCHEDULED", "stage": "QUARTER_FINALS",
     "homeTeam": {"name": None}, "awayTeam": {"name": None}, "score": {}},
]}
js_live = {"matches": [
    {"utcDate": "2026-12-08T17:45:00Z", "status": "TIMED", "stage": "LEAGUE_STAGE", "matchday": 6,
     "homeTeam": {"name": "Arsenal FC"}, "awayTeam": {"name": "Inter"}, "score": {}},
    {"utcDate": "2026-12-08T20:00:00Z", "status": "IN_PLAY", "stage": "LEAGUE_STAGE", "matchday": 6,
     "homeTeam": {"name": "Real Madrid CF"}, "awayTeam": {"name": "Liverpool FC"}, "score": {"fullTime": {"home": 1, "away": 0}}},
    {"utcDate": "2026-12-09T20:00:00Z", "status": "PAUSED", "stage": "LEAGUE_STAGE", "matchday": 6,
     "homeTeam": {"name": "Liverpool FC"}, "awayTeam": {"name": "Arsenal FC"}, "score": {}},
]}
_, upcoming_l, _r = ci.parse_fdorg_cl(js_live, reg3)
_k = {(r.Home, r.Away): r.Kickoff for r in upcoming_l.itertuples(index=False)}
assert _k[("Arsenal FC", "Inter")] == pd.Timestamp("2026-12-08 18:45"), "ora Europei Centrale (iarna UTC+1), ca în CSV-ul european"
assert _k[("Real Madrid CF", "Liverpool FC")] == pd.Timestamp("2026-12-08 21:00") and ("Liverpool FC", "Arsenal FC") in _k, "IN_PLAY / PAUSED rămân pe pagină"
assert len(upcoming_l) == 3 and set(upcoming_l["Date"]) == {pd.Timestamp("2026-12-08"), pd.Timestamp("2026-12-09")}
_, up_pp, _r2 = ci.parse_fdorg_cl({"matches": [js["matches"][5]]}, reg3)
assert len(up_pp) == 0, "POSTPONED nu intră în program"
played, upcoming, rep3 = ci.parse_fdorg_cl(js, reg3)
assert len(played) == 2 and rep3["skipped_without_90min_score"] == 1, rep3
r = played[played["Home"] == "FC Bayern München"].iloc[0]
assert (r.FTHG, r.FTAG) == (2, 2) and r.StageType == "knockout" and r.Stage == "Round of 16", r.to_dict()
assert played[played["Home"] == "Real Madrid CF"].iloc[0].Stage == "League, Matchday 3"
assert len(upcoming) == 2 and rep3["unresolved_names"] == ["FC Kairat"], (len(upcoming), rep3)
print("OK — prelungiri: scor la 90' (2-2, nu 3-2); penalty fără regularTime e sărit; 'FC Kairat' raportat ca nerecunoscut; POSTPONED/fără echipe ignorate.\n")

print("=" * 70)
print("4) CSV propriu de rezultate")
print("=" * 70)
csv_text = "Date,Home,Away,FTHG,FTAG,Stage\n2026-10-21,Liverpool FC,Arsenal FC,1,0,League phase\n2026-10-21,Real Madrid CF,Necunoscut FC,3,0,\n"
got, rep4 = ci.parse_results_csv(csv_text, reg3)
assert len(got) == 1 and rep4["unknown_names"] == ["Necunoscut FC"], rep4
print("OK\n")

print("=" * 70)
print("5) Marcatori: autogol exclus, absențe redistribuie, fără scurgeri, club fără date = gol")
print("=" * 70)
recs = []
d0 = pd.Timestamp("2025-09-01")
for i in range(10):
    # echipa T: SMITH marchează de 2 ori din 3 goluri în meciurile pare; JONES în cele impare; un autogol al advers.
    hs = [dict(player="SMITH", minute="10", kind="goal"), dict(player="SMITH", minute="50", kind="pen"), dict(player="JONES", minute="70", kind="goal")] if i % 2 == 0 \
        else [dict(player="JONES", minute="20", kind="goal"), dict(player="OPP", minute="30", kind="og")]
    recs.append(dict(Date=d0 + pd.Timedelta(days=7 * i), Competition="LEAGUE_ENG", Home="T", Away=f"X{i}", HomeId="ENG:t",
                     AwayId=f"ENG:x{i}", FTHG=len(hs), FTAG=0, HomeScorers=hs, AwayScorers=[]))
recs.append(dict(Date=d0 + pd.Timedelta(days=90), Competition="LEAGUE_ENG", Home="T", Away="Z", HomeId="ENG:t", AwayId="ENG:z",
                 FTHG=2, FTAG=0, HomeScorers=[], AwayScorers=[]))                      # meci FĂRĂ marcatori înregistrați -> ignorat
mm = ci.make_match_rows(recs)
pm = cp.PlayerModel(mm, half_life_days=float("inf"), shrink_k=1.0)
when = d0 + pd.Timedelta(days=100)
tab = pm.scorer_table("ENG:t", when, lam_team=2.0)
assert list(tab["Player"][:2]) == ["SMITH", "JONES"] or list(tab["Player"][:2]) == ["JONES", "SMITH"]
assert "OPP" not in set(tab["Player"]), "FAIL: autogolul a fost atribuit jucătorului"
smith = tab[tab.Player == "SMITH"].iloc[0]
assert smith.TotalGoals == 10 and smith.Pen_taker, smith.to_dict()          # 5 meciuri x 2 goluri
tab_abs = pm.scorer_table("ENG:t", when, lam_team=2.0, absent=["smith"])
assert "SMITH" not in set(tab_abs["Player"])
assert tab_abs[tab_abs.Player == "JONES"].iloc[0].P_score > tab[tab.Player == "JONES"].iloc[0].P_score, "FAIL: absența lui SMITH ar trebui să crească cota lui JONES"
assert pm.scorer_table("ENG:t", when, 3.0).P_score.max() > tab.P_score.max()           # mai multe goluri așteptate -> probabilități mai mari
assert pm.scorer_table("ENG:t", d0 + pd.Timedelta(days=1), 2.0).empty, "FAIL: fără istoric înainte de dată trebuie să fie gol"
assert pm.scorer_table("ENG:necunoscut", when, 2.0).empty and not pm.has_data("ENG:necunoscut")
assert (tab["P_score"].between(0, 1)).all()
# nr. meciurilor cu marcatori ia în calcul doar cele complete
assert len(pm.team_dates["ENG:t"]) == 10
print("OK\n")

print("=" * 70)
print("6) Motorul CupEngine pe date sintetice: predicție, explicație (ultimele 5, H2H, marcatori), avertismente, jurnal")
print("=" * 70)
rng = np.random.default_rng(5)
clubs = [f"ENG:club{i:02d}" for i in range(8)]
recs = []
for s in range(4):
    base = pd.Timestamp("2022-08-10") + pd.Timedelta(days=365 * s)
    for rnd in range(14):
        perm = rng.permutation(8)
        for k in range(0, 8, 2):
            h, a = clubs[perm[k]], clubs[perm[k + 1]]
            recs.append(dict(Date=base + pd.Timedelta(days=7 * rnd), Competition="LEAGUE_ENG" if rnd % 2 else "CL", Home=h, Away=a,
                             HomeId=h, AwayId=a, FTHG=int(rng.poisson(1.5)), FTAG=int(rng.poisson(1.2)),
                             HomeScorers=[dict(player=f"P{perm[k]}", minute="5", kind="goal")] * 0, AwayScorers=[]))
M = ci.make_match_rows(recs)
reg5 = ec.ClubRegistry()
for c in clubs:
    reg5.resolve(c.split(":")[1], "ENG")
M["HomeId"] = [reg5.resolve(c.split(":")[1], "ENG") for c in M["Home"]]
M["AwayId"] = [reg5.resolve(c.split(":")[1], "ENG") for c in M["Away"]]
eng = ci.CupEngine(M, reg5, today=pd.Timestamp("2026-10-21"))
cid_a, cid_b = reg5.find("club00"), reg5.find("club01")
row = eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"))
assert abs(row.ProbHome + row.ProbDraw + row.ProbAway - 1) < 1e-9
assert abs(row.FairOddsHome - 1 / row.ProbHome) < 0.01 and abs(row.P_1X - (row.ProbHome + row.ProbDraw)) < 1e-9
assert row.ConfidenceLabel
ex = eng.explain(row)
assert 0 < len(ex["last5_home"]) <= 5 and len(ex["last5_away"]) <= 5
dates = [g["date"] for g in ex["last5_home"]]
assert dates == sorted(dates, reverse=True), "ultimele 5 trebuie să fie în ordine descrescătoare (cel mai recent primul)"
assert ex["h2h"]["n"] == ex["h2h"]["home_w"] + ex["h2h"]["draws"] + ex["h2h"]["home_l"]
assert any("zile" in w for w in ex["warnings"]), "datele se opresc în 2025 -> trebuie avertisment de date vechi"
assert ex["players_home"].empty and "fără date" in ex["players_note"][cid_a]
fresh = eng.data_freshness()
assert set(fresh["Competition"]) == {"CL", "LEAGUE_ENG"} and (fresh["Zile_in_urma"] > 300).all()
choices = eng.club_choices(since="2020-01-01")
assert len(choices) == 8 and all(isinstance(t, tuple) for t in choices)
assert eng.set_absences("club00, P1\nclubul_inexistent, Q\n# comentariu\n") == ["clubul_inexistent, Q"] and eng.absences[cid_a] == {"P1"}
# meci din trecut -> avertisment de scurgere
past = eng.predict_one(cid_a, cid_b, pd.Timestamp("2024-01-01"))
assert any("scurgeri" in w for w in eng.explain(past)["warnings"])

with tempfile.TemporaryDirectory() as td:
    lg = os.path.join(td, "log.csv")
    preds = eng.predict(pd.DataFrame([dict(Date=pd.Timestamp("2025-09-20"), HomeId=cid_a, AwayId=cid_b, Stage="League, Matchday 1")]))
    assert ci.append_to_log(preds, lg) == 1
    assert ci.append_to_log(preds, lg) == 1, "FAIL: aceeași predicție repetată ar trebui să înlocuiască, nu să dubleze"
    out = ci.resolve_log(lg, M)             # niciun meci real în ±1 zi -> rămâne nerezolvat
    assert out["resolved"] == 0 and out["pending"] == 1
    # adaug un rezultat real la ±1 zi și verific acuratețea
    real = M.sort_values("Date").iloc[:1].copy()
    real["Date"] = pd.Timestamp("2025-09-21")
    real["HomeId"], real["AwayId"], real["FTHG"], real["FTAG"] = cid_a, cid_b, 2, 0
    out = ci.resolve_log(lg, pd.concat([M, real], ignore_index=True))
    assert out["resolved"] == 1 and out["accuracy"] in (0.0, 1.0) and out["log_loss"] > 0, out
print("OK — predicție, explicație (ordine corectă), avertismente (date vechi, meci din trecut), absențe, jurnal cu rezolvare pe rezultate reale.\n")

print("=" * 70)
print("7) Raportul de construire e lizibil și scoate la suprafață problemele")
print("=" * 70)
lines = ci.summarize_report({
    "openfootball_last_dates": {"CL": "2026-05-30"}, "bridge": {"linked": 130, "unlinked": ["x"]},
    "fd_couk": {"ENG": {"rows": 40, "new_clubs_created": ["ENG:cosmic"]}, "ESP": {"error": "ConnectionError: blocked"}},
    "fd_couk_added": 12, "fdorg_cl": {"played": 5, "upcoming": 9, "unresolved_names": ["FC Kairat"], "skipped_without_90min_score": 1},
    "fdorg_added": 5, "results_csv": {"rows": 2, "unknown_names": ["Foo"]}, "matches_added_total": 17})
txt = "\n".join(lines)
for needle in ("ESP: EȘUAT", "CLUBURI NOI", "ENG:cosmic", "NUME NERECUNOSCUTE", "FC Kairat", "Foo", "total meciuri adăugate peste openfootball: 17"):
    assert needle in txt, needle
print("OK\n")
print("=" * 70)
print("8) Avertisment când niciun club din meci nu are campionat în date")
print("=" * 70)
reg8 = ec.ClubRegistry()
ids8 = [reg8.resolve(n, c) for n, c in (("Dom A", "ENG"), ("Dom B", "ENG"), ("Cup X", "KAZ"), ("Cup Y", "CYP"))]
recs8 = []
for i in range(40):
    d = pd.Timestamp("2025-08-01") + pd.Timedelta(days=5 * i)
    recs8.append(dict(Date=d, Competition="LEAGUE_ENG", Home="a", Away="b", HomeId=ids8[0], AwayId=ids8[1], FTHG=1, FTAG=i % 3))
    recs8.append(dict(Date=d + pd.Timedelta(days=1), Competition="CL", Home="x", Away="a", HomeId=ids8[2], AwayId=ids8[0], FTHG=0, FTAG=2, Stage="League, Matchday 1"))
    recs8.append(dict(Date=d + pd.Timedelta(days=2), Competition="CL", Home="y", Away="a", HomeId=ids8[3], AwayId=ids8[0], FTHG=0, FTAG=1, Stage="League, Matchday 1"))
eng8 = ci.CupEngine(ci.make_match_rows(recs8), reg8, today=pd.Timestamp("2026-01-10"))
assert ids8[2] not in eng8.domestic_clubs and ids8[0] in eng8.domestic_clubs
w_none = eng8.explain(eng8.predict_one(ids8[2], ids8[3], pd.Timestamp("2026-01-10")))["warnings"]
assert any("Niciunul dintre cluburi" in w for w in w_none), w_none
w_one = eng8.explain(eng8.predict_one(ids8[2], ids8[0], pd.Timestamp("2026-01-10")))["warnings"]
assert not any("Niciunul dintre cluburi" in w for w in w_one)
print("OK\n")
print("=" * 70)
print("9) Registrul de competiții: nume -> cheie, tip, etichete de încredere diferite pentru campionat și cupă")
print("=" * 70)
assert list(ci.COMPETITIONS)[0] == "CL" and ci.TOP5_KEYS == ["LEAGUE_ENG", "LEAGUE_ESP", "LEAGUE_ITA", "LEAGUE_GER", "LEAGUE_FRA"]
for txt_, key_ in (("Premier League", "LEAGUE_ENG"), ("pl", "LEAGUE_ENG"), (" La Liga ", "LEAGUE_ESP"), ("SERIE A", "LEAGUE_ITA"),
                   ("bundesliga", "LEAGUE_GER"), ("Ligue 1", "LEAGUE_FRA"), ("CL", "CL"), ("league_eng", "LEAGUE_ENG"), ("Champions League", "CL")):
    assert ci.competition_from_text(txt_) == key_, (txt_, ci.competition_from_text(txt_))
for bad in ("Round of 16", "Eredivisie", "", None, "0-2"):
    assert ci.competition_from_text(bad) is None, bad
assert ci.is_league("LEAGUE_FRA") and not ci.is_league("CL")
# etichetele vin din calibrarea reală și NU au voie să se desprindă de ea: le comparăm cu cups_backtest_summary.json
import json as _json   # noqa: E402
_J = _json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cups_backtest_summary.json"), encoding="utf-8"))
for _kind, _cal in (("cup", _J["calibration"]), ("league", _J["leagues"]["calibration"]), ("euro2", _J["extra_cups"]["pooled_calibration"])):
    assert len(_cal) == 5 == len(ci.CONFIDENCE_LABELS[_kind]), (_kind, len(_cal))
    assert list(ci.CONFIDENCE_LABELS[_kind]) == [f"~{100 * c['hit']:.0f}%" for c in _cal], \
        f"etichetele '{_kind}' nu mai corespund cu JSON-ul de backtest: rulează _check_real_cups_data.py și actualizează CONFIDENCE_LABELS"
# la aceeași încredere diferă între cupă, campionat și EL/ECL; fiecare etichetă apare în textul întors
for _kind in ci.CONFIDENCE_LABELS:
    for _conf, _i in ((0.35, 0), (0.45, 1), (0.55, 2), (0.65, 3), (0.75, 4)):
        _txt = ci.confidence_label(_conf, _kind)
        assert ci.CONFIDENCE_LABELS[_kind][_i] in _txt, (_kind, _conf, _txt)
assert ci.confidence_label(0.55, "cup") != ci.confidence_label(0.55, "league") != ci.confidence_label(0.55, "euro2")
assert ci.confidence_label(0.55) == ci.confidence_label(0.55, "cup"), "implicit = cupă (compatibil cu versiunea veche)"
print("OK\n")

print("=" * 70)
print("10) JSON football-data.org pentru un CAMPIONAT: etapă, Competition, nume căutate întâi în țara ligii")
print("=" * 70)
reg10 = ec.ClubRegistry()
rc_esp, rc_arg = reg10.resolve("Racing Club", "ESP"), reg10.resolve("Racing Club", "ARG")      # același nume, țări diferite
assert rc_esp != rc_arg
val = reg10.resolve("Valencia CF", "ESP")
reg10.resolve("Arsenal FC", "ENG")
js10 = {"matches": [
    {"utcDate": "2026-10-18T19:00:00Z", "status": "FINISHED", "stage": "REGULAR_SEASON", "matchday": 9,
     "homeTeam": {"name": "Racing Club"}, "awayTeam": {"name": "Valencia CF"},
     "score": {"duration": "REGULAR", "fullTime": {"home": 1, "away": 3}}},
    {"utcDate": "2026-10-25T19:00:00Z", "status": "TIMED", "stage": "REGULAR_SEASON", "matchday": 10,
     "homeTeam": {"name": "Valencia CF"}, "awayTeam": {"name": "Racing Club"}, "score": {}},
    {"utcDate": "2026-10-26T19:00:00Z", "status": "SCHEDULED", "stage": "REGULAR_SEASON", "matchday": 10,
     "homeTeam": {"name": "Valencia CF"}, "awayTeam": {"name": "Promovata FC"}, "score": {}},
    {"utcDate": "2026-10-19T19:00:00Z", "status": "FINISHED", "stage": "REGULAR_SEASON", "matchday": 9,
     "homeTeam": {"name": "Valencia CF"}, "awayTeam": {"name": "Racing Club"}, "score": {"duration": "REGULAR", "fullTime": {"home": None, "away": None}}},
]}
pl10, up10, rep10 = ci.parse_fdorg_matches(js10, reg10, "LEAGUE_ESP")
assert len(pl10) == 1 and rep10["skipped_without_90min_score"] == 1, rep10
r10 = pl10.iloc[0]
assert r10.Competition == "LEAGUE_ESP" and r10.StageType == "league" and r10.Stage == "Matchday 9" and (r10.FTHG, r10.FTAG) == (1, 3)
assert r10.HomeId == rc_esp, "FAIL: numele trebuie căutat întâi în țara campionatului (ESP), nu în altă țară cu același nume"
assert len(up10) == 2 and set(up10["Competition"]) == {"LEAGUE_ESP"} and rep10["unresolved_names"] == ["Promovata FC"], (len(up10), rep10)
assert up10.iloc[0].HomeId == val and up10.iloc[0].AwayId == rc_esp and pd.isna(up10.iloc[1].AwayId)
# un nume care există DOAR într-o altă țară nu se atribuie campionatului (ar crea un meci cu clubul greșit)
reg10.resolve("River Plate", "ARG")
_pl, _up, rep10b = ci.parse_fdorg_matches({"matches": [
    {"utcDate": "2026-10-25T19:00:00Z", "status": "TIMED", "matchday": 10, "homeTeam": {"name": "Valencia CF"}, "awayTeam": {"name": "River Plate"}, "score": {}}]},
    reg10, "LEAGUE_ESP")
assert rep10b["unresolved_names"] == ["River Plate"] and pd.isna(_up.iloc[0].AwayId), rep10b
# vechiul nume rămâne valabil
pl_old, _u, _r = ci.parse_fdorg_cl({"matches": []}, reg10)
assert len(pl_old) == 0
print("OK — Matchday 9, Competition=LEAGUE_ESP, homonimul din ARG ignorat, 'Promovata FC' raportat nerecunoscut, scor lipsă sărit.\n")

print("=" * 70)
print("11) CupEngine.build cu football-data.org (mock): CL + campionate, eșec izolat pe o competiție, rapoarte, viitoare")
print("=" * 70)
from unittest import mock   # noqa: E402

import requests   # noqa: E402

M11 = M.copy()
calls = []


def _fake_get(url, headers=None, params=None, timeout=None):
    code = url.rstrip("/").split("/")[-2]
    calls.append((code, (headers or {}).get("X-Auth-Token")))

    class R:
        def raise_for_status(self):
            if code == "PD":
                raise requests.ConnectionError("blocat")

        def json(self):
            if code == "PL":
                return {"matches": [
                    {"utcDate": "2026-10-17T14:00:00Z", "status": "FINISHED", "matchday": 8, "homeTeam": {"name": "club02"}, "awayTeam": {"name": "club03"},
                     "score": {"duration": "REGULAR", "fullTime": {"home": 2, "away": 2}}},
                    {"utcDate": "2026-10-24T14:00:00Z", "status": "TIMED", "matchday": 9, "homeTeam": {"name": "club04"}, "awayTeam": {"name": "club05"}, "score": {}}]}
            if code == "CL":
                return {"matches": [{"utcDate": "2026-10-21T19:00:00Z", "status": "SCHEDULED", "stage": "LEAGUE_STAGE", "matchday": 3,
                                     "homeTeam": {"name": "club00"}, "awayTeam": {"name": "club01"}, "score": {}}]}
            return {"matches": []}
    return R()


with mock.patch.object(ci.ec, "load_matches", return_value=(M11, reg5)), mock.patch.object(ci, "bridge_team_mapping", return_value={}), \
        mock.patch.object(requests, "get", _fake_get):
    eng11 = ci.CupEngine.build(fd_couk=False, fdorg_key="SECRET", today=pd.Timestamp("2026-10-21"))
assert sorted(c for c, _k in calls) == sorted(c["fdorg"] for c in ci.COMPETITIONS.values() if c["fdorg"]), calls
assert not any(c in ("EL", "ECL", "UEL", "UECL") for c, _k in calls), "EL/ECL nu sunt în planul gratuit football-data.org: nu trebuie cerute"
assert "EL" not in eng11.report["fdorg"] and "ECL" not in eng11.report["fdorg"], eng11.report["fdorg"]
assert all(k == "SECRET" for _c, k in calls), "cheia trebuie trimisă ca X-Auth-Token"
fd11 = eng11.report["fdorg"]
assert fd11["LEAGUE_ENG"]["played"] == 1 and fd11["LEAGUE_ENG"]["added"] == 1 and "error" in fd11["LEAGUE_ESP"], fd11
assert fd11["CL"]["upcoming"] == 1 and fd11["LEAGUE_ITA"]["played"] == 0
assert eng11.report["fdorg_added"] == 1 and len(eng11.matches) == len(M11) + 1
assert set(eng11.upcoming["Competition"]) == {"CL", "LEAGUE_ENG"} and len(eng11.upcoming) == 2
new_row = eng11.matches[(eng11.matches["Date"] == pd.Timestamp("2026-10-17")) & (eng11.matches["Competition"] == "LEAGUE_ENG")]
assert len(new_row) == 1 and (new_row.iloc[0].FTHG, new_row.iloc[0].FTAG) == (2, 2)
txt11 = "\n".join(ci.summarize_report(eng11.report))
assert "football-data.org (Premier League): 1 jucate, 1 viitoare" in txt11 and "football-data.org (La Liga): EȘUAT" in txt11 and "noi în model: 1" in txt11, txt11
# raport în formatul vechi (doar CL) încă se afișează
assert "football-data.org (Champions League): 2 jucate" in "\n".join(ci.summarize_report({"fdorg_cl": {"played": 2, "upcoming": 0}}))
# starea pentru pagină + jurnalul build_site: cheia a existat, CL a mers, La Liga a eșuat (rețea), fără nume nerecunoscute
assert eng11.report["fdorg_key"] is True
st11 = ci.fdorg_status(eng11.report)
assert st11["key"] is True and st11["comps"]["CL"]["ok"] and st11["comps"]["CL"]["upcoming"] == 1 and st11["comps"]["CL"]["n_unresolved"] == 0, st11
assert st11["comps"]["LEAGUE_ESP"]["ok"] is False and "rețea" in st11["comps"]["LEAGUE_ESP"]["msg"], st11["comps"]["LEAGUE_ESP"]
ln11 = "\n".join(ci.fdorg_lines(eng11.report))
assert "football-data.org Champions League: 0 jucate, 1 de jucat" in ln11 and "football-data.org La Liga: EȘUAT" in ln11 and "SECRET" not in ln11, ln11
# FĂRĂ cheie: niciun apel, raportul spune clar că Champions League nu are altă sursă (nu o sare pe tăcute)
calls_nk = []


def _no_call(*a, **k):
    calls_nk.append(a)
    raise AssertionError("fără cheie nu trebuie făcută nicio cerere către football-data.org")


with mock.patch.object(ci.ec, "load_matches", return_value=(M11, reg5)), mock.patch.object(ci, "bridge_team_mapping", return_value={}), \
        mock.patch.object(requests, "get", _no_call):
    eng_nk = ci.CupEngine.build(fd_couk=False, fdorg_key="", today=pd.Timestamp("2026-10-21"))
assert not calls_nk and eng_nk.report["fdorg_key"] is False and "fdorg" not in eng_nk.report and len(eng_nk.upcoming) == 0
assert ci.fdorg_status(eng_nk.report) == dict(key=False, comps={}, cl_until=None)
ln_nk = ci.fdorg_lines(eng_nk.report)
assert len(ln_nk) == 1 and "FĂRĂ CHEIE" in ln_nk[0] and "FOOTBALL_DATA_ORG_KEY" in ln_nk[0] and "Champions League" in ln_nk[0], ln_nk
assert any("FĂRĂ CHEIE" in x for x in ci.summarize_report(eng_nk.report))
# fără cheie, dar CSV-ul european acoperă Champions League: mesajul spune până când și că eliminatoriile nu au sursă (nu «nu va avea meciuri»)
rep_nk_csv = dict(eng_nk.report, euro_csv=dict(by_competition=dict(CL=dict(played=90, upcoming=54, last_played="2026-11-25", next_date="2026-12-08", last_date="2027-01-27"))))
assert ci.fdorg_status(rep_nk_csv) == dict(key=False, comps={}, cl_until="2027-01-27")
ln_nk2 = ci.fdorg_lines(rep_nk_csv)
assert len(ln_nk2) == 1 and "europa_2026_27.csv" in ln_nk2[0] and "2027-01-27" in ln_nk2[0] and "NU va avea" not in ln_nk2[0] and "eliminatoriile" in ln_nk2[0], ln_nk2
assert any("europa_2026_27.csv" in x and "2027-01-27" in x for x in ci.summarize_report(rep_nk_csv))
assert ci.fdorg_status({}) is None and ci.fdorg_status(None) is None and ci.fdorg_lines({"euro_csv": {}}) == [], "motor offline / de test: nu s-a încercat, nu apare nimic"
# mesaje pe cod HTTP (cheia nu apare nicăieri)
for err, want in (("HTTPError: 403 Client Error: Forbidden for url: https://api.football-data.org/v4/competitions/CL/matches?season=2026", "403"),
                  ("HTTPError: 429 Client Error: Too Many Requests", "10 pe minut"), ("HTTPError: 401 Client Error: Unauthorized", "nu e recunoscută"),
                  ("HTTPError: 404 Client Error", "nu există"), ("HTTPError: 503 Server Error", "503"), ("ReadTimeout: timed out", "rețea")):
    msg = ci._fdorg_reason(err)
    assert want in msg and "SECRET" not in msg, (err, msg)
# unresolved: primele 8 + numărul total
big = ci.fdorg_status({"fdorg_key": True, "fdorg": {"CL": {"played": 3, "upcoming": 9, "unresolved_names": [f"Club {i}" for i in range(12)]}}})
assert big["comps"]["CL"]["n_unresolved"] == 12 and len(big["comps"]["CL"]["unresolved"]) == 8
print("OK — football-data.org: cu cheie (CL ok, un campionat eșuat cu motiv), fără cheie (nicio cerere, linie clară), mesaje pe cod HTTP, nume nerecunoscute.\n")
print("OK — 6 cereri (CL+5 ligi) cu cheia în antet; La Liga eșuează fără să strice restul; meciul PL intră o singură dată; viitoarele au Competition.\n")

print("=" * 70)
print("12) Predicție de campionat: competiție, fără faze/tur-retur, etichetă de încredere de campionat, listă de cluburi, deducere, jurnal")
print("=" * 70)
lg_row = eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), competition="LEAGUE_ENG")
assert lg_row.Competition == "LEAGUE_ENG" and not lg_row.IsLeg2 and abs(lg_row.ProbHome + lg_row.ProbDraw + lg_row.ProbAway - 1) < 1e-9
assert row.Competition == "CL", "fără `competition` comportamentul vechi: CL"
lg_ko = eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), stage="Round of 16", leg1_gd=-3, competition="LEAGUE_ENG")
assert lg_ko.ProbHome == lg_row.ProbHome and lg_ko.Stage == "Matchday" and not lg_ko.IsLeg2, "într-un campionat faza și turul se ignoră"
assert lg_row.ConfidenceLabel == ci.confidence_label(lg_row.Confidence, "league") and row.ConfidenceLabel == ci.confidence_label(row.Confidence, "cup")
try:
    eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), competition="LEAGUE_NED")
    raise AssertionError("FAIL: competiție necunoscută trebuia respinsă")
except ValueError as exc:
    assert "LEAGUE_NED" in str(exc)
lg_ex = eng.explain(lg_row)
assert not any("Niciunul dintre cluburi" in w for w in lg_ex["warnings"]) and lg_ex["h2h"]["n"] >= 0 and len(lg_ex["last5_home"]) == 5
# prezicerea mai multor meciuri cu competiții mixte într-un singur tabel
mixed = eng.predict(pd.DataFrame([
    dict(Date=pd.Timestamp("2026-10-21"), Competition="CL", HomeId=cid_a, AwayId=cid_b, Stage="League, Matchday 3"),
    dict(Date=pd.Timestamp("2026-10-21"), Competition="LEAGUE_ENG", HomeId=cid_a, AwayId=cid_b, Stage="Matchday")]))
assert list(mixed["Competition"]) == ["CL", "LEAGUE_ENG"]
assert mixed.loc[0, "ConfidenceLabel"] == ci.confidence_label(mixed.loc[0, "Confidence"], "cup") and \
    mixed.loc[1, "ConfidenceLabel"] == ci.confidence_label(mixed.loc[1, "Confidence"], "league")
# lista de cluburi: campionat = sezonul curent; viitoarele adaugă promovatele
ch_lg = eng.club_choices("LEAGUE_ENG")
assert len(ch_lg) == 8 and all(lbl.endswith("(ENG)") for lbl, _c in ch_lg)
eng_up = ci.CupEngine(M, reg5, today=pd.Timestamp("2026-10-21"))
newbie = reg5.resolve("Newbie Town", "ENG")
eng_up.upcoming = pd.DataFrame([dict(Date=pd.Timestamp("2026-10-24"), Competition="LEAGUE_ENG", HomeId=newbie, AwayId=cid_a)])
assert len(eng_up.club_choices("LEAGUE_ENG")) == 9 and any(c == newbie for _l, c in eng_up.club_choices("LEAGUE_ENG")), "promovata din meciurile viitoare trebuie să apară"
assert eng.club_choices("LEAGUE_ESP") == [], "niciun meci ESP în date -> listă goală, nu cluburi din altă țară"
# deducerea competiției din cluburi
assert eng.infer_competition("ENG:club00", "ENG:club01")[0] == "LEAGUE_ENG"
assert eng.infer_competition("ENG:club00", "ENG:club01", "Round of 16")[0] == "CL"
assert eng.infer_competition("ENG:club00", "ENG:club01", "League, Matchday")[0] == "LEAGUE_ENG"
assert eng.infer_competition("ENG:club00", "ESP:real")[0] == "CL"
none_c, why = eng.infer_competition("KAZ:a", "KAZ:b")
assert none_c is None and "KAZ" in why
# jurnal cu competiția + acuratețe pe competiții
with tempfile.TemporaryDirectory() as td:
    lg = os.path.join(td, "log2.csv")
    p2 = eng.predict(pd.DataFrame([
        dict(Date=pd.Timestamp("2025-09-20"), Competition="LEAGUE_ENG", HomeId=cid_a, AwayId=cid_b, Stage="Matchday"),
        dict(Date=pd.Timestamp("2025-09-27"), Competition="CL", HomeId=cid_b, AwayId=cid_a, Stage="League, Matchday 1")]))
    assert ci.append_to_log(p2, lg) == 2
    saved = pd.read_csv(lg, dtype=str)
    assert list(saved["Competition"]) == ["LEAGUE_ENG", "CL"]
    real = M.sort_values("Date").iloc[:2].copy()
    real["Date"] = [pd.Timestamp("2025-09-20"), pd.Timestamp("2025-09-27")]
    real["HomeId"], real["AwayId"], real["FTHG"], real["FTAG"] = [cid_a, cid_b], [cid_b, cid_a], [1, 0], [0, 3]
    out12 = ci.resolve_log(lg, pd.concat([M, real], ignore_index=True))
    assert out12["resolved"] == 2 and set(out12["by_competition"]) == {"LEAGUE_ENG", "CL"} and out12["by_competition"]["CL"]["n"] == 1, out12
    # un jurnal vechi (fără coloana Competition) se citește în continuare: rândurile lui contează ca CL, iar predicțiile noi se adaugă lângă
    saved.drop(columns=["Competition"]).to_csv(lg, index=False)
    out_old = ci.resolve_log(lg, pd.concat([M, real], ignore_index=True))
    assert out_old["resolved"] == 2 and list(out_old["by_competition"]) == ["CL"] and out_old["by_competition"]["CL"]["n"] == 2, out_old
    extra_pred = eng.predict(pd.DataFrame([dict(Date=pd.Timestamp("2025-10-04"), Competition="LEAGUE_ENG", HomeId=cid_a, AwayId=cid_b, Stage="Matchday")]))
    assert ci.append_to_log(extra_pred, lg) == 3
    mixed_log = pd.read_csv(lg, dtype=str).fillna("")
    assert list(mixed_log["Competition"]) == ["", "", "LEAGUE_ENG"]
    assert set(ci.resolve_log(lg, pd.concat([M, real], ignore_index=True))["by_competition"]) == {"CL"}, "doar 2 rânduri rezolvate (cele vechi, tratate ca CL)"
print("OK — campionat: fără faze, etichetă proprie; listă de cluburi pe sezon; deducere ENG+ENG=campionat, țări diferite=CL; jurnal cu competiția.\n")

print("=" * 70)
print("13) Europa League / Conference League: nume, registru, etichete euro2, avertismente de date lipsă, lista de cluburi, CSV propriu")
print("=" * 70)
for txt_, key_ in (("EL", "EL"), ("el", "EL"), ("UEL", "EL"), ("Europa League", "EL"), ("europa league", "EL"),
                   ("ECL", "ECL"), ("UECL", "ECL"), ("Conference League", "ECL"), ("Europa Conference League", "ECL"), ("conf league", "ECL")):
    assert ci.competition_from_text(txt_) == key_, (txt_, ci.competition_from_text(txt_))
assert ci.competition_from_text("Champions League") == "CL", "Champions League nu trebuie confundată cu Europa League"
assert ci.competition_from_text("Europa") is None and ci.competition_from_text("Conference") is None, "nume parțiale nu se ghicesc"
assert ci.COMPETITIONS["EL"]["fdorg"] is None and ci.COMPETITIONS["ECL"]["fdorg"] is None and ci.COMPETITIONS["CL"]["fdorg"] == "CL"
assert not ci.is_league("EL") and not ci.is_league("ECL") and ci.TOP5_KEYS == [k for k in ci.COMPETITIONS if k.startswith("LEAGUE_")]
assert [ci.confidence_kind(c) for c in ("CL", "EL", "ECL", "LEAGUE_ENG", None)] == ["cup", "euro2", "euro2", "league", "cup"]

# date sintetice: EL doar între primele 3 cluburi (ca să verific lista), ECL deloc; ultimul meci EL cu mult înainte de 2026-10-21
M13 = M.copy()
cl_rows = M13["Competition"] == "CL"
first3 = {reg5.find(f"club0{i}") for i in range(3)}
is_el = cl_rows & (M13["HomeId"].isin(first3) | M13["AwayId"].isin(first3))
assert is_el.sum() > 5
M13.loc[is_el, "Competition"] = "EL"
eng13 = ci.CupEngine(M13, reg5, today=pd.Timestamp("2026-10-21"))
assert eng13.last_match_date("EL") is not None and eng13.last_match_date("ECL") is None
el_row = eng13.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), stage="Round of 16", leg1_gd=-1, competition="EL")
assert el_row.Competition == "EL" and bool(el_row.IsLeg2) and abs(el_row.ProbHome + el_row.ProbDraw + el_row.ProbAway - 1) < 1e-9
assert el_row.ConfidenceLabel == ci.confidence_label(el_row.Confidence, "euro2") and ci.CONFIDENCE_LABELS["euro2"][0] not in ("", None)
cl_row = eng13.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), stage="Round of 16", leg1_gd=-1, competition="CL")
assert cl_row.ConfidenceLabel == ci.confidence_label(cl_row.Confidence, "cup")
ecl_row = eng13.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), competition="ECL")
assert ecl_row.Competition == "ECL" and ecl_row.ConfidenceLabel == ci.confidence_label(ecl_row.Confidence, "euro2")
try:
    eng13.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), competition="Europa")
    raise AssertionError("FAIL: competiție necunoscută trebuia să dea eroare")
except ValueError as e_:
    assert "necunoscută" in str(e_)
w_el = eng13.explain(el_row)["warnings"]
assert any("Europa League" in w and "openfootball" in w and "CSV propriu" in w for w in w_el), w_el
assert not any("football-data.org (cheie" in w for w in w_el)
w_ecl = eng13.explain(ecl_row)["warnings"]
assert any("Nu am niciun meci Conference League" in w for w in w_ecl), w_ecl
w_cl = eng13.explain(cl_row)["warnings"]
assert any("Champions League" in w and "adaugă rezultatele recente" in w for w in w_cl) or eng13.last_match_date("CL") is None, w_cl
assert not any("openfootball nu are" in w for w in w_cl), "mesajul despre lipsa EL/ECL din surse nu se aplică CL"
# lista de cluburi pentru EL: cele care au jucat EL de la `since` apar primele
ch_el = eng13.club_choices("EL", since="2020-01-01")
n_el = len({c for c in M13[M13["Competition"] == "EL"][["HomeId", "AwayId"]].to_numpy().ravel()})
assert {i for _l, i in ch_el[:n_el]} == set(M13[M13["Competition"] == "EL"][["HomeId", "AwayId"]].to_numpy().ravel()), "cluburile din EL primele"
assert len(ch_el) == len(eng13.club_choices("CL", since="2020-01-01")) == 8
# CSV propriu cu rezultate recente EL/ECL: numele competiției se normalizează, nu rămâne text liber
csv13 = ("Date,Home,Away,FTHG,FTAG,Competition,Stage\n"
         "2026-10-02,club00,club01,2,1,Europa League,League phase\n"
         "2026-10-09,club01,club02,0,0,ECL,League phase\n"
         "2026-10-16,club02,club00,1,3,Conference League,League phase\n"
         "2026-10-20,club00,club02,2,2,,League phase\n")
ext13, info13 = ci.parse_results_csv(csv13, reg5)
assert list(ext13["Competition"]) == ["EL", "ECL", "ECL", "CL"] and info13["rows"] == 4 and not info13["unknown_names"], (list(ext13["Competition"]), info13)
mrg13, added13 = ci.merge_matches(M13, ext13)
assert added13 == 4
eng13b = ci.CupEngine(mrg13, reg5, today=pd.Timestamp("2026-10-21"))
assert eng13b.last_match_date("EL") == pd.Timestamp("2026-10-02") and eng13b.last_match_date("ECL") == pd.Timestamp("2026-10-16")
w_el2 = eng13b.explain(eng13b.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), competition="EL"))["warnings"]
assert not any("Ultimul meci Europa League" in w for w in w_el2), "cu rezultate recente din CSV, avertismentul de date vechi dispare"
# jurnalul păstrează competiția EL/ECL și rezolvă pe rezultate reale
with tempfile.TemporaryDirectory() as td:
    lg13 = os.path.join(td, "log13.csv")
    pred13 = eng13b.predict(pd.DataFrame([dict(Date=pd.Timestamp("2026-10-02"), Competition="EL", HomeId=cid_a, AwayId=cid_b, Stage="League, Matchday 1")]))
    assert ci.append_to_log(pred13, lg13) == 1 and list(pd.read_csv(lg13, dtype=str)["Competition"]) == ["EL"]
    out13 = ci.resolve_log(lg13, mrg13)
    assert out13["resolved"] == 1 and list(out13["by_competition"]) == ["EL"], out13
print("OK — EL/ECL: nume și alias-uri, fără sursă fdorg, etichete euro2, avertismente corecte pe competiție, listă de cluburi, CSV propriu, jurnal.\n")

print("=" * 70)
print("14) Evenimente neobișnuite în motor: matricea de scor a meciului e EXACT cea din care vin Peste/Sub, BTTS și scorul prezis")
print("=" * 70)
import cups_exotics as cx14
ko14 = eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), stage="Round of 16", leg1_gd=-2, competition="CL")
assert bool(ko14.IsLeg2), "controlul: meciul retur chiar folosește turul"
for eng_, r_, tag_ in ((eng, row, "CL"), (eng, lg_row, "campionat"), (eng, ko14, "CL retur"), (eng13, el_row, "EL"), (eng13, ecl_row, "ECL")):
    m_ = eng_.score_matrix(r_)
    a_ = m_.to_numpy()
    assert a_.shape == (9, 9) and abs(a_.sum() - 1) < 1e-9 and (a_ >= 0).all(), (tag_, a_.shape, a_.sum())
    tot_ = np.add.outer(np.arange(9), np.arange(9))
    for col_, k_ in (("ProbOver1.5", 2), ("ProbOver2.5", 3), ("ProbOver3.5", 4)):
        assert abs(a_[tot_ >= k_].sum() - r_[col_]) < 1e-9, (tag_, col_, a_[tot_ >= k_].sum(), r_[col_])
    hh_, aa_ = np.meshgrid(np.arange(9), np.arange(9), indexing="ij")
    assert abs(a_[(hh_ >= 1) & (aa_ >= 1)].sum() - r_["ProbBTTS"]) < 1e-9, tag_
    ph_, pa_ = (int(x_) for x_ in r_["PredictedScore"].split("-"))
    assert abs(a_[ph_, pa_] - r_["ScoreProb"]) < 1e-12, (tag_, "scorul prezis și ScoreProb vin din aceeași matrice")
    ex_ = eng_.exotics(r_)
    assert set(ex_["probs"]) == set(cx14.MARKET_IDS) and len(ex_["total_dist"]) == 6 and abs(sum(ex_["total_dist"]) - 1) < 1e-9
    assert len(ex_["top_scores"]) == 5 and abs(ex_["probs"]["over_3.5"] - r_["ProbOver3.5"]) < 1e-9, tag_
    assert ex_["top_scores"][0][2] >= ex_["top_scores"][1][2] >= ex_["top_scores"][4][2] and ex_["top_scores"][0][2] >= r_["ScoreProb"] - 1e-12
    assert eng_.explain(r_)["exotics"]["probs"] == ex_["probs"], "explain() trebuie să includă aceleași evenimente"
# în campionat turul se ignoră și la matrice (la fel ca la probabilități)
assert np.allclose(eng.score_matrix(lg_ko).to_numpy(), eng.score_matrix(lg_row).to_numpy()), "în campionat Leg1GD nu trebuie să schimbe matricea"
# ATENȚIE (proprietate a modelului, fixată aici ca să nu o uit): modelul de goluri NU folosește rezultatul din tur (GOAL_FEATURES nu conține leg2_gd);
# doar regresia pe 1X2 îl folosește. Deci Peste/Sub, BTTS, scorul exact și evenimentele neobișnuite ale unui retur nu țin cont de tur. UI-ul și README spun asta.
assert "leg2_gd" not in cm.GOAL_FEATURES
nolg14 = eng.predict_one(cid_a, cid_b, pd.Timestamp("2026-10-21"), stage="Round of 16", competition="CL")
assert np.allclose(eng.score_matrix(ko14).to_numpy(), eng.score_matrix(nolg14).to_numpy())
print("OK — matrice 9x9 normalizată, Peste 1.5/2.5/3.5, BTTS și scorul prezis coincid cu rândul de predicție (CL, campionat, retur, EL, ECL).\n")

print("TOATE TESTELE cups_inference + cups_players AU TRECUT.")
