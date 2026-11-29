"""
Test offline pentru cups_gui.py: randarea HTML (inclusiv escaparea numelor), parsarea listei de meciuri și toate
butoanele interfeței apăsate din cod (ipywidgets), pe un motor construit din date sintetice.
"""
import json
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_gui as cg
import cups_inference as ci
import european_cups as ec

logging.disable(logging.CRITICAL)

rng = np.random.default_rng(11)
names = ["Alfa FC", "Beta CF", "Gamma SK", "Delta <b>XSS</b> FC", "Epsilon", "Zeta", "Eta", "Theta"]
reg = ec.ClubRegistry()
ids = [reg.resolve(n, "ENG") for n in names]
recs = []
for s in range(4):
    base = pd.Timestamp("2022-08-10") + pd.Timedelta(days=365 * s)
    for rnd in range(14):
        perm = rng.permutation(8)
        for k in range(0, 8, 2):
            h, a = ids[perm[k]], ids[perm[k + 1]]
            recs.append(dict(Date=base + pd.Timedelta(days=7 * rnd), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG",
                             Home=h, Away=a, HomeId=h, AwayId=a, FTHG=int(rng.poisson(1.5)), FTAG=int(rng.poisson(1.2)),
                             Stage="League, Matchday 1" if rnd % 2 == 0 else ""))
M = ci.make_match_rows(recs)
eng = ci.CupEngine(M, reg, today=pd.Timestamp("2026-10-21"))

print("=" * 70)
print("1) Randarea: conținut cheie + escaparea HTML a numelor")
print("=" * 70)
hid, aid = ids[3], ids[0]                     # gazda are '<b>XSS</b>' în nume
row = eng.predict_one(hid, aid, pd.Timestamp("2026-10-21"))
ex = eng.explain(row)
html_out = cg.render_prediction(eng, row, ex, odds=(2.1, 3.4, 3.6))
assert "<b>XSS</b>" not in html_out and "&lt;b&gt;XSS&lt;/b&gt;" in html_out, "FAIL: nume neescapate în HTML"
for needle in ("Predicție la 90 de minute", "Ultimele 5", "Meciuri directe", "Cine ar putea marca", "Peste 2.5", "Dublă șansă",
               "Comparație cu cotele", "cotă corectă", "fără date despre marcatori"):
    assert needle in html_out, f"lipsește «{needle}» din randare"
no_odds = cg.render_prediction(eng, row, ex, odds=None)
assert "Comparație cu cotele" not in no_odds
bad_odds = cg.render_prediction(eng, row, ex, odds=(0.0, 3.0, 2.0))
assert "Comparație cu cotele" not in bad_odds, "cote invalide (<=1) nu trebuie afișate"
print("OK\n")

print("=" * 70)
print("2) parse_fixture_lines: formate valide + erori explicite cu sugestii")
print("=" * 70)
txt = """# comentariu
2026-10-21; Alfa FC; Beta CF
2026-10-22 | Gamma SK (ENG) | Epsilon | Round of 16 | 0-2
data-proasta; Alfa FC; Beta CF
2026-10-23; Alfa; Clubul Fantoma
2026-10-24; Alfa FC; Beta CF; Round of 16; 2-x
doar doua; campuri
"""
fx, errs = cg.parse_fixture_lines(eng, txt)
assert len(fx) == 2 and len(errs) == 4, (len(fx), errs)
assert fx.loc[1, "Leg1GD"] == -2.0 and fx.loc[1, "StageType"] == "knockout" and np.isnan(fx.loc[0, "Leg1GD"])
assert any("Clubul Fantoma" in e for e in errs) and any("dată invalidă" in e for e in errs) and any("0-2" in e for e in errs)
print("OK — 2 meciuri valide, 4 erori raportate individual (dată, club necunoscut, scor tur, format).\n")

print("=" * 70)
print("3) Interfața: toate butoanele apăsate din cod")
print("=" * 70)
import ipywidgets as w  # noqa: E402
with tempfile.TemporaryDirectory() as td:
    log_path = os.path.join(td, "log.csv")
    state = {"engine": eng}
    rebuilt = []
    ui = cg.build_ui(state, log_path, rebuild=lambda couk, key, csv: (rebuilt.append((couk, key, csv)) or eng))
    c = ui._cups
    assert isinstance(ui, w.Tab) and len(ui.children) == 4
    labels = c["home"].options
    assert len(labels) == 8 and all(l.endswith("(ENG)") for l in labels)
    # fără selecție
    c["btn"].click()
    assert "Nu găsesc clubul" in c["out1"].value
    c["home"].value, c["away"].value = labels[0], labels[0]
    c["btn"].click()
    assert "același club" in c["out1"].value
    c["home"].value, c["away"].value = [l for l in labels if "Alfa" in l][0], [l for l in labels if "Beta" in l][0]
    c["when"].value = pd.Timestamp("2026-10-21").date()
    c["btn"].click()
    assert "Predicție la 90 de minute" in c["out1"].value and "Alfa FC" in c["out1"].value, c["out1"].value[:300]
    # retur cu tur cunoscut
    c["stage"].value = "Round of 16"
    c["leg1"].value, c["l1h"].value, c["l1a"].value = True, 0, 2
    c["btn"].click()
    assert "Retur: diferența de goluri din tur" in c["out1"].value and "-2" in c["out1"].value
    # cote
    c["odds"][0].value, c["odds"][1].value, c["odds"][2].value = 2.2, 3.3, 3.4
    c["btn"].click()
    assert "Comparație cu cotele" in c["out1"].value
    # jurnal
    c["btn_log"].click()
    assert os.path.exists(log_path) and "Salvat" in c["status1"].value
    # lista
    c["area"].value = "2026-10-21; Alfa FC; Beta CF\n2026-10-21; Gamma SK; Epsilon\n2026-10-21; Nimeni; Epsilon"
    c["run_list"].click()
    v2 = c["out2"].value
    assert "Încredere%" in v2 and "nu găsesc clubul «Nimeni»" in v2, v2[:400]
    assert v2.count("<tr>") == 2, "două meciuri valide -> două rânduri de date (al treilea are un club necunoscut)"
    c["dl"].click()
    assert os.path.exists(os.path.join(td, "predictii_lista.csv"))
    # absențe
    c["abs_area"].value = "Alfa FC, X Y\nNimeni, Z"
    c["abs_btn"].click()
    assert "Aplicate: 1" in c["abs_out"].value and "Neînțeles: Nimeni, Z" in c["abs_out"].value
    # rezultate reale în jurnal: niciun meci în date -> în așteptare
    c["res_btn"].click()
    assert "fără rezultat" in c["res_out"].value or "Rezolvate" in c["res_out"].value
    # reîncărcare
    c["reload_btn"].click()
    assert rebuilt and rebuilt[0][0] is True, rebuilt
    assert "adăugate" in ui.children[3].children[6].value or "adăugate" in str(ui.children[3].children[6].value)
print("OK — taburile Meci / Listă / Absențe / Date funcționează; erorile sunt afișate, nu aruncate.\n")

print("=" * 70)
print("4) Tab acuratețe: avertisment pentru date CL vechi + tabel din backtest (dacă există JSON-ul)")
print("=" * 70)
acc = cg.render_accuracy_tab(eng)
assert "Cât de proaspete sunt datele" in acc and "zile" in acc.lower() and "NU includ meciurile mai noi" in acc
print("OK\n")
print("=" * 70)
print("5) launch(): întoarce interfața și expune motorul curent")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    ui2 = cg.launch(engine=eng, log_path=os.path.join(td, "l.csv"))
    assert ui2._cups_state["engine"] is eng and len(ui2.children) == 4
print("OK\n")
print("=" * 70)
print("6) Campionate în listă: competiție pe rând / implicită / dedusă, validarea țării, coloana Competiție")
print("=" * 70)
reg6 = ec.ClubRegistry()
e_ids = [reg6.resolve(n, "ENG") for n in ("Arsenal", "Chelsea", "Fulham", "Brentford")]
s_ids = [reg6.resolve(n, "ESP") for n in ("Real Madrid", "Valencia", "Sevilla", "Betis")]
g_ids = [reg6.resolve(n, "GRE") for n in ("Olympiacos", "PAOK")]
rng6 = np.random.default_rng(3)
recs6 = []
for lg_key, group in (("LEAGUE_ENG", e_ids), ("LEAGUE_ESP", s_ids)):
    for s_ in range(3):
        base = pd.Timestamp("2023-08-12") + pd.Timedelta(days=365 * s_)
        for rnd in range(12):
            perm = rng6.permutation(4)
            for k in (0, 2):
                recs6.append(dict(Date=base + pd.Timedelta(days=7 * rnd), Competition=lg_key, Home=group[perm[k]], Away=group[perm[k + 1]],
                                  HomeId=group[perm[k]], AwayId=group[perm[k + 1]], FTHG=int(rng6.poisson(1.5)), FTAG=int(rng6.poisson(1.1))))
for rnd in range(6):                                           # câteva meciuri CL între cluburi de țări diferite
    d_ = pd.Timestamp("2025-09-16") + pd.Timedelta(days=14 * rnd)
    recs6.append(dict(Date=d_, Competition="CL", Home=e_ids[rnd % 4], Away=s_ids[rnd % 4], HomeId=e_ids[rnd % 4], AwayId=s_ids[rnd % 4],
                      FTHG=int(rng6.poisson(1.6)), FTAG=int(rng6.poisson(1.2)), Stage="League, Matchday 1"))
eng6 = ci.CupEngine(ci.make_match_rows(recs6), reg6, today=pd.Timestamp("2026-10-21"))
txt6 = """2026-10-24; Arsenal; Chelsea
2026-10-24; Real Madrid; Valencia; La Liga
2026-10-25; Fulham; Brentford; PL
2026-10-26; Betis; Sevilla; Round of 16
2026-10-27; Arsenal; Real Madrid
2026-10-28; Arsenal; Real Madrid; Premier League
2026-10-29; Olympiacos; PAOK
2026-10-30; Arsenal; Chelsea; 0-2; Quarter-finals
2026-10-31; Arsenal; Chelsea; Quarter-finals; Serie A; Premier League
"""
fx6, err6 = cg.parse_fixture_lines(eng6, txt6)
comp_of = {(r.HomeId, r.AwayId): (r.Competition, r.CompInferred, r.Stage, r.StageType) for r in fx6.itertuples(index=False) if r.Date <= pd.Timestamp("2026-10-26")}
assert comp_of[(e_ids[0], e_ids[1])] == ("LEAGUE_ENG", True, "Matchday", "league"), comp_of          # aceeași țară, fără fază => campionat (dedus)
assert comp_of[(s_ids[0], s_ids[1])] == ("LEAGUE_ESP", False, "Matchday", "league")                  # explicit
assert comp_of[(e_ids[2], e_ids[3])][:2] == ("LEAGUE_ENG", False)                                     # alias «PL»
assert comp_of[(s_ids[3], s_ids[2])][0] == "CL" and comp_of[(s_ids[3], s_ids[2])][3] == "knockout"   # aceeași țară + fază eliminatorie => CL (dedus)
x_row = fx6[(fx6.Date == pd.Timestamp("2026-10-27"))].iloc[0]
assert x_row.Competition == "CL" and x_row.CompInferred and x_row.Stage == "League, Matchday", "țări diferite => CL"
assert fx6[(fx6.Date == pd.Timestamp("2026-10-28"))].empty, "FAIL: Arsenal–Real Madrid într-un campionat englez trebuia respins"
assert any("Real Madrid" in e and "Premier League" in e for e in err6), err6
assert any("campionatul GRE" in e and "rând 7" in e for e in err6), err6              # două cluburi grecești: nu avem campionat evaluat -> eroare, nu ghicit
q = fx6[(fx6.Date == pd.Timestamp("2026-10-30"))].iloc[0]
assert (q.Competition, q.Stage, q.Leg1GD) == ("CL", "Quarter-finals", -2.0), q.to_dict()         # câmpurile după primele trei vin în orice ordine
assert fx6[(fx6.Date == pd.Timestamp("2026-10-31"))].empty and any("două competiții" in e and "rând 9" in e for e in err6), err6
assert len(fx6) == 6 and len(err6) == 3, (len(fx6), err6)
print("  rânduri valide:", len(fx6), "| erori:", len(err6))
print("OK\n")

print("=" * 70)
print("7) Interfața pe campionate: meniul de competiție schimbă lista și ascunde faza/tur-retur; predicție, listă, avertismente")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    state6 = {"engine": eng6}
    ui6 = cg.build_ui(state6, os.path.join(td, "log.csv"), rebuild=lambda couk, key, csv: eng6)
    c6 = ui6._cups
    assert c6["comp"].value == "CL" and c6["stage"].layout.display in (None, "")
    cl_labels = c6["home"].options
    c6["comp"].value = "LEAGUE_ENG"
    eng_labels = c6["home"].options
    assert len(eng_labels) == 4 and all(l.endswith("(ENG)") for l in eng_labels) and set(eng_labels) <= set(cl_labels)
    assert all(c6[k].layout.display == "none" for k in ("stage", "leg1", "l1h", "l1a")), "faza și tur/retur nu au sens într-un campionat"
    assert c6["home"].value == "" and c6["away"].value == ""
    c6["home"].value = [l for l in eng_labels if "Arsenal" in l][0]
    c6["away"].value = [l for l in eng_labels if "Chelsea" in l][0]
    c6["when"].value = pd.Timestamp("2026-10-24").date()
    c6["leg1"].value = True                               # ascuns, dar bifat: nu trebuie să conteze
    c6["btn"].click()
    o = c6["out1"].value
    assert "Premier League" in o and "Predicție la 90 de minute" in o and "Retur: diferența" not in o, o[:300]
    assert "Verificat în backtest la Premier League: Peste/Sub 2.5" in o and "log-loss" in o
    assert "~25%" in o, "ponderea egalurilor din backtest-ul de campionate trebuie citată din JSON"
    # clubul din altă țară => eroare clară
    c6["away"].value = ""                                  # (Combobox ensure_option nu se aplică din cod)
    c6["away"].value = [l for l in cl_labels if "Real Madrid" in l][0]
    c6["btn"].click()
    assert "nu joacă în Premier League" in c6["out1"].value, c6["out1"].value[:300]
    # jurnal cu competiția
    c6["away"].value = [l for l in eng_labels if "Chelsea" in l][0]
    c6["btn"].click()
    c6["btn_log"].click()
    log_df = pd.read_csv(os.path.join(td, "log.csv"), dtype=str)
    assert list(log_df["Competition"]) == ["LEAGUE_ENG"]
    # înapoi pe CL: lista, widgeturile de fază revin
    c6["comp"].value = "CL"
    assert c6["stage"].layout.display in (None, "") and len(c6["home"].options) == len(cl_labels) and "Alege două cluburi" in c6["out1"].value
    # lista: competiția implicită din meniu
    c6["area"].value = "2026-10-24; Arsenal; Chelsea\n2026-10-24; Real Madrid; Valencia\n2026-10-24; Arsenal; Real Madrid"
    c6["run_list"].click()
    v6 = c6["out2"].value
    assert "Competiție" in v6 and "Premier League" in v6 and "La Liga" in v6 and "Champions League" in v6, v6[:500]
    assert "dedusă din cluburi pentru 3 rânduri" in v6
    c6["list_comp"].value = "LEAGUE_ESP"
    c6["run_list"].click()
    v6b = c6["out2"].value
    assert "nu joacă în La Liga" in v6b and v6b.count("La Liga") >= 2, v6b[:500]
print("OK\n")

print("=" * 70)
print("8) Tab acuratețe pentru campionate: tabele din JSON, avertisment când rezumatul nu le are, ligi cu date vechi")
print("=" * 70)
blk = cg._league_accuracy_block(dict(
    seasons="2016-17..2025-26", n=100, acc=0.5, acc_ci95=[0.4, 0.6], base_acc=0.44, log_loss=0.99, base_log_loss=1.07, draw_rate=0.25,
    predicted_class_share={"H": 0.7, "D": 0.0, "A": 0.3}, calibration=[dict(bucket="0.4-0.5", n=60, avg_conf=0.45, hit=0.44)],
    per_competition={"LEAGUE_ENG": dict(n=60, acc=0.55, base_acc=0.45), "LEAGUE_FRA": dict(n=40, acc=0.5, base_acc=0.44)},
    over25=dict(acc=0.55, base_acc=0.53, model_ll=0.68, base_ll=0.69), btts=dict(acc=0.54, base_acc=0.54, model_ll=0.688, base_ll=0.689)))
for needle in ("Premier League", "Ligue 1", "100 meciuri", "50.0%", "25.0%", "nicio îmbunătățire"):
    assert needle in blk, needle
assert "nu are secțiunea pentru campionate" in cg._league_accuracy_block(None)
acc6 = cg.render_accuracy_tab(eng6)
assert "Premier League" in acc6 and "La Liga" in acc6 and "mai vechi de 3 săptămâni" in acc6, "ligile cu date vechi trebuie semnalate"
real_json = cg.load_backtest_summary()
if real_json and "leagues" in real_json:
    L_ = real_json["leagues"]
    assert 0.50 < L_["acc"] < 0.56 and L_["n"] > 15000 and abs(L_["draw_rate"] - 0.25) < 0.02 and L_["predicted_class_share"]["D"] < 0.02, L_
    assert set(L_["per_competition"]) == set(ci.TOP5_KEYS), L_["per_competition"].keys()
    assert [c["bucket"] for c in L_["calibration"]][0] == "0.0-0.4"
    print("  cups_backtest_summary.json: secțiunea `leagues` e prezentă și plauzibilă:", f"acc={L_['acc']:.3f}, n={L_['n']}")
print("OK\n")

print("=" * 70)
print("9) Europa / Conference League în interfață: listă, meniu, predicție cu avertismente, jurnal, tab de acuratețe, cifre din JSON")
print("=" * 70)
reg9 = ec.ClubRegistry()
gb9 = [reg9.resolve(n, "ENG") for n in ("Arsenal", "Chelsea", "Fulham", "Brentford")]
es9 = [reg9.resolve(n, "ESP") for n in ("Real Madrid", "Valencia", "Sevilla", "Betis")]
gr9 = [reg9.resolve(n, "GRE") for n in ("Olympiacos", "PAOK")]
rng9 = np.random.default_rng(9)
recs9 = []
for lg_key, group in (("LEAGUE_ENG", gb9), ("LEAGUE_ESP", es9)):
    for s_ in range(3):
        base = pd.Timestamp("2022-08-12") + pd.Timedelta(days=365 * s_)
        for rnd in range(12):
            perm = rng9.permutation(4)
            for k in (0, 2):
                recs9.append(dict(Date=base + pd.Timedelta(days=7 * rnd), Competition=lg_key, Home=group[perm[k]], Away=group[perm[k + 1]],
                                  HomeId=group[perm[k]], AwayId=group[perm[k + 1]], FTHG=int(rng9.poisson(1.5)), FTAG=int(rng9.poisson(1.1))))
el_pairs = [(gb9[0], es9[1]), (es9[2], gb9[1]), (gr9[0], gb9[2]), (gr9[1], es9[3]), (gr9[0], gr9[1]), (gb9[3], gr9[0]), (es9[0], gr9[1])]
for i_, (h_, a_) in enumerate(el_pairs * 2):                   # meciuri EL (până în primăvara 2025), cu Olympiacos / PAOK fără campionat în date
    recs9.append(dict(Date=pd.Timestamp("2024-09-26") + pd.Timedelta(days=17 * i_), Competition="EL", Home=h_, Away=a_, HomeId=h_, AwayId=a_,
                      FTHG=int(rng9.poisson(1.5)), FTAG=int(rng9.poisson(1.1)), Stage="League, Matchday 1"))
eng9 = ci.CupEngine(ci.make_match_rows(recs9), reg9, today=pd.Timestamp("2026-10-21"))
assert eng9.last_match_date("EL") is not None and eng9.last_match_date("ECL") is None

# lista: competiția pe rând (nume complet / alias), faza și turul se păstrează, două competiții = eroare, implicita din meniu
txt9 = """2026-10-22; Arsenal; Real Madrid; Europa League
2026-10-22; Chelsea; Sevilla; ECL; Round of 16; 1-0
2026-10-23; Olympiacos; PAOK; Europa League
2026-10-23; Fulham; Betis; Conference League; Europa League
2026-10-24; Brentford; Valencia
"""
fx9, err9 = cg.parse_fixture_lines(eng9, txt9, "EL")
by9 = {(r.HomeId, r.AwayId): r for r in fx9.itertuples(index=False)}
assert by9[(gb9[0], es9[0])].Competition == "EL" and not by9[(gb9[0], es9[0])].CompInferred and by9[(gb9[0], es9[0])].Stage == "League, Matchday"
r_ecl = by9[(gb9[1], es9[2])]
assert (r_ecl.Competition, r_ecl.Stage, r_ecl.Leg1GD) == ("ECL", "Round of 16", 1.0), r_ecl
assert by9[(gr9[0], gr9[1])].Competition == "EL", "două cluburi din aceeași țară fără campionat evaluat sunt acceptate în Europa League"
assert (gb9[2], es9[3]) not in by9 and any("două competiții" in e and "rând 4" in e for e in err9), err9
last9 = by9[(gb9[3], es9[1])]
assert last9.Competition == "EL" and last9.CompInferred is False, "competiția implicită din meniu = EL (aleasă explicit)"
fx9b, err9b = cg.parse_fixture_lines(eng9, "2026-10-24; Brentford; Valencia\n2026-10-24; Arsenal; Chelsea\n", "auto")
assert list(fx9b["Competition"]) == ["CL", "LEAGUE_ENG"] and not err9b, "în modul automat nu ghicim niciodată EL/ECL: tastează competiția"

with tempfile.TemporaryDirectory() as td:
    st9 = {"engine": eng9}
    ui9 = cg.build_ui(st9, os.path.join(td, "log.csv"), rebuild=lambda couk, key, csv: eng9)
    c9 = ui9._cups
    opts_comp = [v for _l, v in c9["comp"].options]
    assert "EL" in opts_comp and "ECL" in opts_comp and opts_comp.index("CL") < opts_comp.index("EL") < opts_comp.index("LEAGUE_ENG"), opts_comp
    c9["comp"].value = "EL"
    labs9 = c9["home"].options
    el_clubs = {x for x in eng9.matches[eng9.matches["Competition"] == "EL"][["HomeId", "AwayId"]].to_numpy().ravel()}
    assert {eng9.resolve_name(l)[0] for l in labs9[:len(el_clubs)]} == el_clubs, "clubul care a jucat EL apare primul în lista EL"
    assert all(c9[k].layout.display in (None, "") for k in ("stage", "leg1", "l1h", "l1a")), "EL are faze și tur-retur ca CL: widgeturile rămân vizibile"
    c9["home"].value = [l for l in labs9 if "Olympiacos" in l][0]
    c9["away"].value = [l for l in labs9 if "Arsenal" in l][0]
    c9["when"].value = pd.Timestamp("2026-10-22").date()
    c9["stage"].value = "Round of 16"
    c9["leg1"].value = True
    c9["l1h"].value, c9["l1a"].value = 0, 2
    c9["btn"].click()
    o9 = c9["out1"].value
    assert "Europa League" in o9 and "Predicție la 90 de minute" in o9 and "Retur: diferența" in o9, o9[:400]
    assert "Verificat în backtest la Europa League" in o9, "nota despre piețele de goluri trebuie să citeze cifrele EL"
    assert "openfootball" in o9 and "Ultimul meci Europa League din date" in o9, "avertisment de date vechi EL (nu există sursă gratuită după 2024-25)"
    assert "Niciunul dintre cluburi nu are campionat" not in o9, "Arsenal are campionat în date: avertismentul pentru lipsă de campionat nu se aplică"
    assert ci.CONFIDENCE_LABELS["euro2"][0] in o9 or any(t in o9 for t in ci.CONFIDENCE_LABELS["euro2"]), "eticheta de încredere vine din tabelul EL/ECL"
    c9["btn_log"].click()
    # ECL: nicio dată în motor -> avertisment explicit, nu cifre inventate
    c9["comp"].value = "ECL"
    assert "Alege două cluburi" in c9["out1"].value and len(c9["home"].options) == len(eng9.club_choices("CL"))
    c9["home"].value = [l for l in c9["home"].options if "Chelsea" in l][0]
    c9["away"].value = [l for l in c9["away"].options if "Betis" in l][0]
    c9["btn"].click()
    assert "Conference League" in c9["out1"].value and "Nu am niciun meci Conference League" in c9["out1"].value, c9["out1"].value[:400]
    c9["btn_log"].click()
    lg9 = pd.read_csv(os.path.join(td, "log.csv"), dtype=str)
    assert list(lg9["Competition"]) == ["EL", "ECL"], lg9
    # lista cu competiția implicită ECL
    c9["list_comp"].value = "ECL"
    c9["area"].value = "2026-10-24; Chelsea; Betis\n2026-10-24; Fulham; Sevilla; Europa League"
    c9["run_list"].click()
    v9 = c9["out2"].value
    assert "Conference League" in v9 and "Europa League" in v9 and "Competiție" in v9, v9[:500]

acc9 = cg.render_accuracy_tab(eng9)
assert "Backtest walk-forward pe Europa League" in acc9 and "Backtest walk-forward pe Conference League" in acc9
assert "Niciunul cu campionat în date" in acc9 and "Ultimul meci" in acc9
real9 = cg.load_backtest_summary()
if real9:
    assert f"~{100 * real9['models']['blend0.75']['accuracy']:.0f}%" in acc9, "procentul din nota CL vine din JSON, nu e scris de mână"
    X_ = real9["extra_cups"]
    assert set(X_) >= {"EL", "ECL", "pooled_calibration"} and len(X_["pooled_calibration"]) == 5
    assert 700 < X_["EL"]["n"] < 1000 and 0.50 < X_["EL"]["acc"] < 0.58 and X_["EL"]["acc"] > X_["EL"]["base_acc"], X_["EL"]["acc"]
    assert 450 < X_["ECL"]["n"] < 700 and 0.45 < X_["ECL"]["acc"] < 0.54, X_["ECL"]["acc"]
    assert X_["ECL"]["acc"] < X_["EL"]["acc"] < real9["models"]["blend0.75"]["accuracy"], "ierarhia reală: CL > EL > ECL; interfața nu trebuie să sugereze altceva"
    assert sum(c["n"] for c in X_["pooled_calibration"]) == X_["EL"]["n"] + X_["ECL"]["n"]
    assert set(X_["EL"]["by_history"]) == {"both", "one", "none"} and set(X_["ECL"]["by_history"]) == {"both", "one", "none"}
    print("  JSON: EL", f"acc={X_['EL']['acc']:.3f} n={X_['EL']['n']}", "| ECL", f"acc={X_['ECL']['acc']:.3f} n={X_['ECL']['n']}")
print("OK\n")

print("=" * 70)
print("10) Rezumat și pronostic: scor, câștigător, cine dă gol, pronostic; tabelul din listă; texte legate de rezumatul de backtest")
print("=" * 70)
import cups_picks as cpk   # noqa: E402
S10 = cg.load_backtest_summary()
assert S10 and "picks" in S10, "cups_backtest_summary.json trebuie să aibă secțiunea `picks`"
# (a) meciul din grupul 1: blocul există, numele sunt escapate, cotele adaugă o linie nouă
for needle in ("Rezumat și pronostic", "Scor probabil", "șansa ca meciul să se termine EXACT", "Cine câștigă (90 min)", "Cine dă gol", "Pronostic",
               "nu e un pariu cu avantaj demonstrat", "fără date despre marcatori"):
    assert needle in html_out, f"lipsește «{needle}» din rezumat"
assert "Față de cotele introduse de tine" in html_out and "Față de cotele introduse de tine" not in no_odds
assert html_out.index("Rezumat și pronostic") < html_out.index("Predicție la 90 de minute"), "rezumatul e primul, înaintea detaliilor"
# (b) ramuri controlate pe rânduri construite: favorit clar / meci echilibrat / campionat (alt tabel de backtest)
base_row = row.copy()
fav = base_row.copy()
fav["ProbHome"], fav["ProbDraw"], fav["ProbAway"], fav["PredictedResult"] = 0.62, 0.20, 0.18, "H"
fav["ProbOver1.5"], fav["ProbOver2.5"] = 0.86, 0.50
tab_h = pd.DataFrame([dict(Player="Primul Marcator", P_score=0.36, Pen_taker=True)])
rec_f = cpk.recommend(fav, tab_h, None)
blk_f = cg._summary_block(rec_f, fav, "CL")
assert "Varianta mai sigură" in blk_f and "Peste 1.5" in blk_f and "Primul Marcator" in blk_f and "(11 m)" in blk_f
hit_cl = S10["picks"]["cup"]["main_1_2"]
assert cg.pct(hit_cl["hit"]) in blk_f and f"din {hit_cl['n']} de cazuri" in blk_f, "procentul din backtest vine din JSON"
blk_l = cg._summary_block(rec_f, fav, "LEAGUE_ENG")
assert cg.pct(S10["picks"]["league"]["main_1_2"]["hit"]) in blk_l and cg.pct(hit_cl["hit"]) not in blk_l, "campionatul folosește tabelul LUI, nu pe cel de CL"
blk_e = cg._summary_block(rec_f, fav, "EL")
assert cg.pct(S10["picks"]["euro2"]["main_1_2"]["hit"]) in blk_e
bal10 = base_row.copy()
bal10["ProbHome"], bal10["ProbDraw"], bal10["ProbAway"], bal10["PredictedResult"] = 0.38, 0.30, 0.32, "H"
bal10["ProbOver1.5"], bal10["ProbOver2.5"] = 0.70, 0.50
blk_b = cg._summary_block(cpk.recommend(bal10, None, None), bal10, "CL")
assert "Fără pronostic 1X2 clar" in blk_b and "Goluri: niciun pronostic" in blk_b and "Varianta mai sigură" not in blk_b
rec_v = cpk.recommend(fav, tab_h, None, odds=(1.9, 3.6, 4.5))
blk_v = cg._summary_block(rec_v, fav, "CL")
assert "are EV" in blk_v and f"{0.62 * 1.9 - 1:+.1%}" == "+17.8%" and "+17.8%" in blk_v and "«1» la 1.90" in blk_v
assert "peste +15%" in blk_v and "peste +15%" not in cg._summary_block(cpk.recommend(fav, tab_h, None, odds=(1.77, 3.6, 4.5)), fav, "CL"), "avertismentul de EV foarte mare doar peste +15% (1.77·0.62−1 = +9.7%)"
rec_nv = cpk.recommend(fav, tab_h, None, odds=(1.5, 3.6, 4.5))
assert "nicio cotă nu are EV" in cg._summary_block(rec_nv, fav, "CL")
# (c) marcatorii: la probabilități mari arăt și ce s-a întâmplat în backtest
sc_hi = cg._scorer_text(dict(player="Mare <b>X</b>", prob=0.36, pen=False), "Echipa")
pb = json.loads((Path(cg.__file__).resolve().parent / "cups_players_backtest.json").read_text(encoding="utf-8"))["holdout"]["reliability"]
actual_30 = [b["actual"] for b in pb if b["bucket"] == "0.3-0.4"][0]
assert "&lt;b&gt;X&lt;/b&gt;" in sc_hi and cg.pct(actual_30) in sc_hi and "nu lua procentul la valoarea nominală" in sc_hi
assert "backtest" not in cg._scorer_text(dict(player="Mic", prob=0.12, pen=False), "Echipa")
assert "fără date despre marcatori" in cg._scorer_text(None, "Echipa")
# (d) engine cu marcatori reali (sintetici): rezumatul numește jucători, tabelul din listă are coloanele noi, CSV-ul le păstrează
reg10 = ec.ClubRegistry()
nm10 = ("Arsenal", "Chelsea", "Fulham", "Brentford")
t10 = [reg10.resolve(n, "ENG") for n in nm10]
rng10 = np.random.default_rng(10)
recs10 = []
for base_, n_rounds in (("2023-08-12", 12), ("2024-08-12", 12), ("2025-08-12", 12), ("2026-08-08", 10)):
    for rnd in range(n_rounds):
        perm = rng10.permutation(4)
        for k in (0, 2):
            h_, a_ = t10[perm[k]], t10[perm[k + 1]]
            hg_, ag_ = int(rng10.poisson(1.6)), int(rng10.poisson(1.1))
            recs10.append(dict(Date=pd.Timestamp(base_) + pd.Timedelta(days=7 * rnd), Competition="LEAGUE_ENG", Home=h_, Away=a_, HomeId=h_, AwayId=a_, FTHG=hg_, FTAG=ag_,
                               HomeScorers=[dict(player=f"{h_.split(':')[1]} Atacant{int(rng10.integers(1, 3))}", minute="10", kind="goal") for _ in range(hg_)],
                               AwayScorers=[dict(player=f"{a_.split(':')[1]} Atacant{int(rng10.integers(1, 3))}", minute="20", kind="goal") for _ in range(ag_)]))
eng10 = ci.CupEngine(ci.make_match_rows(recs10), reg10, today=pd.Timestamp("2026-10-21"))
with tempfile.TemporaryDirectory() as td:
    ui10 = cg.build_ui({"engine": eng10}, os.path.join(td, "log.csv"), rebuild=lambda couk, key, csv: eng10)
    c10 = ui10._cups
    c10["comp"].value = "LEAGUE_ENG"
    labs10 = c10["home"].options
    c10["home"].value = [l for l in labs10 if "Arsenal" in l][0]
    c10["away"].value = [l for l in labs10 if "Chelsea" in l][0]
    c10["when"].value = pd.Timestamp("2026-10-24").date()
    c10["btn"].click()
    o10 = c10["out1"].value
    assert "Rezumat și pronostic" in o10 and "Atacant" in o10 and "fără date despre marcatori" not in o10.split("Rezumat și pronostic")[1].split("Predicție la 90 de minute")[0], o10[:600]
    assert "Premier League" in o10 and "Scor probabil" in o10
    c10["area"].value = "2026-10-24; Arsenal; Chelsea\n2026-10-25; Fulham; Brentford"
    c10["run_list"].click()
    v10 = c10["out2"].value
    for col in ("Câștigă", "Pronostic", "Marcator gazde", "Marcator oaspeți", "P(scor exact)%"):
        assert col in v10, col
    assert "Atacant" in v10
    c10["dl"].click()
    csv10 = pd.read_csv(os.path.join(td, "predictii_lista.csv"), dtype=str)
    assert list(csv10.columns[-8:-4]) != [] and {"Câștigă", "Pronostic", "Marcator gazde", "Marcator oaspeți"} <= set(csv10.columns)
    assert len(csv10) == 2 and csv10["Marcator gazde"].str.contains("Atacant").all() and csv10["Pronostic"].str.len().gt(0).all()
    assert set(csv10["Câștigă"]) <= {"Arsenal", "Chelsea", "Fulham", "Brentford", "Egal"}
    # coerență: coloana «Câștigă» urmează «Predicție» (1/X/2)
    for _, r_ in csv10.iterrows():
        assert {"1": r_["Gazde"], "X": "Egal", "2": r_["Oaspeți"]}[r_["Predicție"]] == r_["Câștigă"]
    # fără motor (compatibilitate): doar coloanele vechi
    old_tbl = cg.predictions_table(eng10.predict(cg.parse_fixture_lines(eng10, "2026-10-24; Arsenal; Chelsea")[0]))
    assert "Pronostic" not in old_tbl.columns and "Scor" in old_tbl.columns
print("OK — rezumat primul în fișă; ramuri favorit/echilibrat/valoare; tabele de backtest pe tip de competiție; marcatori; tabel+CSV cu coloanele noi.\n")

print("=" * 70)
print("11) Evenimente neobișnuite în interfață: bloc în fișă, ramuri (fără rezumat / fără evenimente notabile), escapare, cifre din JSON, coloană în listă")
print("=" * 70)
import cups_exotics as cx   # noqa: E402
from unittest import mock   # noqa: E402
S11 = cg.load_backtest_summary()
assert S11 and "exotics" in S11, "cups_backtest_summary.json trebuie să aibă secțiunea `exotics`"
# (a) fișa din grupul 1: blocul există, între «Goluri și piețe» și «Context», cu toate părțile
for needle in ("Evenimente neobișnuite și probabilitatea lor", "Cele mai neobișnuite 5 evenimente", "Cele mai probabile scoruri exacte", "Câte goluri în total",
               f"Toate cele {len(cx.MARKET_IDS)} de evenimente", "Cotă corectă", "Validare: aceeași selecție", "nu sunt «siguranțe»", "nu bate frecvența obișnuită"):
    assert needle in html_out, f"lipsește «{needle}» din fișă"
assert html_out.index("Goluri și piețe") < html_out.index("Evenimente neobișnuite și probabilitatea lor") < html_out.index("Context (afișat pentru tine")
assert "<b>XSS</b>" not in html_out, "numele echipei nu trebuie să scape neescapat în blocul nou"
assert "Turul influențează doar procentele 1X2" not in html_out, "nota despre tur apare doar la meciurile retur"
leg2_row = eng.predict_one(ids[0], ids[1], pd.Timestamp("2026-10-21"), stage="Round of 16", leg1_gd=-1)
assert bool(leg2_row.IsLeg2)
assert "Turul influențează doar procentele 1X2" in cg.render_prediction(eng, leg2_row, eng.explain(leg2_row), odds=None)
# (b) bloc direct, pe o matrice făcută de mână, cu nume cu HTML
HAND11 = pd.DataFrame(np.zeros((9, 9)))
for (h_, a_), p_ in {(0, 0): .10, (1, 0): .20, (2, 0): .15, (1, 1): .20, (2, 1): .10, (0, 1): .10, (3, 1): .05, (2, 2): .05, (0, 3): .05}.items():
    HAND11.iloc[h_, a_] = p_
exo11 = dict(probs=cx.exotic_probs(HAND11), total_dist=cx.total_distribution(HAND11), top_scores=cx.top_scores(HAND11, 5))
blk = cg._exotics_block(exo11, "LEAGUE_ENG", "<i>Gazda</i>", "Oaspeții & Co")
assert "<i>Gazda</i>" not in blk and "&lt;i&gt;Gazda&lt;/i&gt;" in blk and "Oaspeții &amp; Co" in blk
assert cg._exotics_block(None, "CL", "A", "B") == "" and cg._exotics_block({}, "CL", "A", "B") == ""
ev_l = S11["exotics"]["league"]
o_l = ev_l["notable"]["overall"]
assert f"{o_l['n']} alegeri pe {ev_l['n']} meciuri din top 5 campionate" in blk and cg.pct(o_l["actual"]) in blk and cg.pct(o_l["usual"]) in blk, "cifrele de validare vin din JSON (campionate)"
blk_cl = cg._exotics_block(exo11, "CL", "A", "B")
ev_c = S11["exotics"]["cup"]
assert f"{ev_c['notable']['overall']['n']} alegeri pe {ev_c['n']} meciuri Champions League" in blk_cl and cg.pct(ev_c["notable"]["overall"]["actual"]) in blk_cl
blk_el = cg._exotics_block(exo11, "ECL", "A", "B")
ev_e = S11["exotics"]["euro2"]
assert f"{ev_e['notable']['overall']['n']} alegeri pe {ev_e['n']} meciuri Europa/Conference League" in blk_el
# textul fix din validare («tot sub jumătate din cazuri», «mai des decât de obicei») trebuie să rămână adevărat pentru cifrele din JSON
for kind_ in ("cup", "league", "euro2"):
    o_ = S11["exotics"][kind_]["notable"]["overall"]
    assert o_["usual"] < o_["actual"] < 0.5, (kind_, o_)
# cele mai probabile scoruri: etichete, cotă corectă = 1/p, propoziția despre cel mai probabil scor e dinamică
assert cg._odds_fair(0.25) == "4.00" and cg._odds_fair(0.0) == "—"
for sc_ in ("1-0", "1-1"):          # egale la 20% în matricea de mână: ambele în top 5, cu probabilitatea și cota corectă (1/0.2 = 5.00)
    assert f"<td><b>{sc_}</b></td><td>{cg.pct(0.20)}</td><td>5.00</td>" in blk, sc_
assert f"cel mai probabil scor ({exo11['top_scores'][0][0]}-{exo11['top_scores'][0][1]}) are doar" in blk
# semnale pe piață: în tabelul complet apar toate treptele care există în JSON
tiers_l = {cx.signal_tier(m_) for m_ in ev_l["markets"].values()}
for t_ in tiers_l - {"unknown"}:
    assert cg._SIGNAL_TEXT[t_] in blk, t_
# calibrare din backtest, afișată pe rând
mk_o35 = ev_l["markets"]["over_3.5"]
cal_ = cx.calibrated_actual(mk_o35, exo11["probs"]["over_3.5"])
assert f"{cg.pct(cal_['actual'])} (la {cal_['n']} meciuri" in blk
# (c) ramura «niciun eveniment neobișnuit»: probabilitățile = frecvența obișnuită -> raport 1
flat = dict(exo11, probs=cx.base_rates(ev_l))
blk_flat = cg._exotics_block(flat, "LEAGUE_ENG", "A", "B")
assert "Niciun eveniment neobișnuit" in blk_flat and "<th>Raport</th>" not in blk_flat and "Validare: aceeași selecție" not in blk_flat
# (d) fără rezumat / fără secțiunea nouă: avertisment, fără clasament, dar probabilitățile rămân
for fake_ in ({}, {k_: v_ for k_, v_ in S11.items() if k_ != "exotics"}):
    with mock.patch.object(cg, "load_backtest_summary", return_value=fake_):
        blk_nj = cg._exotics_block(exo11, "CL", "A", "B")
        assert "nu are secțiunea pentru evenimente neobișnuite" in blk_nj and "Cele mai neobișnuite 5" not in blk_nj
        assert f"Toate cele {len(cx.MARKET_IDS)} de evenimente" in blk_nj and "Cele mai probabile scoruri exacte" in blk_nj and "backtest, cel mai probabil scor a ieșit" not in blk_nj
        assert "—" in blk_nj
# (e) coloana din lista de meciuri (cu motor), compatibilitate fără motor
fx11, er11 = cg.parse_fixture_lines(eng10, "2026-10-24; Arsenal; Chelsea\n2026-10-25; Fulham; Brentford")
assert not er11
for comp_ in ("CL", "LEAGUE_ENG"):
    fx11["Competition"] = comp_
    tb11 = cg.predictions_table(eng10.predict(fx11), engine=eng10)
    assert tb11.columns[-1] == "Eveniment neobișnuit" and len(tb11) == 2
    for v_ in tb11["Eveniment neobișnuit"]:
        assert v_ == "—" or (": " in v_ and "% (de obicei " in v_), v_
    r0 = eng10.predict(fx11).iloc[0]
    nt0 = cx.notable_events(eng10.exotics(r0)["probs"], cx.base_rates(S11["exotics"][ci.confidence_kind(comp_)]), 1)
    exp0 = "—" if not nt0 else f"{cx.label_text(nt0[0]['id'], r0['Home'], r0['Away'])}: {100 * nt0[0]['prob']:.0f}% (de obicei {100 * nt0[0]['base']:.0f}%)"
    assert tb11["Eveniment neobișnuit"].iloc[0] == exp0, (tb11["Eveniment neobișnuit"].iloc[0], exp0)
with mock.patch.object(cg, "load_backtest_summary", return_value={}):
    assert list(cg.predictions_table(eng10.predict(fx11), engine=eng10)["Eveniment neobișnuit"]) == ["—", "—"], "fără rezumat nu inventez «neobișnuit»"
assert "Eveniment neobișnuit" not in cg.predictions_table(eng10.predict(fx11)).columns
print("OK — bloc în fișă (ordine, escapare, cifre din JSON pe tip de competiție, nota despre tur), ramuri fără rezumat / fără eveniment notabil, coloană în listă.\n")

print("TOATE TESTELE cups_gui AU TRECUT.")
