"""
build_cups_notebook.py -- generează cups_colab.ipynb (Champions League + top 5 campionate: predicții + interfață cu widgeturi).
Cifrele din text se citesc din cups_backtest_summary.json, ca să nu se desprindă de ce a măsurat _check_real_cups_data.py.
Rulează `python build_cups_notebook.py` după orice schimbare aici.
"""
import json
from pathlib import Path

import nbformat as nbf

try:
    SUM = json.loads((Path(__file__).resolve().parent / "cups_backtest_summary.json").read_text(encoding="utf-8"))
except Exception:
    SUM = {}


def _pct(x):
    return f"{100 * x:.1f}%"


def promise_text() -> str:
    if not SUM or "leagues" not in SUM or "extra_cups" not in SUM or "picks" not in SUM or "exotics" not in SUM:
        return ("**Ce ți se promite și ce nu:** cifrele din backtest apar în interfață, tabul «Date și acuratețe» "
                "(rulează `_check_real_cups_data.py` ca să le generezi). Nu există nicio garanție pentru meciurile viitoare.")
    cl, lg = SUM["models"]["blend0.75"], SUM["leagues"]
    el, ecl = SUM["extra_cups"]["EL"], SUM["extra_cups"]["ECL"]
    top_cl, top_lg = SUM["calibration"][-1], lg["calibration"][-1]
    hits = [SUM["picks"][k]["main_1_2"]["hit"] for k in ("cup", "league", "euro2")]
    pk_lo, pk_hi = _pct(min(hits)), _pct(max(hits))
    ex_ov = [SUM["exotics"][k]["notable"]["overall"] for k in ("cup", "league", "euro2")]
    ex_act = f"{_pct(min(o['actual'] for o in ex_ov))}–{_pct(max(o['actual'] for o in ex_ov))}"
    ex_usual = f"{_pct(min(o['usual'] for o in ex_ov))}–{_pct(max(o['usual'] for o in ex_ov))}"
    return (f"**Ce ți se promite și ce nu** (backtest walk-forward: fiecare sezon prezis doar din meciurile dinaintea lui; "
            "«bază» = pariezi mereu gazda):\n\n"
            f"- **Champions League**, {SUM['n']} meciuri reale ({SUM['seasons']}): rezultatul 1X2 corect în **{_pct(cl['accuracy'])}** din cazuri "
            f"(interval 95%: {_pct(SUM['acc_ci95'][0])}–{_pct(SUM['acc_ci95'][1])}), față de {_pct(SUM['models']['base']['accuracy'])} bază. "
            f"La predicțiile cu încredere ≥ 70% ({top_cl['n']} meciuri) a avut {_pct(top_cl['hit'])}.\n"
            f"- **Top 5 campionate** (Premier League, La Liga, Serie A, Bundesliga, Ligue 1), {lg['n']} meciuri ({lg['seasons']}): **{_pct(lg['acc'])}** "
            f"(interval 95%: {_pct(lg['acc_ci95'][0])}–{_pct(lg['acc_ci95'][1])}), față de {_pct(lg['base_acc'])} bază. "
            f"La încredere ≥ 70% ({top_lg['n']} meciuri) a avut {_pct(top_lg['hit'])}.\n"
            f"- **Europa League**, {el['n']} meciuri ({el['seasons']}): **{_pct(el['acc'])}** (interval 95%: {_pct(el['acc_ci95'][0])}–{_pct(el['acc_ci95'][1])}), "
            f"bază {_pct(el['base_acc'])}. **Conference League**, {ecl['n']} meciuri ({ecl['seasons']}): **{_pct(ecl['acc'])}** "
            f"(interval 95%: {_pct(ecl['acc_ci95'][0])}–{_pct(ecl['acc_ci95'][1])}), bază {_pct(ecl['base_acc'])} — la Conference League intervalul include și baza, "
            "deci acuratețea 1X2 nu e demonstrat mai bună decât «mereu gazda» (probabilitățile, în schimb, sunt mai bune decât media: log-loss mai mic).\n\n"
            f"Campionatele și cupele mici sunt mai greu de prezis decât CL (diferențele dintre echipe sunt mai mici, iar ~{100 * lg['draw_rate']:.0f}% din meciurile de campionat "
            "se termină egal; modelul nu prezice «egal» aproape niciodată). **Rezultatele recente din Europa/Conference League nu au sursă gratuită verificată** "
            "(openfootball le are doar până în 2024-25, football-data.org nu le include în planul gratuit): până le adaugi dintr-un CSV, ratingurile din aceste cupe sunt vechi, "
            f"iar interfața te avertizează. **Pronosticul** din fișă spune ce e cel mai probabil după model (în backtest, «1 sau 2» a ieșit în {pk_lo}–{pk_hi} din cazuri), nu e un pariu cu avantaj demonstrat: "
            "nu am cote istorice ca să arăt că modelul bate casa. **Evenimentele neobișnuite** (Peste 3.5, 0-0, victorie la 2+ goluri...) au probabilități verificate contra frecvenței reale: "
            f"cele mai neobișnuite 5 evenimente ale unui meci au ieșit în {ex_act} din cazuri, față de {ex_usual} în mod obișnuit — mai des decât de obicei, dar tot sub jumătate din cazuri, "
            "iar la unele piețe (număr par/impar, 0-0, egal cu goluri) modelul nu știe nimic peste frecvența obișnuită. Nu există nicio garanție pentru meciurile viitoare.")


nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t))


def code(t):
    cells.append(nbf.v4.new_code_cell(t))


md("# Champions League, Europa League, Conference League + top 5 campionate — predicții cu interfață\n"
   "Rulează celulele în ordine. Presupune că folderul `pl_predictor` (toate fișierele `.py`, `requirements.txt`) e pe Google Drive.\n\n"
   + promise_text())

md("## 1. Drive + instalare")
code("from google.colab import drive\ndrive.mount('/content/drive')")
code('PROJECT_DIR = "/content/drive/MyDrive/pl_predictor"  # schimbă dacă e alt folder\n\n'
     "%cd $PROJECT_DIR\n!pip install -q -r requirements.txt")

md("## 2. Variabile de mediu\n"
   "`PL_PREDICTOR_DIR` = unde se salvează cache-ul de date și jurnalul tău de predicții (pe Drive, ca să nu se piardă). "
   "**Cheia football-data.org e opțională dar recomandată:** `openfootball` (sursa istorică) NU are încă Champions League 2026-27 și are ~1 lună întârziere "
   "la campionate. Rezultatele recente din campionate vin și fără cheie (football-data.co.uk, bifat implicit), dar CL 2026-27 și lista meciurilor viitoare "
   "(CL + cele 5 campionate) cer cheia sau un CSV cu rezultate. Cont gratuit: https://www.football-data.org/client/register\n\n"
   "Pune cheia în Colab **Secrets** (🔑 din bara laterală), numită `FOOTBALL_DATA_ORG_KEY` — nu o scrie în celulă.")
code("import os\n"
     'os.environ["PL_PREDICTOR_DIR"] = "/content/drive/MyDrive/pl_predictor_data"\n'
     "try:\n"
     "    from google.colab import userdata\n"
     '    FDORG_KEY = userdata.get("FOOTBALL_DATA_ORG_KEY")\n'
     "except Exception:\n"
     "    FDORG_KEY = None   # fără cheie: doar openfootball + football-data.co.uk (campionate)\n"
     'print("cheie football-data.org:", "da" if FDORG_KEY else "nu")')

md("## 3. (Opțional) Teste rapide — fără rețea, ~2 minute\nDacă ceva nu trece aici, nu merge mai departe și trimite-mi mesajul.")
code("!python _test_european_cups.py | tail -3\n!python _test_cups_model.py | tail -3\n!python _test_cups_inference.py | tail -3\n!python _test_cups_picks.py | tail -3\n!python _test_cups_exotics.py | tail -3\n!python _test_cups_gui.py | tail -3\n!python _test_cups_site.py | tail -3\n!python _test_cups_history.py | tail -3\n!python _test_cups_bets.py | tail -3\n!python _test_cups_history_integration.py | tail -3\n!python _test_odds.py | tail -3\n!python _test_cups_market.py | tail -3\n!python _test_euro_csv.py | tail -3\n!python _test_euro_page.py | tail -3\n!python _test_odds_gap.py | tail -3\n!python _test_gap_page.py | tail -3\n!python _test_journal.py | tail -3\n!python _test_journal_page.py | tail -3\n!python _test_accuracy_experiments.py | tail -3")

md("## 4. Interfața\n"
   "Prima rulare descarcă istoricul (openfootball, ~câteva zeci de fișiere) și construiește modelul — 1–3 minute. "
   "Taburi: **Meci** (alegi mai întâi competiția — Champions League, Europa League, Conference League sau unul din cele 5 campionate — apoi cluburile: sus un **rezumat** cu scorul probabil, cine câștigă, cine dă gol și **pronosticul** (1 / 2 / 1X / X2, Peste/Sub goluri, sau «fără pronostic clar»), "
   "apoi probabilități, goluri, **evenimente neobișnuite** (Peste 3.5, 0-0, victorie la 2+ goluri, scoruri exacte... cu probabilitate, cotă corectă și cât de bine a mers în backtest), ultimele 5, H2H, marcatori), **Listă de meciuri** (tabel cu «Câștigă», «Pronostic», marcatorii probabili și «Eveniment neobișnuit»; competiția se deduce din cluburi sau o scrii pe rând: `2026-10-24; Arsenal; Chelsea; Premier League`; Europa/Conference League nu se deduc niciodată, le scrii: `2026-10-23; Roma; Ajax; Europa League`), "
   "**Absențe**, **Date și acuratețe** (ce date lipsesc, backtest CL, campionate, Europa și Conference League, jurnalul tău).")
code("import cups_gui\nui = cups_gui.launch(fdorg_key=FDORG_KEY)")

md("## 5. Același lucru din cod (fără interfață)")
code("import cups_inference as ci\n"
     'eng = ui._cups_state["engine"]      # motorul curent (cu datele și modelul deja construite)\n'
     "cols = ['Home','Away','Competition','ProbHome','ProbDraw','ProbAway','PredictedResult','PredictedScore','Confidence','ConfidenceLabel']\n"
     "# Champions League (implicit):\n"
     'row = eng.predict_one(eng.resolve_name("Real Madrid")[0], eng.resolve_name("Arsenal")[0], "2026-10-21")\n'
     "print(row[cols])\n"
     "# un meci de campionat: dai `competition` (LEAGUE_ENG / LEAGUE_ESP / LEAGUE_ITA / LEAGUE_GER / LEAGUE_FRA)\n"
     'row = eng.predict_one(eng.resolve_name("Arsenal (ENG)")[0], eng.resolve_name("Chelsea (ENG)")[0], "2026-10-24", competition="LEAGUE_ENG")\n'
     "print(row[cols])")

md("## 6. Site-ul «Tabloul zilei» — toate meciurile unei zile, cu fișa fiecăruia\n"
   "Construiește o pagină HTML (un singur fișier, fără server) cu **toate meciurile din ultimele zile și din următoarele** (Champions / Europa / Conference League + cele 5 campionate): "
   "alegi ziua, vezi pentru fiecare meci probabilitățile 1X2, scorul probabil, pronosticul, evenimentele neobișnuite, ultimele 5, H2H și marcatorii probabili. "
   "La meciurile **deja jucate** vezi predicția «ca din trecut» (modelul nu a văzut rezultatul) și dacă a ieșit. Pagina are trei butoane: **Meciuri**, **Pariuri propuse** (pe fiecare zi) și **Istoric** (ce am prezis față de ce s-a întâmplat, acuratețe pe zile); "
   "registrul predicțiilor tale reale se păstrează în `pl_predictor_data/history` pe Drive și crește cu fiecare rulare făcută înainte de meciuri (vezi README 8.14). "
   "Cât de proaspete sunt datele depinde de cheia football-data.org și de football-data.co.uk (secțiunea 2): pagina afișează sus ce date lipsesc. "
   "Fișierul rămâne în folderul proiectului, `site/index.html` (pe Drive) — îl poți descărca sau pune pe orice hosting static.")
code("import html as _html\n"
     "import build_site\n"
     "from IPython.display import HTML, display\n"
     'payload = build_site.build("site/index.html", days_back=30, days_ahead=14, fdorg_key=FDORG_KEY)\n'
     'page = open("site/index.html", encoding="utf-8").read()\n'
     'display(HTML(\'<iframe style="width:100%;height:900px;border:1px solid #bbb" srcdoc="\' + _html.escape(page, quote=True) + \'"></iframe>\'))')
code("# descarcă fișierul ca să-l deschizi în browser pe calculatorul tău\n"
     "from google.colab import files\n"
     'files.download("site/index.html")')

md("## 7. (Opțional) Regenerează backtest-ul și raportul de nume de cluburi pe date reale\n"
   "Durează câteva minute. Scrie `cups_backtest_summary.json` (îl citește interfața) și afișează perechile de cluburi care ar putea fi același club — "
   "dacă vezi vreo pereche greșită, trimite-mi-o.")
code("!python _check_real_cups_data.py")

md("## 8. Verifică ce surse gratuite funcționează din Colab (și pentru Europa / Conference League)\n"
   "Rulează o dată; trimite-mi `probe_report.txt`. Arată dacă football-data.co.uk și football-data.org răspund pentru cele 5 campionate "
   "(rezultate recente + etapa următoare), ce coloane au CSV-urile altor 7 campionate (Austria, Danemarca, Norvegia, Polonia, România, Suedia, Elveția) "
   "și dacă ESPN / TheSportsDB / ClubElo merg la tine — din sandbox-ul meu nu pot atinge niciun API de fotbal, deci nu o fac pe presupuneri.")
code('import getpass\n'
     'os.environ["FOOTBALL_DATA_ORG_KEY"] = FDORG_KEY or getpass.getpass("football-data.org key (Enter dacă nu ai): ")\n'
     "!python probe_sources.py")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
nbf.validate(nb)
nbf.write(nb, "cups_colab.ipynb")
print("scris cups_colab.ipynb cu", len(cells), "celule")
