"""
build_notebook.py
==================
Generează pl_predictor_colab.ipynb programatic (nbformat), nu editat manual
ca JSON — mai ușor de menținut corect. Rulează `python build_notebook.py`
după orice schimbare aici, ca să regenerezi notebook-ul.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md(
    "# Top 5 Ligi — Match Predictor — Colab\n"
    "Rulează celulele în ordine, de sus în jos. Presupune că ai încărcat deja folderul "
    "`pl_predictor` (toate fișierele `.py` + `requirements.txt`) undeva pe Google Drive — "
    "dacă nu l-ai încărcat încă, fă asta întâi din interfața web a Drive (drag & drop), apoi "
    "revino aici.\n\n"
    "Acoperă acum **5 ligi** (nu doar Premier League): Premier League (`PL`), La Liga (`PD`), "
    "Serie A (`SA`), Bundesliga (`BL1`), Ligue 1 (`FL1`) — vezi Pasul 0b mai jos ca să alegi. "
    "Fiecare ligă are propriul model salvat separat (nu se suprascriu între ele), deci poți "
    "antrena/folosi mai multe ligi în aceeași sesiune."
)

md("## 1. Montează Google Drive")
code("from google.colab import drive\ndrive.mount('/content/drive')")

md(
    "## 2. Intră în folderul proiectului și instalează pachetele\n"
    "Schimbă `PROJECT_DIR` mai jos dacă ai pus fișierele în alt loc pe Drive decât cel implicit."
)
code(
    'PROJECT_DIR = "/content/drive/MyDrive/pl_predictor"  # schimbă dacă e alt folder\n\n'
    "%cd $PROJECT_DIR\n"
    "!pip install -q -r requirements.txt"
)

md(
    "## 3. Variabile de mediu\n"
    "- `PL_PREDICTOR_DIR` — unde se salvează modelele (câte unul per ligă) + log-urile de "
    "predicții (câte unul per ligă). Îl punem tot pe Drive, ca să NU se piardă când Colab "
    "resetează runtime-ul.\n"
    "- `FOOTBALL_DATA_ORG_KEY` — sursa **implicită** pentru meciuri viitoare (planul gratuit "
    "acoperă sezonul curent, pentru toate cele 5 ligi de mai jos — nu doar Premier League). "
    "Cont gratuit: https://www.football-data.org/client/register\n"
    "- `API_FOOTBALL_KEY` (opțional) — doar dacă vrei și sursa alternativă/de rezervă "
    '(`source="api_football"` sau `"auto"` mai jos). Planul ei gratuit de regulă NU acoperă '
    "sezonul curent — util doar ca rezervă temporară dacă ai un plan plătit, sau pentru "
    '`"auto"` când football-data.org are o pană.\n\n'
    "Recomand Colab **Secrets** (iconița cheie 🔑 din bara laterală stângă → Add new secret) "
    "în loc să scrii cheile direct în celulă — exact genul de greșeală pe care `config.py` "
    "te avertizează explicit s-o eviți."
)
code(
    'import os\n\n'
    'os.environ["PL_PREDICTOR_DIR"] = "/content/drive/MyDrive/pl_predictor_data"\n\n'
    "from google.colab import userdata\n"
    'os.environ["FOOTBALL_DATA_ORG_KEY"] = userdata.get("FOOTBALL_DATA_ORG_KEY")\n\n'
    "# Opțional, doar dacă vrei și sursa de rezervă (vezi Pasul 5 -- source=\"auto\"):\n"
    '# os.environ["API_FOOTBALL_KEY"] = userdata.get("API_FOOTBALL_KEY")'
)

md(
    "## Pasul 0 — verificare rapidă a mediului (fără rețea, ~30s)\n"
    "Dacă asta trece, ai toate pachetele instalate corect."
)
code("!python _test_pipeline_e2e.py")

md(
    "## Pasul 0b — alege liga\n"
    "Coduri disponibile — `PL` (Premier League), `PD` (La Liga), `SA` (Serie A), `BL1` "
    "(Bundesliga), `FL1` (Ligue 1). Schimbă `LEAGUE` mai jos și restul notebook-ului îl "
    "folosește automat (antrenare, predicții, log de predicții — toate separate per ligă)."
)
code('LEAGUE = "PL"  # "PL" | "PD" | "SA" | "BL1" | "FL1"')

md(
    "### (Opțional, recomandat prima dată pe o ligă NOUĂ) — verifică `team_mapping`\n"
    "Tabelul de nume de echipe pentru Premier League a fost corectat live, de mai multe ori, "
    "pe baza unor erori reale din rulări anterioare — pentru celelalte 4 ligi, tabelul e "
    "construit din cunoștințe generale, NEVERIFICAT încă împotriva răspunsurilor reale ale "
    "API-urilor. Rulează celula de mai jos o dată, pentru liga aleasă mai sus, ÎNAINTE să ai "
    "încredere în predicții pe ea — dacă `fuzzy`/`unmatched` nu sunt goale, trimite-mi exact "
    "ce afișează, ca să extind `team_mapping._CANONICAL_TEAMS`."
)
code(
    "import sys\n"
    "sys.path.insert(0, PROJECT_DIR)\n"
    "import config, team_mapping, data_ingestion\n\n"
    "_fixtures_check = data_ingestion.fetch_upcoming_fixtures(league=LEAGUE, next_n=20)\n"
    '_raw_names = list(_fixtures_check["HomeTeam"]) + list(_fixtures_check["AwayTeam"])\n'
    'report = team_mapping.verify_team_coverage(_raw_names, "football_data_org", LEAGUE)\n'
    'print("Exacte:", len(report["exact"]))\n'
    'print("Fuzzy (VERIFICĂ manual):", report["fuzzy"])\n'
    'print("Nepotrivite:", report["unmatched"])'
)

md(
    "## Pasul 1 — antrenare (o singură dată per ligă, sau când vrei să reantrenezi cu date proaspete)\n"
    "Descarcă istoricul + Elo + xG pentru **`LEAGUE`** aleasă mai sus, optimizează hiperparametrii, "
    "evaluează pe un set de test nevăzut, apoi salvează modelul final (pe tot istoricul) în "
    "`PL_PREDICTOR_DIR` — pe Drive, deci persistă între sesiuni Colab, într-un fișier SEPARAT per "
    "ligă (nu se suprascriu între ele). Poate dura câteva minute — normal. **Sari peste celula asta** "
    "dacă ai deja un model salvat pentru liga asta de la o rulare anterioară.\n\n"
    "Vrei toate cele 5 ligi dintr-o dată, în loc de una câte una? Rulează în schimb "
    "`!python run_pipeline.py --all` (mai lent — antrenează pe rând toate 5)."
)
code("!python run_pipeline.py --league {LEAGUE}")

md(
    "## Pasul 2 — importă modulul, pentru lucru interactiv\n"
    "De aici încolo lucrăm direct cu funcțiile Python (nu `!python ...`), ca să vedem tabelele ca "
    "DataFrame-uri Colab native și să le putem prelucra mai departe."
)
code(
    "import sys\n"
    "sys.path.insert(0, PROJECT_DIR)\n\n"
    "import config, team_mapping, data_ingestion, feature_engineering, modeling\n"
    "import evaluation, backtesting, poisson_model, scorer_model, inference"
)

md(
    "### Ai înlocuit vreun fișier `.py` pe Drive cu o versiune nouă?\n"
    "Rulează celula de mai jos **de fiecare dată** înainte de a continua — un `import` simplu NU "
    "recitește un fișier deja încărcat în sesiunea curentă (modulele Python rămân cache-uite). "
    "Dacă tot dai de erori ciudate (\"unexpected keyword argument\", \"has no attribute\") după ce "
    "ai rulat asta, înseamnă că fișierul de pe Drive nu e cel mai recent — cea mai sigură variantă "
    "rămâne **Runtime → Restart session**, apoi rulezi din nou de la Pasul 1."
)
code(
    "import importlib\n"
    "for mod in [config, team_mapping, data_ingestion, feature_engineering, modeling,\n"
    "            evaluation, backtesting, poisson_model, scorer_model, inference]:\n"
    "    importlib.reload(mod)"
)

md(
    "## Pasul 3 — predicție pentru o etapă specifică, cu cote reale\n"
    "`matchday=3` cere direct etapa cu acel număr (schimbă la ce etapă vrei). Dacă etapa e deja "
    "jucată, `Status` va fi `FINISHED` și vezi automat `ActualScore` lângă `PredictedScore`.\n\n"
    "`source`:\n"
    '- `"football_data_org"` (implicit) — nu trebuie specificat.\n'
    '- `"api_football"` — forțează cealaltă sursă.\n'
    '- `"auto"` — încearcă football_data_org, iar dacă eșuează (ex. site picat temporar), trece '
    "automat la api_football, cu warning clar la fiecare pas.\n\n"
    "Fișierul de cote trebuie să fie în același folder de pe Drive — schimbă numele mai jos dacă "
    "al tău e diferit, sau pune `odds_csv=None` dacă nu ai unul. **Notă**: fișierul de cote de "
    "exemplu inclus (`cote_gw_2026-09-04.csv`) e pentru Premier League — pentru altă ligă, "
    "pregătește-ți propriul CSV cu aceleași coloane (`Date,HomeTeamCanon,AwayTeamCanon,AvgH,AvgD,AvgA`), "
    "folosind numele canonice din `team_mapping` pentru liga respectivă."
)
code(
    "results = inference.predict_upcoming(\n"
    "    league=LEAGUE,\n"
    "    matchday=3,\n"
    '    source="auto",  # sau "football_data_org" / "api_football"\n'
    '    odds_csv="cote_gw_2026-09-04.csv",  # schimbă cu fișierul tău de cote, sau None\n'
    ")\n"
    "results"
)

md(
    "## Pasul 4 — diferența model vs. piață (edge)\n"
    "O valoare pozitivă mare la `EdgeHome`/`EdgeDraw`/`EdgeAway` = modelul crede că e mai probabil "
    "decât spune piața — un potențial pariu de valoare."
)
code(
    'results["EdgeHome"] = results["ProbHome"] - results["ImpliedProbHome"]\n'
    'results["EdgeDraw"] = results["ProbDraw"] - results["ImpliedProbDraw"]\n'
    'results["EdgeAway"] = results["ProbAway"] - results["ImpliedProbAway"]\n'
    "results"
)

md(
    "## Pasul 5 — marcatori / pasatori oricând, pentru aceeași etapă\n"
    "Separat de predicția principală — aduce propriile date (jucători Understat), poate dura "
    "câteva minute (fetch mai greu decât cel de echipe)."
)
code('player_results = inference.predict_player_markets(league=LEAGUE, matchday=3, source="auto")\nplayer_results')

md(
    "## Pasul 6 — recomandări (NU e sfat financiar)\n"
    "Două tipuri, marcate distinct în coloana `Tip`:\n"
    "- **VALOARE** — doar la 1X2, doar dacă ai dat `odds_csv` mai sus. Compară direct cu piața reală.\n"
    "- **ÎNCREDERE MODEL** — pentru Peste/Sub goluri, BTTS, marcator, pasator. Nu avem cote reale de "
    'piață pentru piețele astea, deci NU e valoare dovedită — doar "modelul e foarte încrezător".'
)
code("recs = inference.generate_betting_recommendations(results, player_results)\nrecs")

md(
    "## Pasul 7 — exportă predicțiile (descărcare automată)\n"
    "Salvează într-un CSV cu o coloană `ActualScore` — deja completată automat pentru meciurile "
    "jucate, goală pentru restul, ca s-o completezi manual mai târziu. Numele fișierului include "
    "codul ligii, ca să nu amesteci exporturi de la ligi diferite."
)
code('inference.export_predictions(results, filename=f"predictii_{LEAGUE}_etapa3.csv")')

md(
    "## Pasul 8 — evaluare (rulezi ASTA mai târziu, după ce completezi scorurile)\n"
    "Deschide CSV-ul exportat mai sus (descărcat local, sau reîncarcă-l pe Colab dacă l-ai editat "
    "pe alt calculator), completează manual coloana `ActualScore` (format `\"2-1\"`) pentru "
    "meciurile fără scor automat, reîncarcă fișierul aici (bara laterală stângă → Files → upload), "
    "apoi rulează:"
)
code('metrics = inference.evaluate_predictions(f"predictii_{LEAGUE}_etapa3.csv")\nmetrics')

nb["cells"] = cells

if __name__ == "__main__":
    with open("pl_predictor_colab.ipynb", "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook scris cu {len(cells)} celule.")
