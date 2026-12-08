"""
build_site_notebook.py -- generează site_colab.ipynb: notebook-ul MINIM pentru site-ul «Tabloul zilei».
Șase celule de rulat în ordine, fără interfața cu widgeturi și fără teste; produce `site/index.html` și îl descarcă.
Rulează `python build_site_notebook.py` după orice schimbare aici ȘI după orice schimbare a codului proiectului: notebook-ul CONȚINE codul
(o arhivă comprimată, într-o celulă ascunsă), deci e singurul fișier pe care îl încarci în Colab; la rulare, Pasul 1 instalează codul în Drive
dacă versiunea din Drive diferă de cea din notebook.
"""
import ast
import base64
import hashlib
import io
import zipfile
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
EXTRA_FILES = ["requirements.txt", "README.md"]
DATA_SUFFIXES = (".json", ".csv", ".html", ".txt")


def project_files() -> list[str]:
    """Doar ce are nevoie `build_site.py`: modulele .py din care e importat (analiză statică) + fișierele de date pe care le numesc ele + README / requirements."""
    names = {p.stem for p in HERE.glob("*.py")}
    todo, seen, src = ["build_site", "email_alerts"], set(), ""            # email_alerts nu e importat de build_site, dar notebook-ul îl rulează (Pasul 4b)
    while todo:
        m = todo.pop()
        if m in seen:
            continue
        seen.add(m)
        text = (HERE / f"{m}.py").read_text(encoding="utf-8")
        src += text
        for n in ast.walk(ast.parse(text)):
            if isinstance(n, ast.Import):
                mods = [a.name.split(".")[0] for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                mods = [n.module.split(".")[0]]
            else:
                continue
            todo += [x for x in mods if x in names and x not in seen]
    files = [f"{m}.py" for m in sorted(seen)]
    files += sorted(f.name for f in HERE.iterdir() if f.is_file() and f.suffix in DATA_SUFFIXES and f.name not in EXTRA_FILES and f.name in src)
    return files + [f for f in EXTRA_FILES if (HERE / f).exists()]


def embedded_code() -> tuple[str, str, list[str]]:
    """(versiune, arhiva zip în base64, lista fișierelor). Arhiva e deterministă (date fixe), versiunea = hash-ul conținutului."""
    files, buf, h = project_files(), io.BytesIO(), hashlib.sha256()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            data = (HERE / f).read_bytes()
            h.update(f.encode() + b"\0" + data)
            zi = zipfile.ZipInfo(f"pl_predictor/{f}", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, data)
    return h.hexdigest()[:12], base64.b64encode(buf.getvalue()).decode("ascii"), files

VERSION, B64, CODE_FILES = embedded_code()
nb = nbf.v4.new_notebook()
cells = []


def md(t):
    cells.append(nbf.v4.new_markdown_cell(t))


def code(t):
    cells.append(nbf.v4.new_code_cell(t))


md("# Tabloul zilei — meciurile zilei, pariuri propuse și istoric\n"
   "Rulezi **celulele de mai jos, de sus în jos** (săgeata ▶ din stânga fiecăreia, sau Runtime → Run all). La final primești un fișier `index.html` "
   "pe care îl deschizi în orice browser (și pe telefon), cu patru secțiuni: **Meciuri** (predicțiile fiecărei zile), **Pariuri propuse** (pe fiecare zi), "
   "**Istoric** (ce am prezis față de ce s-a întâmplat, acuratețea pe zile) și **Simulări** (clasamentele finale simulate de 20 000 de ori: cine ajunge în primele 8, în baraj, cine câștigă campionatul, cine retrogradează).\n\n"
   "**Ce ai nevoie:** doar un cont Google (pentru Colab și Drive). **Nu încarci nicio arhivă:** codul proiectului e inclus în acest notebook (celula ascunsă de la Pasul 1). "
   "Opțional, dar recomandat: o cheie gratuită de la football-data.org (fără ea, Champions League 2026-27 și programul meciurilor viitoare lipsesc). Europa și Conference League se completează dintr-un fișier CSV (Pasul 3b). "
   "Încă o cheie opțională, The Odds API, aduce cotele caselor pentru meciurile din cupele europene (Pasul 3).\n\n"
   "**Prima dată:** 3–8 minute. **Apoi, zilnic:** deschizi notebook-ul și apeși Runtime → Run all. **Când primești de la mine o versiune nouă, încarci doar acest fișier `site_colab.ipynb`** (în Colab: File → Upload notebook) și dai Run all: Pasul 1 vede că versiunea e alta și înlocuiește singur codul din Drive (istoricul și datele rămân neatinse).\n\n"
   "**Istoricul tău real** (predicțiile făcute înainte de meci) se păstrează în Google Drive, în folderul `pl_predictor_data/history`. "
   "Se adună doar dacă rulezi periodic, de preferință în fiecare zi, înainte de meciuri: o predicție făcută după meci n-ar mai fi o predicție. "
   "Nu șterge acest folder și nu pune `USE_DRIVE = False`: fără Drive, istoricul se pierde la închiderea Colab.\n\n"
   "Dacă o celulă dă eroare, citește secțiunea «Dacă ceva nu merge» de la final și trimite-mi textul erorii.")

md("## Pasul 1. Instalează codul în Google Drive (automat)\n"
   "Rulează celula și permite accesul la Drive. Codul proiectului vine din notebook (celula **Codul proiectului**, ascunsă: apasă pe titlu ca să o vezi, nu e nevoie să o editezi) și se pune în `MyDrive/pl_predictor`. "
   "De fiecare dată celula compară versiunea din Drive cu cea din notebook: dacă diferă (prima rulare sau un notebook nou), instalează codul nou; altfel nu face nimic. "
   "Istoricul și datele descărcate sunt în alt folder (`pl_predictor_data`) și nu se ating.")
cells.append(nbf.v4.new_code_cell(
    "#@title Codul proiectului (inclus în notebook; nu-l edita)\n"
    f'CODE_VERSION = "{VERSION}"\n'
    f"# {len(CODE_FILES)} fișiere: " + ", ".join(CODE_FILES) + "\n"
    "CODE_B64 = (\n" + "\n".join(f'    "{B64[k:k + 120]}"' for k in range(0, len(B64), 120)) + "\n)"))
cells[-1].metadata["cellView"] = "form"
code('USE_DRIVE = True      # True = proiectul și istoricul rămân pe Drive între zile (recomandat). False = totul dispare la închiderea Colab\n'
     "\n"
     "import base64, glob, io, os, sys, zipfile\n"
     "\n"
     'if "CODE_B64" not in globals():\n'
     '    raise SystemExit("Rulează mai întâi celula «Codul proiectului» de mai sus (sau Runtime → Run all).")\n'
     "\n"
     "if USE_DRIVE:\n"
     "    from google.colab import drive\n"
     '    drive.mount("/content/drive")\n'
     '    ROOT = "/content/drive/MyDrive/pl_predictor"\n'
     "else:\n"
     '    ROOT = "/content/pl_predictor_unzipped"\n'
     "os.makedirs(ROOT, exist_ok=True)\n"
     'stamp = os.path.join(ROOT, ".code_version")\n'
     'have = open(stamp).read().strip() if os.path.exists(stamp) else None\n'
     "# codul din notebook e împachetat cu prefixul «pl_predictor/»: folderul proiectului e EXACT acesta (nu «cel mai scurt build_site.py» din Drive, care putea fi o copie veche)\n"
     'PROJECT_DIR = os.path.join(ROOT, "pl_predictor")\n'
     'if not os.path.exists(os.path.join(PROJECT_DIR, "build_site.py")) or have != CODE_VERSION:\n'
     '    with zipfile.ZipFile(io.BytesIO(base64.b64decode("".join(CODE_B64)))) as z:\n'
     "        z.extractall(ROOT)\n"
     '    open(stamp, "w").write(CODE_VERSION)\n'
     '    print("Cod instalat / actualizat în Drive: versiunea", CODE_VERSION, "(înainte:", have or "nimic", ")")\n'
     "else:\n"
     '    print("Codul din Drive e la zi: versiunea", CODE_VERSION)\n'
     'if not os.path.exists(os.path.join(PROJECT_DIR, "build_site.py")):\n'
     '    raise SystemExit(f"Nu găsesc {PROJECT_DIR}/build_site.py după instalare. Verifică spațiul liber din Drive și rulează celula din nou.")\n'
     "os.chdir(PROJECT_DIR)\n"
     "# alte directoare din calea de import cu o copie a proiectului (de pildă fișiere încărcate de mână în /content) ar putea câștiga la «import»: le scot\n"
     "_old = [p for p in sys.path if os.path.abspath(p or '.') != PROJECT_DIR and os.path.exists(os.path.join(p or '.', 'build_site.py'))]\n"
     "sys.path[:] = [p for p in sys.path if p not in _old and os.path.abspath(p or '.') != PROJECT_DIR]\n"
     "sys.path.insert(0, PROJECT_DIR)\n"
     "if _old:\n"
     '    print("Atenție: am găsit o copie veche a proiectului în", _old, "— o ignor (după ce Pasul 4 merge, poți șterge fișierele acelea).")\n'
     "# module încărcate deja în această sesiune din codul VECHI: le scot, ca următorul «import» să citească codul de pe disc\n"
     "for _f in glob.glob(os.path.join(PROJECT_DIR, '*.py')):\n"
     "    sys.modules.pop(os.path.basename(_f)[:-3], None)\n"
     'print("Proiect găsit în:", PROJECT_DIR, "·", len(glob.glob("*.py")), "fișiere .py")')

md("## Pasul 2. Instalează pachetele (~1 minut)")
code("!pip install -q -r requirements.txt")

md("## Pasul 3. Cheia football-data.org (opțional, recomandat)\n"
   "**O obții așa** (gratuit): intră pe https://www.football-data.org/client/register și creează contul. Cheia (token-ul API, un șir de litere și cifre) "
   "o primești pe email și o găsești și în contul tău de pe site (caută și în Spam). Planul gratuit acoperă Champions League și cele 5 campionate "
   "(Europa League, Conference League și faza de ligă din Champions League vin și din fișierul `europa.csv`, ținut la zi automat: vezi Pasul 3b; cheia rămâne necesară pentru eliminatoriile Champions League și pentru programul campionatelor).\n\n"
   "**O pui în Colab ca să nu o scrii în cod:** în bara din stânga apasă iconița cu cheie 🔑 (**Secrets**) → **Add new secret** → "
   "Name: `FOOTBALL_DATA_ORG_KEY`, Value: cheia ta → pornește comutatorul **Notebook access**. Apoi rulează celula.\n\n"
   "Nu ai cheie sau n-o găsești? Apasă Enter la întrebare: pagina se construiește oricum, doar cu date mai vechi (pagina te avertizează sus).\n\n"
   "**A doua cheie, tot opțională: The Odds API** (https://the-odds-api.com, plan gratuit). Aduce cotele caselor de pariuri pentru meciurile următoare din Champions / Europa / Conference League "
   "(pentru cele 5 campionate cotele Bet365 vin oricum de la football-data.co.uk, fără cheie). Se pune ca secret, la fel: Name `ODDS_API_KEY`, Value: cheia, «Notebook access» pornit. "
   "Nu ți se cere la tastatură: dacă secretul lipsește, cupele rămân fără cote și pagina se face la fel. "
   "**N-am putut testa serviciul pe date reale** (de unde am scris codul nu ajung la el; formatul răspunsului l-am urmat după documentația lor, dar l-am încercat doar pe răspunsuri făcute de mână). "
   "Un apel costă ~2 credite pe competiție (după documentația lor); limita planului gratuit, în jur de 500 de credite pe lună, am găsit-o doar pe un blog, nu pe pagina lor, deci o verifici și o urmărești tu în contul lor. "
   "Ca să nu le irosească, codul apelează o competiție doar dacă are meci în următoarele 3 zile, refolosește răspunsul mai nou de 8 ore (salvat în Drive, în `history`) și se oprește sub 15 credite rămase. "
   "În log, liniile «The Odds API» spun ce a mers.\n\n"
   "**A treia cheie, tot opțională: API-Football** (https://www.api-football.com, plan gratuit, 100 de cereri pe zi). Aduce LOTURILE DE START (apar cu 20–40 de minute înainte de meci) și absenții (accidentați / suspendați) "
   "pentru meciurile de azi și de mâine. Secret: Name `API_FOOTBALL_KEY`, Value: cheia, «Notebook access» pornit; fără el pagina se face la fel, fără aceste rânduri. "
   "**Informația se afișează și scoate absenții confirmați din tabelul «cine ar putea marca», dar NU schimbă probabilitățile 1X2**: pe 1135 de meciuri de Premier League testul n-a arătat niciun câștig peste cotele casei (README 8.21). "
   "Din Colab, fiind rulat de obicei dimineața, lotul de start de obicei nu e încă anunțat; automat pe GitHub (rulări la 14:30 și 19:30 UTC) are șanse mai bune. "
   "**N-am putut testa serviciul pe date reale**; formatul răspunsului pentru accidentări e din memorie, deci dacă în log apar «rânduri care n-au putut fi citite», trimite-mi linia.\n\n"
   "**Pentru ponturile pe e-mail (Pasul 4b), tot opțional:** trei secrete, la fel (Name, Value, «Notebook access» pornit): `EMAIL_TO` (adresa ta; mai multe, separate prin virgulă), `EMAIL_USER` (contul din care se trimite) și `EMAIL_PASSWORD`. "
   "**Cu Gmail** contul trebuie să aibă verificarea în doi pași pornită, iar `EMAIL_PASSWORD` e o «parolă pentru aplicații» de 16 caractere "
   "(myaccount.google.com → Securitate → Parole pentru aplicații), **NU parola contului**; poți folosi chiar același cont pentru `EMAIL_TO` și `EMAIL_USER`. "
   "Alt furnizor: adaugă și `EMAIL_HOST` (și `EMAIL_PORT`; implicit 465 cu SSL, orice alt port cere STARTTLS). Parola nu se afișează nicăieri.")
code("import getpass, os\n"
     "\n"
     "FDORG_KEY = None\n"
     "try:\n"
     "    from google.colab import userdata\n"
     '    FDORG_KEY = userdata.get("FOOTBALL_DATA_ORG_KEY")\n'
     "except Exception:\n"
     "    pass            # secretul nu există sau notebook-ul n-are acces: te întreb mai jos\n"
     "if not FDORG_KEY:\n"
     '    FDORG_KEY = getpass.getpass("Cheia football-data.org (Enter dacă n-ai): ").strip() or None\n'
     'print("cheie football-data.org:", "da" if FDORG_KEY else "nu")\n'
     "\n"
     "ODDS_API_KEY = None\n"
     "try:\n"
     "    from google.colab import userdata\n"
     '    ODDS_API_KEY = userdata.get("ODDS_API_KEY") or None\n'
     "except Exception:\n"
     "    pass            # fără secret: cupele europene rămân fără cote de la casă\n"
     'print("cheie The Odds API:", "da" if ODDS_API_KEY else "nu (cupele europene fără cote)")\n'
     "\n"
     "API_FOOTBALL_KEY = None\n"
     "try:\n"
     "    from google.colab import userdata\n"
     '    API_FOOTBALL_KEY = userdata.get("API_FOOTBALL_KEY") or None\n'
     "except Exception:\n"
     "    pass            # fără secret: nu apar loturile de start / absenții\n"
     'print("cheie API-Football:", "da" if API_FOOTBALL_KEY else "nu (fără loturi de start / absenți)")\n'
     "\n"
     "# e-mail (opțional): secretele trec în mediul acestei sesiuni; valorile NU se afișează\n"
     "try:\n"
     "    from google.colab import userdata\n"
     "except Exception:\n"
     "    userdata = None\n"
     'for _k in ("EMAIL_TO", "EMAIL_USER", "EMAIL_PASSWORD", "EMAIL_HOST", "EMAIL_PORT", "EMAIL_FROM"):\n'
     "    try:\n"
     "        _v = userdata.get(_k) if userdata else None\n"
     "    except Exception:\n"
     "        _v = None            # secretul nu există sau notebook-ul n-are acces\n"
     "    if _v:\n"
     "        os.environ[_k] = _v\n"
     '_mail_ok = all(os.environ.get(_k) for _k in ("EMAIL_TO", "EMAIL_USER", "EMAIL_PASSWORD"))\n'
     'print("e-mail:", "configurat (Pasul 4b poate trimite)" if _mail_ok else "nu (fără ponturi pe e-mail)")\n'
     "\n"
     '_data = "/content/drive/MyDrive/pl_predictor_data" if USE_DRIVE else "/content/pl_predictor_data"\n'
     'os.environ["PL_PREDICTOR_DIR"] = _data      # aici se salvează datele descărcate\n'
     "os.makedirs(_data, exist_ok=True)")

md("## Pasul 3b. Champions League (faza de ligă), Europa League și Conference League (fișierul `europa.csv`)\n"
   "Nicio sursă gratuită pe care am putut-o verifica nu dă oficial rezultatele și programul Europa / Conference League din 2026-27 (football-data.org nu le include în planul gratuit; openfootball se oprește în 2025). "
   "Champions League are programul și rezultatele de la football-data.org (cu cheie), dar faza de ligă (etapele 1–8, până pe 27 ianuarie 2027) e **și în același fișier**, ca să apară și fără cheie; eliminatoriile, care încep în februarie 2027, au nevoie de cheie. "
   "De aceea vin dintr-un fișier CSV, `pl_predictor_data/europa.csv` din Drive, pe care **Pasul 4 îl ține la zi singur**: (1) îl creează din fișierul livrat în arhivă (completat de mine până la **25–26 noiembrie 2026** pentru rezultate, "
   "cu **calendarul complet al fazei de ligă**: Europa League până la etapa 8 din 28 ianuarie 2027, Conference League până la etapa 6 din 17 decembrie 2026; datele din sursele UEFA.com, Wikipedia și presa) "
   "sau îi adaugă rândurile și scorurile care îi lipsesc, fără să suprascrie vreun scor al tău; (2) încearcă să completeze scorurile și orele de la ESPN. "
   "**Partea cu ESPN n-am putut-o verifica pe date reale** (de unde am scris codul nu ajung la ESPN): în log, liniile «ESPN CL ...», «ESPN EL ...» și «ESPN ECL ...» spun câte meciuri au venit; dacă scrie «0 meciuri», nu merge și rămâne CSV-ul.\n\n"
   "Ce vezi în log după Pasul 4 și ce faci: **CONFLICT scor** = ESPN și CSV diferă (rămâne CSV-ul); **DE VERIFICAT** = meci terminat cu prelungiri/penalty-uri (pui tu scorul de la 90 de minute); "
   "**DE ADĂUGAT** = meci de la ESPN care nu e în CSV (îl adaugi tu, cu etapa și țara echipelor, sau îmi ceri să-l pun în arhivă); **ATENȚIE ... fără scor** = meci din trecut fără rezultat. "
   "Pagina arată același lucru sus, într-un banner «Europa / Conference League: verifică datele». Editarea de mână rămâne posibilă: Drive → dublu clic pe fișier → «Deschide cu Foi de calcul Google». "
   "Coloane: `Date`, `Time` (ora de pe UEFA.com, Europa Centrală), `Competition` (CL / EL / ECL), `Stage`, `Home`, `HomeCountry`, `Away`, `AwayCountry` (cod din 3 litere), `FTHG`, `FTAG` (goluri după 90 de minute; un rând cu un singur scor e ignorat și raportat). "
   "Cluburile care nu sunt în date se creează dacă scrii țara și apar cu avertisment de «rating nesigur».\n\n"
   "Dacă fișierul rămâne în urmă, pagina te avertizează singură («Datele nu sunt la zi», meciuri «fără rezultat în date»), iar predicțiile pentru Europa / Conference League se fac cu ratinguri vechi.")
code("import shutil\n"
     "from pathlib import Path\n"
     "import build_site\n"
     "\n"
     'mine = Path(os.environ["PL_PREDICTOR_DIR"]) / build_site.EURO_CSV_NAME\n'
     "if not mine.exists():\n"
     '    print("Încă n-ai europa.csv în Drive: Pasul 4 îl creează din fișierul livrat (și îl completează de la ESPN dacă merge).")\n'
     "    mine = build_site.SHIPPED_EURO_CSV\n"
     "import pandas as pd\n"
     "e = pd.read_csv(mine, dtype=str, keep_default_na=False)\n"
     'e["jucat"] = e["FTHG"] != ""\n'
     'print("Fișierul tău:", mine)\n'
     "for comp, g in e.groupby('Competition'):\n"
     '    print(f"  {comp}: {len(g)} rânduri, {int(g[\'jucat\'].sum())} jucate (ultimul rezultat: {g[g[\'jucat\']][\'Date\'].max()}), următorul meci: {g[~g[\'jucat\']][\'Date\'].min()}")')

md("## Pasul 4. Construiește pagina (3–8 minute prima dată, mai puțin după aceea)\n"
   "`DAYS_BACK` / `DAYS_AHEAD` = câte zile în urmă și înainte să includă. **La prima rulare pune 60 în urmă**: așa ai de la început și zilele reconstituite din trecut (modelul prezice «ca din trecut», fără să vadă rezultatul) ca să vezi cum merge; "
   "mai târziu 30 e destul, iar istoricul real rămâne în registru.\n\n"
   "Pune `OFFLINE = True` doar dacă sursele de rezultate nu răspund: folosește atunci doar istoricul deja descărcat (mai vechi); `europa.csv` tot se îmbină cu fișierul livrat, dar fără ESPN.\n\n"
   "Celula adaugă în registru predicțiile pentru meciurile de jucat, le leagă pe cele vechi de rezultatele apărute și scrie ce s-a întâmplat. "
   "La final scrie și ce date lipsesc («ATENȚIE ...»): asta înseamnă că pagina a pus bannerul de date vechi.\n\n"
   "**Cote:** celula citește direct de la football-data.co.uk cotele Bet365 ale sezonului curent și ale meciurilor următoare (5 campionate), iar cu cheia The Odds API (Pasul 3) și pe cele ale meciurilor din cupele europene din următoarele zile. "
   "Dacă un meci are cote, **ele sunt baza probabilităților din pagină**: matricea de scor a modelului e re-ponderată ca să se potrivească cu piața (cotele fără marja casei), iar probabilitățile proprii ale modelului rămân salvate separat. "
   "Motivul: pe 10 794 de meciuri din top 5, cotele Bet365 au bătut modelul (README 8.15 și 8.17), iar cel mai bun amestec a dat greutate zero modelului. "
   "**Asta nu înseamnă că ai un avantaj față de casă**: predicțiile cu piața ca bază sunt, pe scurt, cotele casei fără marjă, plus scorurile probabile și piețele derivate (peste/sub, ambele marchează); nu garantează câștig. "
   "Fără cote pentru un meci (de pildă cupele fără cheie), rămâne modelul propriu, cu corecția învățată din istoric dacă a trecut de poarta ei. "
   "În log vezi, pe fișier, ce a mers (`Cote Bet365 (football-data.co.uk): E0: ok 380 rânduri, ...`, «The Odds API ...»). Dacă o sursă nu merge, pagina se face oricum.\n\n"
   "**Simulări:** la final celula simulează de 20 000 de ori restul sezonului pentru fiecare competiție al cărei calendar e complet în date (faza de ligă din Europa / Conference League și campionatele); "
   "o competiție cu calendar incomplet e sărită, cu motivul scris în log și în pagină. Durează câteva secunde. Simulările nu sunt validate istoric (README 8.20) și nu știu accidentări sau rotații.")
code("import glob, importlib, inspect, os, sys\n"
     "\n"
     'if "PROJECT_DIR" not in globals():\n'
     '    raise SystemExit("Rulează mai întâi Pasul 1 (celula care instalează codul), apoi Pasul 3 și aceasta.")\n'
     "# import proaspăt, exact din folderul instalat la Pasul 1, indiferent ce a încărcat înainte sesiunea\n"
     "for _f in glob.glob(os.path.join(PROJECT_DIR, '*.py')):\n"
     "    sys.modules.pop(os.path.basename(_f)[:-3], None)\n"
     "importlib.invalidate_caches()\n"
     'build_site = importlib.import_module("build_site")\n'
     "\n"
     '_need = ("euro_fetch", "odds_api_key", "simulate", "availability_key", "with_stats")\n'
     "_lipsa = [p for p in _need if p not in inspect.signature(build_site.build).parameters]\n"
     "if _lipsa:\n"
     '    raise SystemExit(f"build_site a fost încărcat din {build_site.__file__} și îi lipsesc parametrii {_lipsa}: e o copie VECHI a codului, nu cea din notebook (versiunea {CODE_VERSION}). Trimite-mi acest mesaj.")\n'
     'print("cod încărcat din:", os.path.dirname(build_site.__file__), "· versiunea", CODE_VERSION)\n'
     "\n"
     "DAYS_BACK, DAYS_AHEAD = 60, 14\n"
     "OFFLINE = False\n"
     "\n"
     'payload = build_site.build("site/index.html", days_back=DAYS_BACK, days_ahead=DAYS_AHEAD, fdorg_key=FDORG_KEY, offline=OFFLINE, euro_fetch=True, odds_api_key=ODDS_API_KEY, availability_key=API_FOOTBALL_KEY)\n'
     'm = payload["meta"]\n'
     'mk = m["market"]\n'
     'print(f"Meciuri din pagină cu cote Bet365: {mk[\'n_odds\']}" + (f"; pe {mk[\'window\'][\'n\']} jucate: log-loss model {mk[\'window\'][\'model\'][\'ll\']:.3f} vs piață {mk[\'window\'][\'market\'][\'ll\']:.3f}" if mk.get("window") else ""))\n'
     's = payload.get("sims")\n'
     'if s:\n'
     '    print("Simulări făcute:", ", ".join(c["short"] for c in s["comps"]) or "niciuna")\n'
     '    for k in s["skipped"]:\n'
     '        print(f"  sărită: {k[\'label\']} — {k[\'reason\']}")\n'
     '    if s.get("error"):\n'
     '        print("  EROARE la simulări (pagina s-a făcut oricum):", s["error"])\n'
     'print(f"\\nGata: {m[\'n\']} meciuri între {m[\'start\']} și {m[\'end\']} ({m[\'n_played\']} jucate, {m[\'n_upcoming\']} de jucat).")\n'
     'h = payload["history"]["ledger"] if payload.get("history") else None\n'
     'if h:\n'
     '    print(f"Registru: {h[\'matches\']} meciuri; predicții reale cu rezultat: {h[\'forward_resolved\']}, în așteptare: {h[\'forward_pending\']}. Folder: " + os.environ["PL_PREDICTOR_DIR"] + "/history")')

md("## Pasul 4b (opțional). Trimite ponturile pe e-mail\n"
   "Folosește `payload`-ul făcut la Pasul 4 (deci rulează Pasul 4 întâi). **Rulează-l înainte de meciuri.** Alegi ce se trimite: `\"morning\"` = ponturile zilei (pariurile propuse, clasamentul meciurilor după șansă, statisticile propuse "
   "cu nota și cât au ieșit în test, toate meciurile cu 1X2); `\"prematch\"` = doar meciurile care încep în cel mult 90 de minute, cu loturile de start dacă ai `API_FOOTBALL_KEY`; `\"evening\"` = ce a ieșit; `\"all\"` = cele trei. "
   "Un fel de mesaj pleacă o singură dată pe zi (starea e în Drive, `pl_predictor_data/email_state.json`), deci poți rula celula de mai multe ori fără să primești duplicate. "
   "**Prima dată pune `EMAIL_TEST = True`**: trimite un mesaj de probă și arată dacă parola și serverul merg (verifică și dosarul Spam). "
   "Dacă folosești și GitHub Actions cu aceleași secrete, nu rula ambele pentru același fel de mesaj: ai primi dublu.\n\n"
   "**Ce NU promit:** ponturile din e-mail sunt cele din pagină, cu aceleași limite: în testul meu piața (cotele casei) a fost mai precisă decât modelul, iar statisticile (cornere, cartonașe, suturi, faulturi) nu au cote de comparat. "
   "Din sandbox n-am putut încerca un server SMTP real: trimiterea am testat-o pe servere locale false, deci primul e-mail real (de probă) e testul adevărat.")
code("import email_alerts, cups_site\n"
     "\n"
     'EMAIL_KIND = "morning"      # "morning" | "prematch" | "evening" | "all"\n'
     "EMAIL_TEST = False          # True = trimite doar un e-mail de probă (verifică parola și serverul)\n"
     "EMAIL_DRY_RUN = False       # True = arată mesajul aici, fără să-l trimită și fără să scrie starea\n"
     "\n"
     "_st = email_alerts.settings_from_env(os.environ)\n"
     "if EMAIL_TEST:\n"
     '    email_alerts.send_plain(_st, email_alerts.test_email(), what="probă")\n'
     "else:\n"
     '    _rep = email_alerts.run(cups_site.clean(payload), os.path.join(os.environ["PL_PREDICTOR_DIR"], "email_state.json"), _st, only=EMAIL_KIND, dry_run=EMAIL_DRY_RUN)\n'
     '    print("trimise:", _rep["sent"] or "nimic", "· sărite:", _rep["skipped"] or "nimic", "· erori:", _rep["errors"] or "niciuna")')

md("## Pasul 5. Vezi pagina aici și descarc-o\n"
   "Prima celulă o afișează în Colab. A doua o descarcă: deschide fișierul `index.html` din folderul Descărcări cu dublu clic (se deschide în browser) — "
   "merge și pe telefon (îl trimiți ție pe email / WhatsApp / Drive și îl deschizi în Chrome sau Safari), și nu are nevoie de internet în afară de fonturi. "
   "Folosește cele patru butoane de sus: **Meciuri**, **Pariuri propuse**, **Istoric**, **Simulări**. În **Istoric** ai și «Jurnalul meu de pariuri (CLV)» și exportul istoricului (README 8.18); a doua descărcare, `istoric_predictii.csv`, e același istoric ca fișier. "
   "În **Simulări** alegi competiția și apeși pe o echipă ca să vezi distribuția locurilor; sus scrie pe ce date s-au făcut și ce nu știu (README 8.20).")
code("import html as _html\n"
     "from IPython.display import HTML, display\n"
     "\n"
     'page = open("site/index.html", encoding="utf-8").read()\n'
     'display(HTML(\'<iframe style="width:100%;height:900px;border:1px solid #bbb" srcdoc="\' + _html.escape(page, quote=True) + \'"></iframe>\'))')
code('from google.colab import files\n'
     'import os\n'
     'files.download("site/index.html")\n'
     'if os.path.exists("site/istoric_predictii.csv"):                     # istoricul public al predicțiilor făcute înainte de meci (README 8.18)\n'
     '    files.download("site/istoric_predictii.csv")')

md("## Pasul 6 (opțional). Măsoară din nou modelul față de cotele casei\n"
   "În arhivă vine deja rezultatul (`odds_benchmark.json`, calculat pe 2026-11-03 pe 10 794 de meciuri din top 5): modelul **nu bate** cotele Bet365. "
   "Celula de mai jos îl recalculează cu datele de azi (descarcă istoricul de cote dintr-un set public GitHub, reantrenează «ca din trecut» pe mai multe sezoane; durează câteva minute). "
   "Rezultatul (inclusiv tabelul «Când modelul și casa nu sunt de acord» și comparatorul «Compară cu Betano / Bet365» din detaliul fiecărui meci, README 8.17) se scrie în `odds_benchmark.json`; la următoarea rulare a Pasului 4 pagina îl folosește în «Istoric → Față de piață».")
code("!python odds_benchmark.py --out odds_benchmark.json")

md("## Dacă ceva nu merge\n"
   "* **`TypeError: build() got an unexpected keyword argument ...`**, sau «build_site a fost încărcat din ... și îi lipsesc parametrii ...» după ce ai încărcat un notebook nou — a rămas cod vechi undeva (în sesiune, în Drive sau în fișiere puse de mână în `/content`). "
   "Pașii 1 și 4 folosesc acum exact folderul `MyDrive/pl_predictor/pl_predictor`, ignoră alte copii din calea de import și scriu de unde au încărcat codul. Dacă mesajul apare totuși: Runtime → Restart session, apoi Run all, și trimite-mi linia «cod încărcat din: ...» sau mesajul întreg.\n"
   "* **Cheia nu e acceptată / mesaje cu 401 sau 403 de la football-data.org** — verifică că ai copiat cheia întreagă, fără spații, și că ai pornit «Notebook access» la secret. "
   "Pagina se construiește oricum, doar fără programul din football-data.org.\n"
   "* **Pagina nu arată rândul «Piață» la meciuri** — football-data.co.uk nu a răspuns sau și-a schimbat formatul: în «Istoric → Față de piață → Surse de cote la ultima rulare» vezi pe fișier ce a mers și ce nu. Restul paginii nu depinde de cote.\n"
   "* **Mesaje cu 429** (prea multe cereri) — așteaptă 1–2 minute și rulează Pasul 4 din nou.\n"
   "* **Cupele europene n-au cote de la casă** — normal fără secretul `ODDS_API_KEY` (Pasul 3). Cu el: în log, liniile «The Odds API» spun dacă cheia a fost respinsă (401: cheie greșită sau credite epuizate) sau dacă nu e niciun meci în următoarele 3 zile.\n"
   "* **E-mailul nu pleacă** — rulează Pasul 4b cu `EMAIL_TEST = True`. «SMTPAuthenticationError» = parola nu e acceptată: la Gmail trebuie o «parolă pentru aplicații» (cu verificarea în doi pași pornită), nu parola contului. "
   "«fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD» = secretele lipsesc sau «Notebook access» nu e pornit (apoi rulează din nou Pasul 3). «non-ASCII» = parola are un caracter special copiat: copiaz-o din nou. "
   "A plecat, dar nu-l vezi: caută în Spam și marchează-l «Nu e spam». «deja trimis azi» = e normal, un fel de mesaj pleacă o dată pe zi.\n"
   "* **Nu apar loturile de start** — normal dimineața (lotul se anunță cu 20–40 de minute înainte de meci) și pentru competiții mici; fără secretul `API_FOOTBALL_KEY` nu apar deloc. În log, liniile «Loturi / accidentări (API-Football)» spun câte meciuri s-au legat, câte cereri s-au folosit și ce eroare a dat API-ul (de ex. dacă planul gratuit n-are acces la sezonul curent).\n"
   "* **Tabul «Simulări» arată «sărită» la o competiție** — simularea se face doar când calendarul sezonului e complet în date (toate meciurile fazei de ligă, sau tur-retur complet la campionate); motivul e scris în pagină și în log. "
   "De pildă, Champions League fără cheia football-data.org n-are program în date, deci nu se simulează.\n"
   "* **Pagina arată «Datele nu sunt la zi»** — nu e o eroare: înseamnă că sursa gratuită nu avea încă rezultatele recente pentru acea competiție. "
   "Predicțiile pentru meciurile viitoare se fac atunci cu ratinguri mai vechi (în teste, vechimea de o lună costă cel mult ~0.5 puncte de acuratețe).\n"
   "* **Lipsesc Champions League** — fără cheie football-data.org, Champions League 2026-27 nu are program. **Europa / Conference League** vin din `europa.csv` (Pasul 3b, ținut la zi de Pasul 4): "
   "dacă lipsesc meciurile unei etape, vezi în log liniile «ESPN ...» și «DE ADĂUGAT», apoi adaugă-le acolo (README 8.16 și 8.19). Un mesaj «NERECUNOSCUTE (sărite)» în log înseamnă că ai scris un club fără țară și nu e în date: pune-i codul țării.\n"
   "* **Istoricul real e gol la început** — e normal: predicțiile reale se adaugă pe măsură ce rulezi înainte de meciuri și apar în «Istoric» după ce meciurile se joacă. Până atunci vezi doar cifrele «reconstituite», marcate separat.\n"
   "* **«Învăț din istoric?» arată «inactivă»** — e normal și cinstit: corecția de calibrare se activează doar dacă, testată cronologic, îmbunătățește clar predicțiile, și are nevoie de cel puțin 300 de meciuri cu rezultat. Pe date mari, modelul era deja bine calibrat.\n"
   "* **Am rulat de pe alt cont sau am șters folderul `pl_predictor_data`** — istoricul real se pierde (e doar acolo). Fă din când în când o copie a folderului `history`.\n"
   "* **Colab s-a deconectat** — rulează din nou celulele de la Pasul 1: cu `USE_DRIVE = True` găsește singur proiectul și istoricul, nu mai încarci nimic.")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}, "colab": {"provenance": []}}
out = Path(__file__).resolve().parent / "site_colab.ipynb"
nbf.write(nb, out)
print("scris", out, len(cells), "celule")
