"""
config.py
=========
Configurație centrală pentru pipeline-ul de predicție Premier League.

Nimic din acest fișier nu conține chei API în clar. Toate cheile se citesc
din variabile de mediu. Motivul e simplu: notebook-ul tău anterior avea
cheia football-data.org scrisă direct în cod (`FOOTBALL_DATA_API_KEY = "3d69..."`),
ceea ce înseamnă că oricine primește fișierul .ipynb (git, email, Colab share)
primește și cheia ta. Recomand ferm să REVOCI acea cheie veche din contul
football-data.org, chiar dacă o mai folosești sau nu — o cheie care a fost
expusă vreodată într-un fișier trebuie tratată ca fiind compromisă.

Cum setezi cheile pe mașina ta, ÎNAINTE de a rula notebook-ul:

    # Linux / Mac (terminal, înainte de a lansa Jupyter):
    export API_FOOTBALL_KEY="cheia_ta_de_la_api-sports.io"

    # Windows (PowerShell):
    $env:API_FOOTBALL_KEY="cheia_ta_de_la_api-sports.io"

    # Sau, dacă preferi să rămâi în notebook, prima celulă poate fi:
    import getpass, os
    os.environ["API_FOOTBALL_KEY"] = getpass.getpass("API-Football key: ")
    # getpass NU afișează caracterele și NU salvează cheia în fișier.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# 1. Chei API — citite din mediu, niciodată hardcodate
# ---------------------------------------------------------------------------
API_FOOTBALL_KEY = os.environ.get("API_FOOTBALL_KEY", "").strip()
API_FOOTBALL_BASE_URL = "https://v3.football.api-sports.io"

# Dacă folosești API-Football prin RapidAPI în loc de abonamentul direct
# api-sports.io, pune True — headerele diferă între cele două căi de acces
# (x-apisports-key vs. x-rapidapi-key/x-rapidapi-host), și un răspuns
# "Missing application key" de la API înseamnă aproape mereu exact asta:
# cheie de RapidAPI trimisă pe calea directă, sau invers. Suprascriabil din
# mediu (util în Colab, fără să editezi fișierul): USE_RAPIDAPI=true
USE_RAPIDAPI = os.environ.get("USE_RAPIDAPI", "false").strip().lower() in ("1", "true", "yes")
RAPIDAPI_HOST = os.environ.get("RAPIDAPI_HOST", "api-football-v1.p.rapidapi.com")

# API-Football, mai sus, e sursa mai "bogată" pentru meciuri viitoare (mai
# multe ligi, mai multe detalii) — DAR planul ei gratuit acoperă doar un
# interval istoric fix (ex. "2022 până în 2024"), NU sezonul curent, deci e
# inutilizabilă pe gratis pentru "ce se joacă săptămâna asta". football-
# data.org e mai limitată ca profunzime (12 ligi, fără statistici de
# jucători), dar planul ei gratuit include EXPLICIT sezonul curent pentru
# Premier League — exact ce trebuie pentru fixture-uri viitoare. De-aia e
# sursa IMPLICITĂ pentru data_ingestion.fetch_upcoming_fixtures() de mai
# jos. Cont gratuit + cheie: https://www.football-data.org/client/register
FOOTBALL_DATA_ORG_KEY = os.environ.get("FOOTBALL_DATA_ORG_KEY", "").strip()
FOOTBALL_DATA_ORG_BASE_URL = "https://api.football-data.org/v4"
FOOTBALL_DATA_ORG_COMPETITION_CODE = "PL"  # PĂSTRAT pentru compatibilitate — vezi LEAGUES mai jos, care e sursa reală de adevăr acum

# "football_data_org" (implicit — gratuit, acoperă sezonul curent) sau
# "api_football" (dacă ai un plan API-Football care acoperă sezonul curent).
# Suprascriabil din mediu, fără să editezi fișierul: FIXTURES_SOURCE=api_football
FIXTURES_SOURCE = os.environ.get("FIXTURES_SOURCE", "football_data_org").strip().lower()

# ---------------------------------------------------------------------------
# 2. Liga și sezoanele de antrenare
# ---------------------------------------------------------------------------
# Coduri football-data.co.uk: E0 = Premier League, E1 = Championship.
FD_COUK_DIVISION = "E0"
FD_COUK_DIVISION_CHAMPIONSHIP = "E1"  # folosit doar dacă extinzi formă/H2H și la Championship

# Format football-data.co.uk pentru sezoane: "2324" = sezonul 2023-24 etc.
# Comun tuturor celor 5 ligi (același format de sezon la football-data.co.uk
# indiferent de divizie).
TRAIN_SEASONS = ["2021", "2122", "2223", "2324", "2425", "2526", "2627"]

# Numele ligii așa cum le recunoaște soccerdata (FBref/Understat).
SOCCERDATA_LEAGUE = "ENG-Premier League"
# soccerdata vrea sezoanele ca ani de start, ex. 2023 pentru sezonul 2023-24.
# Comun tuturor celor 5 ligi.
SOCCERDATA_SEASONS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

# ID-ul ligii Premier League în API-Football (verifică pe dashboard-ul tău
# din /leagues?name=Premier League&country=England — 39 e stabil de ani buni,
# dar API-ul e sursa de adevăr, nu acest fișier).
API_FOOTBALL_LEAGUE_ID = 39
API_FOOTBALL_SEASON = 2026  # sezonul curent, format an-unic (2026 = 2026-27) — comun tuturor ligilor europene

# ---------------------------------------------------------------------------
# 2b. "Top 5 ligi" — registru central per-ligă
# ---------------------------------------------------------------------------
# Tot ce diferă între ligi (cod de divizie football-data.co.uk, nume
# soccerdata, cod de competiție football-data.org, ID API-Football) e
# centralizat AICI. Restul codului (data_ingestion.py, inference.py,
# modeling.py) primește un parametru `league` (cod scurt, ex. "PD" pentru
# La Liga) și cheamă get_league(league) ca să afle restul — nu mai
# hardcodează nimic specific unei singure ligi.
#
# Codurile de mai jos ("PL", "PD", "SA", "BL1", "FL1") sunt EXACT codurile de
# competiție folosite de football-data.org — le refolosim ca "cheie
# canonică" a ligii în tot proiectul, ca să nu inventăm încă un sistem de
# coduri paralel.
LEAGUES: dict[str, dict] = {
    "PL":  {
        "display": "Premier League (Anglia)",
        "fd_couk_division": "E0",
        "soccerdata_league": "ENG-Premier League",
        "fdorg_code": "PL",
        "api_football_id": 39,
    },
    "PD":  {
        "display": "La Liga (Spania)",
        "fd_couk_division": "SP1",
        "soccerdata_league": "ESP-La Liga",
        "fdorg_code": "PD",
        "api_football_id": 140,
    },
    "SA":  {
        "display": "Serie A (Italia)",
        "fd_couk_division": "I1",
        "soccerdata_league": "ITA-Serie A",
        "fdorg_code": "SA",
        "api_football_id": 135,
    },
    "BL1": {
        "display": "Bundesliga (Germania)",
        "fd_couk_division": "D1",
        "soccerdata_league": "GER-Bundesliga",
        "fdorg_code": "BL1",
        "api_football_id": 78,
    },
    "FL1": {
        "display": "Ligue 1 (Franța)",
        "fd_couk_division": "F1",
        "soccerdata_league": "FRA-Ligue 1",
        "fdorg_code": "FL1",
        "api_football_id": 61,
    },
}

# Ligă implicită — PĂSTRATĂ ca înainte, ca orice cod vechi (care nu dă deloc
# `league=`) să se comporte identic cu ce rula deja: predicții pentru
# Premier League.
DEFAULT_LEAGUE = "PL"


def get_league(league: str | None = None) -> dict:
    """
    Rezolvă un cod de ligă (ex. "PD") la setările lui complete. Acceptă și
    None (-> DEFAULT_LEAGUE) și e case-insensitive ("pd" == "PD"), ca să nu
    fie nevoie de disciplină perfectă de scriere în notebook.
    """
    code = (league or DEFAULT_LEAGUE).strip().upper()
    if code not in LEAGUES:
        raise ValueError(
            f"Ligă necunoscută: {league!r}. Codurile acceptate sunt "
            f"{list(LEAGUES.keys())} (Premier League, La Liga, Serie A, "
            "Bundesliga, Ligue 1 — 'top 5 ligi')."
        )
    return {"code": code, **LEAGUES[code]}

# ---------------------------------------------------------------------------
# 3. Ferestre pentru feature engineering
# ---------------------------------------------------------------------------
ROLLING_FORM_WINDOW = 5          # ultimele N meciuri pentru formă
H2H_LOOKBACK_MATCHES = 5         # ultimele N confruntări directe
ELO_LOOKUP_LAG_DAYS = 1          # citim Elo-ul de ACUM O ZI înainte de meci (evită scurgeri de informație)

# ---------------------------------------------------------------------------
# 4. Coloane de cote candidate din football-data.co.uk
# ---------------------------------------------------------------------------
# "Avg*" = media pieței (cel mai reprezentativ semnal, mai puțin zgomot decât
# o singură casă). "B365*" = Bet365, fallback dacă Avg lipsește (sezoane vechi).
# "Max*" = cel mai bun preț din piață — util doar ca scenariu optimist în
# backtesting, NU ca preț implicit de execuție (nu poți garanta mereu Max).
ODDS_COLS_PRIMARY = {"H": "AvgH", "D": "AvgD", "A": "AvgA"}
ODDS_COLS_FALLBACK = {"H": "B365H", "D": "B365D", "A": "B365A"}
ODDS_COLS_OPTIMISTIC = {"H": "MaxH", "D": "MaxD", "A": "MaxA"}
ODDS_COLS_ALL_CANDIDATES = [
    "B365H", "B365D", "B365A",
    "AvgH", "AvgD", "AvgA",
    "MaxH", "MaxD", "MaxA",
]

# ---------------------------------------------------------------------------
# 4b. Robustețe surse externe (ClubElo / Understat / FBref)
# ---------------------------------------------------------------------------
# Sub acest prag de acoperire (fracție de rânduri ne-nule), o coloană de
# feature e tratată ca "sursă indisponibilă" și exclusă din model — nu
# "cold start normal". Vezi feature_engineering._select_available_feature_cols.
FEATURE_MIN_COVERAGE = 0.05

# Cât aștepți după un singur apel către clubelo.com / understat.com / fbref.com
# înainte să-l consideri agățat (nu doar lent) și să treci mai departe.
# Mediile de cloud cu IP partajat (Colab, Kaggle, GitHub Actions etc.) sunt
# cele mai expuse la rate-limit/blocare — un timeout dur previne un hang
# nedefinit al notebook-ului.
SCRAPER_TIMEOUT_SECONDS = 25

# Dacă atâtea apeluri LA RÂND eșuează/expiră, presupunem că sursa e blocată
# pentru acest IP/sesiune și ne oprim din a mai încerca restul datelor —
# altfel, cu sute de date de interogat, fiecare cu propriul timeout, o
# blocare totală ar însemna sute * SCRAPER_TIMEOUT_SECONDS de așteptare.
SCRAPER_MAX_CONSECUTIVE_FAILURES = 5

# ---------------------------------------------------------------------------
# 5. Modelare
# ---------------------------------------------------------------------------
MODEL_BACKEND = "lightgbm"       # "lightgbm" | "xgboost" — vezi modeling.py
RANDOM_SEED = 42
N_CV_SPLITS = 5                  # TimeSeriesSplit
OPTUNA_N_TRIALS = 40
TARGET_CLASSES = ["A", "D", "H"]  # ordine alfabetică = ordinea impusă de sklearn/LightGBM

# ---------------------------------------------------------------------------
# 6. Backtesting / simulare ROI
# ---------------------------------------------------------------------------
VALUE_BET_MIN_EDGE = 0.05        # prob. model - prob. implicită piață >= 5 puncte procentuale
FLAT_STAKE = 10.0                # miză fixă per pariu (unități arbitrare, ex. RON/unitate)
BACKTEST_ODDS_SOURCE = "primary"  # "primary" (Avg) | "fallback" (B365) | "optimistic" (Max)

# ---------------------------------------------------------------------------
# 7. Căi pe disc
# ---------------------------------------------------------------------------
BASE_DIR = Path(os.environ.get("PL_PREDICTOR_DIR", Path.home() / "pl_predictor_data"))
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"
for _d in (DATA_DIR, MODEL_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

def model_path_for(league: str | None = None):
    """Un model SEPARAT per ligă — echipele/dinamica de scor diferă destul
    de mult între Premier League și, ex., Ligue 1, încât un singur model
    comun ar dilua semnalul specific fiecărei ligi. Fișierul e numit după
    codul ligii, ca modelele să nu se suprascrie unul pe altul pe disc."""
    code = get_league(league)["code"]
    return MODEL_DIR / f"match_outcome_model_{code}.joblib"


def feature_cols_path_for(league: str | None = None):
    code = get_league(league)["code"]
    return MODEL_DIR / f"feature_columns_{code}.json"


def prediction_log_path_for(league: str | None = None):
    code = get_league(league)["code"]
    return LOG_DIR / f"predictii_log_{code}.csv"


# Alias-uri PĂSTRATE pentru compatibilitate cu cod vechi care le folosea
# direct (ex. modeling.py, _test_pipeline_e2e.py) — echivalente cu
# *_path_for("PL"), ligă implicită.
MODEL_PATH = model_path_for(DEFAULT_LEAGUE)
FEATURE_COLS_PATH = feature_cols_path_for(DEFAULT_LEAGUE)
PREDICTION_LOG_PATH = prediction_log_path_for(DEFAULT_LEAGUE)


def require_api_football_key() -> str:
    """Oprește execuția cu un mesaj clar dacă lipsește cheia, în loc de un 401 criptic."""
    if not API_FOOTBALL_KEY:
        raise RuntimeError(
            "Lipsește API_FOOTBALL_KEY din mediu. Setează-l înainte de a rula "
            "celulele de inferență — vezi docstring-ul din config.py."
        )
    return API_FOOTBALL_KEY


def require_football_data_org_key() -> str:
    """La fel ca require_api_football_key(), pentru sursa implicită de fixture-uri."""
    if not FOOTBALL_DATA_ORG_KEY:
        raise RuntimeError(
            "Lipsește FOOTBALL_DATA_ORG_KEY din mediu. Cont gratuit + cheie: "
            "https://www.football-data.org/client/register — apoi setează-l "
            "înainte de a rula celulele de inferență."
        )
    return FOOTBALL_DATA_ORG_KEY
