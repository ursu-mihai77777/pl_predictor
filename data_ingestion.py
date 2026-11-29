"""
data_ingestion.py
==================
Sursele de date pentru ANTRENARE (istorice, nu live):

  1. football-data.co.uk — rezultate, statistici de meci, cote istorice.
     Descărcare directă de CSV, exact ca în notebook-ul tău vechi, dar
     generalizată pe orice divizie/sezon.
  2. soccerdata.ClubElo   — rating Elo, ca alternativă profesională la
     Elo-ul calculat manual. IMPORTANT: ClubElo urmărește echipele peste
     TOATE ligile pe care le acoperă (nu filtrează pe ligă), deci o echipă
     promovată "vine" cu un rating real din Championship — exact problema pe
     care o rezolvai manual combinând PL+Championship în v4. Cu ClubElo,
     acest lucru se întâmplă automat, fără să mai descarci separat E1.csv
     doar pentru Elo.
  3. soccerdata.Understat / soccerdata.FBref — xG istoric per meci.
     Understat e sursa principală (JSON curat, mai stabil); FBref e
     secundară/opțională — de la începutul lui 2026, FBref stă în spatele
     Cloudflare și scraper-ele bazate pe cereri HTTP simple pot fi blocate
     intermitent. De aceea FBref e învelit în try/except cu fallback grațios
     pe Understat, nu o dependență obligatorie.

Notă onestă: FBref/Understat/ClubElo sunt scraper-e neoficiale (soccerdata
downloadează și parsează paginile web ale acestor site-uri). Dacă structura
paginii se schimbă, scraper-ul se poate rupe — nu e o problemă din codul
tău, e natura oricărui scraping. De-aia fiecare funcție de mai jos e
defensivă (detectează coloanele disponibile în loc să presupună un nume fix)
și afișează ce a găsit, ca să vezi imediat dacă ceva nu s-a potrivit.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from datetime import datetime, timedelta
from io import StringIO
from typing import Callable, Iterable, Optional, TypeVar

import numpy as np
import pandas as pd
import requests

import config
import team_mapping as tm

logger = logging.getLogger("pl_predictor.data_ingestion")
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

FD_COUK_URL_TEMPLATE = "https://www.football-data.co.uk/mmz4281/{season}/{division}.csv"

_T = TypeVar("_T")
# Un singur executor reutilizat pentru toate apelurile cu timeout din acest
# modul — un thread "muncitor" e suficient (chemăm scraper-ele secvențial,
# ca să nu bombardăm clubelo.com/understat.com cu cereri paralele).
_TIMEOUT_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="pl_predictor_scraper")


def _call_with_timeout(fn: Callable[..., _T], *args, timeout: float = config.SCRAPER_TIMEOUT_SECONDS, **kwargs) -> _T:
    """
    Rulează fn(*args, **kwargs) cu un timeout DUR.

    De ce: soccerdata (ClubElo/Understat/FBref) face cereri HTTP simple, care
    nu au întotdeauna propriul timeout intern configurabil de la noi. Pe un
    IP partajat/de cloud (Colab, Kaggle, CI) care a fost rate-limitat sau
    blocat de site-ul sursă, o cerere poate rămâne agățată mult mai mult
    decât ai aștepta — uneori nedefinit. `ThreadPoolExecutor.result(timeout=)`
    e modul portabil (funcționează și pe Windows, spre deosebire de
    `signal.alarm`) de a impune o limită dură: dacă apelul nu s-a întors în
    `timeout` secunde, ridicăm noi `concurrent.futures.TimeoutError` și
    mergem mai departe — thread-ul agățat rămâne în fundal, dar nu ne mai
    blochează pipeline-ul.
    """
    future = _TIMEOUT_EXECUTOR.submit(fn, *args, **kwargs)
    return future.result(timeout=timeout)

CORE_MATCH_COLS = [
    "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
    "HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR",
]


# ---------------------------------------------------------------------------
# 1. football-data.co.uk
# ---------------------------------------------------------------------------
def download_fd_couk_season(
    season: str,
    league: str = config.DEFAULT_LEAGUE,
    division: str | None = None,
    max_attempts: int = 3,
    backoff_seconds: float = 2.0,
) -> pd.DataFrame:
    """
    Descarcă un singur sezon (ex. '2425') pentru o divizie (ex. 'E0').
    `division` implicit se ia din `league` (config.get_league) — dă-l
    explicit doar dacă vrei să suprascrii divizia ligii (ex. Championship).

    Reîncearcă de câteva ori la erori temporare de server (5xx, timeout,
    conexiune) — football-data.co.uk e sursa OBLIGATORIE (nu opțională ca
    ClubElo/Understat, care oricum înghit excepția și continuă fără acea
    sursă) — un 503 temporar (server suprasolicitat) se rezolvă adesea în
    câteva secunde, fără să fie nevoie să oprești tot pipeline-ul. NU
    reîncearcă la erori 4xx (ex. sezon inexistent) — alea nu se rezolvă
    repetând cererea, sunt greșeli de configurare, nu de rețea.
    """
    division = division or config.get_league(league)["fd_couk_division"]
    url = FD_COUK_URL_TEMPLATE.format(season=season, division=division)
    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            df = pd.read_csv(StringIO(resp.text))
            df["Season"] = season
            return df
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is not None and 400 <= status < 500:
                raise  # eroare de client (ex. sezon inexistent) -- reîncercarea nu ajută
            if attempt == max_attempts:
                raise
            logger.warning(
                "football-data.co.uk: %s (sezon %s, încercarea %d/%d) — reîncerc în %.0fs...",
                exc, season, attempt, max_attempts, backoff_seconds,
            )
            time.sleep(backoff_seconds)
        except (requests.ConnectionError, requests.Timeout) as exc:
            if attempt == max_attempts:
                raise
            logger.warning(
                "football-data.co.uk: %s (sezon %s, încercarea %d/%d) — reîncerc în %.0fs...",
                exc, season, attempt, max_attempts, backoff_seconds,
            )
            time.sleep(backoff_seconds)


def load_fd_couk_history(
    seasons: Iterable[str] = config.TRAIN_SEASONS,
    league: str = config.DEFAULT_LEAGUE,
    division: str | None = None,
) -> pd.DataFrame:
    """
    Descarcă și concatenează mai multe sezoane, păstrează statisticile de
    bază + orice coloană de cote disponibilă, aplică nume canonice de echipă.
    """
    division = division or config.get_league(league)["fd_couk_division"]
    frames = []
    for season in seasons:
        try:
            df = download_fd_couk_season(season, league=league, division=division)
            frames.append(df)
            logger.info("OK sezon %s (%s): %d meciuri", season, division, len(df))
        except Exception as exc:  # site-ul poate fi jos, sezonul poate lipsi
            logger.warning("Eroare la sezonul %s (%s): %s", season, division, exc)

    if not frames:
        raise RuntimeError(
            f"Nu am putut descărca niciun sezon pentru divizia {division}. "
            "Verifică accesul la football-data.co.uk sau codurile de sezon."
        )

    raw = pd.concat(frames, ignore_index=True)
    odds_cols_present = [c for c in config.ODDS_COLS_ALL_CANDIDATES if c in raw.columns]
    keep_cols = [c for c in CORE_MATCH_COLS if c in raw.columns] + odds_cols_present + ["Season"]
    out = raw[keep_cols].dropna(subset=["FTHG", "FTAG"]).copy()

    out["Date"] = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
    out = out.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)

    out["HomeTeamCanon"] = out["HomeTeam"].apply(lambda n: tm.to_canonical(n, "fd_couk", league=league))
    out["AwayTeamCanon"] = out["AwayTeam"].apply(lambda n: tm.to_canonical(n, "fd_couk", league=league))

    logger.info(
        "Total %s: %d meciuri, %d cu cel puțin o coloană de cote (%s)",
        division, len(out), out[odds_cols_present].notna().any(axis=1).sum() if odds_cols_present else 0,
        odds_cols_present,
    )
    return out


def _fetch_football_data_org_season_matches(
    season_start_year: int,
    league: str = config.DEFAULT_LEAGUE,
    competition_code: str | None = None,
) -> pd.DataFrame:
    """
    Meciuri TERMINATE pentru UN sezon, de la football-data.org — folosit ca
    sursă de REZERVĂ pentru istoric (vezi load_match_history), când
    football-data.co.uk e indisponibil. Returnează Date/HomeTeam/AwayTeam/
    HomeTeamCanon/AwayTeamCanon/FTHG/FTAG/FTR/Season — FĂRĂ șuturi/cornere/
    cote reale (football-data.org nu le oferă pe planul gratuit).
    feature_engineering.py exclude automat coloanele cu acoperire
    insuficientă, deci antrenarea tot funcționează, doar cu mai puține
    feature-uri disponibile pentru sezoanele acoperite din rezervă.
    """
    competition_code = competition_code or config.get_league(league)["fdorg_code"]
    key = config.require_football_data_org_key()
    headers = {"X-Auth-Token": key}
    url = f"{config.FOOTBALL_DATA_ORG_BASE_URL}/competitions/{competition_code}/matches"
    resp = requests.get(url, headers=headers, params={"season": season_start_year}, timeout=config.SCRAPER_TIMEOUT_SECONDS)
    resp.raise_for_status()
    payload = resp.json()
    finished = [m for m in payload.get("matches", []) if m.get("status") == "FINISHED"]

    rows = []
    for m in finished:
        try:
            home_name = m["homeTeam"]["name"]
            away_name = m["awayTeam"]["name"]
            score = m.get("score", {}).get("fullTime", {}) or {}
            fthg, ftag = score.get("home"), score.get("away")
            if fthg is None or ftag is None:
                continue
            rows.append({
                "Date": pd.to_datetime(m["utcDate"], utc=True).tz_localize(None).normalize(),
                "HomeTeam": home_name, "AwayTeam": away_name,
                "HomeTeamCanon": tm.to_canonical(home_name, "football_data_org", league=league),
                "AwayTeamCanon": tm.to_canonical(away_name, "football_data_org", league=league),
                "FTHG": int(fthg), "FTAG": int(ftag),
                "FTR": "H" if fthg > ftag else ("A" if fthg < ftag else "D"),
            })
        except (KeyError, TypeError) as exc:
            logger.warning("Meci football-data.org (istoric) cu structură neașteptată, îl ignor: %s (%s)", m, exc)

    df = pd.DataFrame(rows)
    df["Season"] = f"{str(season_start_year)[-2:]}{str(season_start_year + 1)[-2:]}"
    logger.info(
        "football-data.org (istoric): %d meciuri terminate găsite pentru sezonul %d.",
        len(df), season_start_year,
    )
    return df


def load_match_history(
    seasons: Iterable[str] = config.TRAIN_SEASONS,
    league: str = config.DEFAULT_LEAGUE,
    division: str | None = None,
    source: str = "auto",
) -> pd.DataFrame:
    """
    Punct de intrare pentru istoricul de meciuri — folosit de
    build_raw_dataset() în loc să apeleze load_fd_couk_history() direct.

    `league` (cod din config.LEAGUES, ex. "PD" pentru La Liga) alege divizia
    fd_couk și competiția football-data.org — vezi config.get_league().
    `division` rămâne suprascriabil direct, dacă vrei.

    `source`:
      - "fd_couk" — doar football-data.co.uk (mai bogat: șuturi, cornere,
        cote reale) — ridică eroare dacă eșuează.
      - "football_data_org" — doar football-data.org (mai sărac — doar
        scoruri, fără șuturi/cornere/cote — dar funcționează chiar și când
        fd_couk e picat).
      - "auto" (implicit) — încearcă fd_couk întâi; DOAR dacă eșuează
        COMPLET (niciun sezon descărcat — vezi load_fd_couk_history),
        completează din football-data.org, cu warning clar. Dacă AMBELE
        eșuează, eroarea finală conține mesajele de la ambele surse.
    """
    division = division or config.get_league(league)["fd_couk_division"]
    source = source.strip().lower()
    if source == "fd_couk":
        return load_fd_couk_history(seasons, league=league, division=division)

    if source == "football_data_org":
        frames = []
        errors = []
        for season in seasons:
            start_year = 2000 + int(str(season)[:2])  # "2526" -> 2025
            try:
                frames.append(_fetch_football_data_org_season_matches(start_year, league=league))
            except Exception as exc:
                logger.warning("football-data.org (istoric): eroare la sezonul %s: %s", season, exc)
                errors.append(f"{season}: {exc}")
        if not frames:
            raise RuntimeError(
                f"Nu am putut descărca niciun sezon din football-data.org pentru {division}. "
                f"Erori: {'; '.join(errors)}"
            )
        return pd.concat(frames, ignore_index=True)

    if source == "auto":
        try:
            return load_fd_couk_history(seasons, league=league, division=division)
        except RuntimeError as exc_primary:
            logger.warning(
                "football-data.co.uk a eșuat complet (%s) — încerc football-data.org ca rezervă "
                "pentru istoric (mai sărac: fără șuturi/cornere/cote reale, doar scoruri)...",
                exc_primary,
            )
            try:
                return load_match_history(seasons, league=league, division=division, source="football_data_org")
            except Exception as exc_fallback:
                raise RuntimeError(
                    f"Ambele surse de istoric au eșuat. football-data.co.uk: {exc_primary}. "
                    f"football-data.org: {exc_fallback}."
                ) from exc_fallback

    raise ValueError(f"Sursă necunoscută pentru istoric: {source!r}. Folosește 'fd_couk', 'football_data_org' sau 'auto'.")


# ---------------------------------------------------------------------------
# 2. ClubElo (soccerdata)
# ---------------------------------------------------------------------------
def fetch_elo_for_dates(dates: Iterable[pd.Timestamp], lag_days: int = config.ELO_LOOKUP_LAG_DAYS) -> pd.DataFrame:
    """
    Pentru fiecare dată unică de meci, ia ratingul Elo AL ZILEI ANTERIOARE
    (lag_days) pentru toate echipele. Folosim ziua anterioară, nu ziua
    meciului, ca să nu existe nicio ambiguitate legată de scurgere de
    informație (dacă clubelo.com actualizează ratingul chiar în ziua
    meciului, ratingul "de azi" ar putea deja include rezultatul).

    Rezultat: DataFrame lung (lookup_date, team_canon, elo), gata de merge
    pe (Date - lag_days, Team).
    """
    from soccerdata import ClubElo

    elo_reader = ClubElo()
    unique_lookup_dates = sorted({(pd.Timestamp(d) - timedelta(days=lag_days)).normalize() for d in dates})

    rows: list[pd.DataFrame] = []
    consecutive_failures = 0
    for i, d in enumerate(unique_lookup_dates):
        try:
            day_df = _call_with_timeout(elo_reader.read_by_date, d.strftime("%Y-%m-%d")).reset_index()
            day_df["lookup_date"] = d
            rows.append(day_df[["lookup_date", "team", "elo"]])
            consecutive_failures = 0
        except concurrent.futures.TimeoutError:
            logger.warning(
                "ClubElo: timeout (%ds) pentru %s — sar peste această dată.",
                config.SCRAPER_TIMEOUT_SECONDS, d.date(),
            )
            consecutive_failures += 1
        except Exception as exc:
            logger.warning("ClubElo a eșuat pentru %s: %s", d.date(), exc)
            consecutive_failures += 1

        if (i + 1) % 50 == 0:
            logger.info("ClubElo: %d/%d date procesate (%d reușite)", i + 1, len(unique_lookup_dates), len(rows))

        if consecutive_failures >= config.SCRAPER_MAX_CONSECUTIVE_FAILURES:
            logger.error(
                "ClubElo a eșuat de %d ori la rând (timeout sau eroare) — cel mai "
                "probabil IP-ul acestui mediu e rate-limitat/blocat de clubelo.com "
                "(frecvent pe Colab/Kaggle/CI, mai rar pe o mașină personală). "
                "Opresc încercările Elo aici (am %d/%d date deja obținute) în loc "
                "să aștept ore întregi degeaba. Antrenarea va continua fără Elo, "
                "sau cu Elo parțial — feature_engineering.py exclude automat "
                "coloanele fără date suficiente.",
                consecutive_failures, len(rows), len(unique_lookup_dates),
            )
            break

    if not rows:
        logger.warning(
            "Nu am obținut niciun rating Elo (0/%d date) — întorc un tabel gol în "
            "loc să opresc tot pipeline-ul. Antrenarea va continua fără feature-urile "
            "de Elo.", len(unique_lookup_dates),
        )
        return pd.DataFrame(columns=["lookup_date", "team_canon", "elo"])

    elo_long = pd.concat(rows, ignore_index=True)
    elo_long["team_canon"] = elo_long["team"].apply(lambda n: tm.to_canonical(n, "soccerdata"))
    return elo_long[["lookup_date", "team_canon", "elo"]]


# ---------------------------------------------------------------------------
# 3. xG istoric (Understat principal, FBref opțional)
# ---------------------------------------------------------------------------
def _find_col(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    """Găsește prima coloană existentă dintr-o listă de nume candidate (case-insensitive)."""
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _resolve_soccerdata_league(league: str) -> tuple[str, Optional[str]]:
    """
    `league` poate fi fie un cod scurt din config.LEAGUES (ex. "PD"), fie —
    pentru compatibilitate cu cod vechi — direct un string soccerdata (ex.
    "ENG-Premier League"). Întoarce (string_soccerdata, cod_scurt_sau_None) —
    codul scurt e folosit mai jos pentru a SCOPA team_mapping.to_canonical la
    liga corectă; e None dacă nu-l putem determina (string soccerdata brut,
    dat direct), caz în care to_canonical face căutare globală, ca înainte.
    """
    if league in config.LEAGUES:
        return config.get_league(league)["soccerdata_league"], league
    return league, None


def fetch_understat_xg(
    league: str = config.DEFAULT_LEAGUE,
    seasons: Iterable[int] = config.SOCCERDATA_SEASONS,
) -> pd.DataFrame:
    """
    xG per meci per echipă din Understat. Returnează un tabel 'lung'
    (o linie per echipă per meci) cu coloane standard: date, team_canon,
    opponent_canon, xg, xg_against — indiferent cum se numesc exact
    coloanele brute (Understat/soccerdata pot varia de la o versiune la
    alta — versiunile recente ale soccerdata.Understat.read_team_match_stats()
    întorc un tabel WIDE, la nivel de meci, cu home_team/away_team/home_xg/
    away_xg separate, nu unul lung cu o coloană "team" unificată; funcția de
    mai jos detectează care din cele două formate a primit și transformă
    formatul wide în lung ea însăși, prin aceeași logică de bază folosită de
    feature_engineering.to_team_long() pentru meciurile din
    football-data.co.uk — fiecare rând de meci devine DOUĂ rânduri, câte
    unul per perspectivă de echipă).

    `league` e acum un cod scurt (ex. "PD" pentru La Liga, vezi
    config.LEAGUES) — rezolvat mai jos la numele soccerdata real (ex.
    "ESP-La Liga") prin config.get_league(). Dacă ai cod vechi care dădea
    direct string-ul soccerdata (ex. "ENG-Premier League"), tot funcționează:
    dacă `league` nu se regăsește în config.LEAGUES, îl trecem mai departe
    neschimbat (soccerdata oricum validează/aruncă eroare clară el însuși).
    """
    from soccerdata import Understat

    soccerdata_league, league_code = _resolve_soccerdata_league(league)
    try:
        reader = Understat(leagues=soccerdata_league, seasons=list(seasons))
        raw = _call_with_timeout(
            reader.read_team_match_stats, timeout=config.SCRAPER_TIMEOUT_SECONDS * 4,
        )  # un singur apel, dar aduce toate echipele/sezoanele -> îi dăm mai mult timp decât unui apel per-dată
    except concurrent.futures.TimeoutError:
        logger.warning(
            "Understat: timeout (%ds) — probabil IP blocat/rate-limitat pentru "
            "acest mediu. Continui fără xG din Understat.",
            config.SCRAPER_TIMEOUT_SECONDS * 4,
        )
        return pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])
    except Exception as exc:
        logger.warning("Understat indisponibil (%s) — continui fără xG din Understat.", exc)
        return pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = ["_".join(str(x) for x in tup if x) for tup in raw.columns]
    raw = raw.reset_index()

    col_date = _find_col(raw, ["date"])

    # Format WIDE (o linie per MECI, home_team/away_team/home_xg/away_xg
    # separate) -- cel întors de versiunile recente ale soccerdata.
    col_home_team = _find_col(raw, ["home_team"])
    col_away_team = _find_col(raw, ["away_team"])
    col_home_xg = _find_col(raw, ["home_xg"])
    col_away_xg = _find_col(raw, ["away_xg"])

    if col_date and col_home_team and col_away_team and col_home_xg and col_away_xg:
        home_persp = pd.DataFrame({
            "date": pd.to_datetime(raw[col_date]),
            "team_canon": raw[col_home_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
            "opponent_canon": raw[col_away_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
            "xg": pd.to_numeric(raw[col_home_xg], errors="coerce"),
            "xg_against": pd.to_numeric(raw[col_away_xg], errors="coerce"),
        })
        away_persp = pd.DataFrame({
            "date": pd.to_datetime(raw[col_date]),
            "team_canon": raw[col_away_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
            "opponent_canon": raw[col_home_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
            "xg": pd.to_numeric(raw[col_away_xg], errors="coerce"),
            "xg_against": pd.to_numeric(raw[col_home_xg], errors="coerce"),
        })
        out = pd.concat([home_persp, away_persp], ignore_index=True).dropna(subset=["date", "team_canon"])
        logger.info("Understat (format wide, per meci): %d rânduri echipă-meci cu xG", out["xg"].notna().sum())
        return out

    # Fallback: format LUNG (o linie per echipă per meci, coloană "team"
    # unificată) -- versiuni mai vechi ale soccerdata, sau alte ligi/surse
    # care ar putea intra pe același drum.
    col_team = _find_col(raw, ["team"])
    col_opp = _find_col(raw, ["opponent", "away_team", "home_team"])
    col_xg = _find_col(raw, ["xg", "xg_for", "team_xg"])
    col_xga = _find_col(raw, ["xga", "xg_against", "opponent_xg", "xg_a"])

    missing = [n for n, c in [("date", col_date), ("team", col_team), ("xg", col_xg)] if c is None]
    if missing:
        logger.warning(
            "Understat: nu am găsit coloanele %s (nici format wide, nici lung) printre %s. "
            "Verifică manual raw.columns și ajustează fetch_understat_xg().",
            missing, list(raw.columns),
        )
        return pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])

    out = pd.DataFrame({
        "date": pd.to_datetime(raw[col_date]),
        "team_canon": raw[col_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
        "opponent_canon": raw[col_opp].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)) if col_opp else np.nan,
        "xg": pd.to_numeric(raw[col_xg], errors="coerce"),
        "xg_against": pd.to_numeric(raw[col_xga], errors="coerce") if col_xga else np.nan,
    })
    logger.info("Understat (format lung): %d rânduri echipă-meci cu xG", out["xg"].notna().sum())
    return out.dropna(subset=["date", "team_canon"])


# ---------------------------------------------------------------------------
# Goluri/assist-uri/minute per JUCĂTOR per meci (Understat) — pentru
# scorer_model.py (Marcator Oricând / Pasă de gol oricând). Folosit doar de
# inference.py, la cerere explicită (nu face parte din build_raw_dataset(),
# care rămâne strict pentru feature-urile de antrenare la nivel de echipă).
#
# NOTĂ ONESTĂ: soccerdata.Understat.read_player_match_stats() există (verificat
# în documentația oficială), dar numele EXACTE ale coloanelor din tabelul
# întors nu sunt documentate acolo — la fel ca la read_team_match_stats() mai
# sus, unde formatul real (wide, nu lung) a ieșit diferit de presupunerea
# inițială. Funcția de mai jos folosește aceeași detectare flexibilă de
# coloane (_find_col) ca restul fișierului: dacă vreun nume candidat nu se
# potrivește cu realitatea, primești un warning clar cu lista REALĂ de
# coloane găsite, nu o eroare criptică sau date greșite în tăcere.
def fetch_understat_player_match_stats(
    league: str = config.DEFAULT_LEAGUE,
    seasons: Iterable[int] = config.SOCCERDATA_SEASONS,
) -> pd.DataFrame:
    """
    Returnează un tabel cu Player, Team (canonic), Goals, Assists, Minutes —
    un rând per jucător per meci. Format așteptat de
    scorer_model.player_goals_per_90() / player_assists_per_90().

    `league` — cod scurt din config.LEAGUES (ex. "PD"), la fel ca la
    fetch_understat_xg() (vezi _resolve_soccerdata_league pentru
    compatibilitate cu cod vechi care dădea direct string-ul soccerdata).

    Mult mai "greu" decât fetch_understat_xg() (probabil o cerere per
    echipă per sezon în loc de una per sezon, plus volum de date net mai
    mare — un rând per JUCĂTOR per meci, nu per echipă) — de-aia timeout-ul
    e mult mai generos (SCRAPER_TIMEOUT_SECONDS * 20, nu * 4).
    """
    from soccerdata import Understat

    soccerdata_league, league_code = _resolve_soccerdata_league(league)
    try:
        reader = Understat(leagues=soccerdata_league, seasons=list(seasons))
        raw = _call_with_timeout(
            reader.read_player_match_stats, timeout=config.SCRAPER_TIMEOUT_SECONDS * 20,
        )
    except concurrent.futures.TimeoutError:
        logger.warning(
            "Understat (jucători): timeout (%ds) — probabil IP blocat/rate-limitat. "
            "Continui fără date de jucători.", config.SCRAPER_TIMEOUT_SECONDS * 20,
        )
        return pd.DataFrame(columns=["Player", "Team", "Goals", "Assists", "Minutes"])
    except Exception as exc:
        logger.warning("Understat (jucători) indisponibil (%s) — continui fără date de jucători.", exc)
        return pd.DataFrame(columns=["Player", "Team", "Goals", "Assists", "Minutes"])

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = ["_".join(str(x) for x in tup if x) for tup in raw.columns]
    raw = raw.reset_index()

    col_player = _find_col(raw, ["player", "player_name"])
    col_team = _find_col(raw, ["team"])
    col_goals = _find_col(raw, ["goals"])
    col_assists = _find_col(raw, ["assists"])
    col_minutes = _find_col(raw, ["minutes", "time", "min"])

    missing = [n for n, c in [("player", col_player), ("team", col_team), ("goals", col_goals),
                               ("minutes", col_minutes)] if c is None]
    if missing:
        logger.warning(
            "Understat (jucători): nu am găsit coloanele %s printre %s. "
            "Verifică manual raw.columns și ajustează candidații din fetch_understat_player_match_stats().",
            missing, list(raw.columns),
        )
        return pd.DataFrame(columns=["Player", "Team", "Goals", "Assists", "Minutes"])

    out = pd.DataFrame({
        "Player": raw[col_player],
        "Team": raw[col_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
        "Goals": pd.to_numeric(raw[col_goals], errors="coerce"),
        "Assists": pd.to_numeric(raw[col_assists], errors="coerce") if col_assists else np.nan,
        "Minutes": pd.to_numeric(raw[col_minutes], errors="coerce"),
    })
    out = out.dropna(subset=["Player", "Team", "Minutes"])
    logger.info(
        "Understat (jucători): %d rânduri jucător-meci (%d jucători distincți).",
        len(out), out["Player"].nunique(),
    )
    if col_assists is None:
        logger.warning(
            "Understat (jucători): nu am găsit coloana 'assists' — piața Pasă de gol "
            "oricând nu va fi disponibilă, doar Marcator Oricând."
        )
    return out


def fetch_fbref_xg(
    league: str = config.DEFAULT_LEAGUE,
    seasons: Iterable[int] = config.SOCCERDATA_SEASONS,
) -> pd.DataFrame:
    """La fel ca fetch_understat_xg, dar din FBref. Sursă secundară — dacă
    eșuează (Cloudflare, schimbare de structură HTML), întoarce un DataFrame
    gol în loc să oprească tot pipeline-ul; feature_engineering foloseşte
    Understat ca sursă principală de xG. `league` — cod scurt, la fel ca la
    fetch_understat_xg()."""
    soccerdata_league, league_code = _resolve_soccerdata_league(league)
    try:
        from soccerdata import FBref

        reader = FBref(leagues=soccerdata_league, seasons=list(seasons))
        raw = _call_with_timeout(
            reader.read_team_match_stats, stat_type="schedule", timeout=config.SCRAPER_TIMEOUT_SECONDS * 4,
        )
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = ["_".join(str(x) for x in tup if x) for tup in raw.columns]
        raw = raw.reset_index()

        col_date = _find_col(raw, ["date"])
        col_team = _find_col(raw, ["team"])
        col_opp = _find_col(raw, ["opponent"])
        col_xg = _find_col(raw, ["x_g", "xg"])
        col_xga = _find_col(raw, ["x_ga", "xga"])

        if not all([col_date, col_team, col_xg]):
            logger.warning("FBref: coloane xG nu au fost găsite (%s) — sar peste FBref.", list(raw.columns))
            return pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])

        out = pd.DataFrame({
            "date": pd.to_datetime(raw[col_date], errors="coerce"),
            "team_canon": raw[col_team].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)),
            "opponent_canon": raw[col_opp].apply(lambda n: tm.to_canonical(n, "soccerdata", league=league_code)) if col_opp else np.nan,
            "xg": pd.to_numeric(raw[col_xg], errors="coerce"),
            "xg_against": pd.to_numeric(raw[col_xga], errors="coerce") if col_xga else np.nan,
        })
        logger.info("FBref: %d rânduri echipă-meci cu xG", out["xg"].notna().sum())
        return out.dropna(subset=["date", "team_canon"])
    except Exception as exc:
        logger.warning("FBref indisponibil (%s) — continui doar cu Understat pentru xG.", exc)
        return pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])


# ---------------------------------------------------------------------------
# 4. Orchestrare — un singur apel care întoarce toate sursele brute
# ---------------------------------------------------------------------------
def build_raw_dataset(
    seasons: Iterable[str] = config.TRAIN_SEASONS,
    league: str = config.DEFAULT_LEAGUE,
    fetch_elo: bool = True,
    fetch_xg: bool = True,
    match_source: str = "auto",
) -> dict[str, pd.DataFrame]:
    """Punctul de intrare principal pentru antrenare: descarcă toate sursele
    brute și le întoarce într-un dict, gata pentru feature_engineering.py.
    Nu face încă alăturări (joins) — asta e responsabilitatea următorului
    modul, ca fiecare sursă să rămână testabilă independent.

    `league` — cod scurt din config.LEAGUES (ex. "PD" pentru La Liga,
    implicit "PL"/Premier League, ca înainte) — ales o singură dată aici,
    apoi trecut mai departe la fd_couk/football-data.org/Understat/FBref.

    `match_source` — vezi load_match_history(): "auto" (implicit) încearcă
    football-data.co.uk întâi, iar dacă e complet indisponibil, trece
    automat pe football-data.org (mai sărac, dar funcțional)."""
    matches = load_match_history(seasons, league=league, source=match_source)

    result = {"matches": matches}
    empty_elo = pd.DataFrame(columns=["lookup_date", "team_canon", "elo"])
    empty_xg = pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])

    # Plasă de siguranță finală: fetch_elo_for_dates/fetch_understat_xg/fetch_fbref_xg
    # își gestionează deja propriile eșecuri (timeout, circuit breaker) și
    # întorc tabele goale în loc să arunce excepții — dar dacă totuși scapă
    # ceva neprevăzut (ex. o eroare chiar la construcția ClubElo()/Understat()),
    # tot antrenamentul nu trebuie să cadă din cauza unei singure surse
    # opționale. "Nu am putut descărca meciurile de bază" e singurul motiv
    # real de oprire totală — restul sunt îmbunătățiri, nu fundația.
    if fetch_elo:
        try:
            result["elo"] = fetch_elo_for_dates(matches["Date"])
        except Exception as exc:
            logger.error("Elo indisponibil în întregime (%s) — continui fără Elo.", exc)
            result["elo"] = empty_elo
    else:
        logger.info("fetch_elo=False — sar peste ClubElo (Elo nu va fi în model).")
        result["elo"] = empty_elo

    if fetch_xg:
        try:
            result["xg_understat"] = fetch_understat_xg(league=league)
        except Exception as exc:
            logger.error("Understat indisponibil în întregime (%s) — continui fără xG Understat.", exc)
            result["xg_understat"] = empty_xg
        try:
            result["xg_fbref"] = fetch_fbref_xg(league=league)
        except Exception as exc:
            logger.error("FBref indisponibil în întregime (%s) — continui fără xG FBref.", exc)
            result["xg_fbref"] = empty_xg.copy()
    else:
        logger.info("fetch_xg=False — sar peste Understat/FBref (xG nu va fi în model).")
        result["xg_understat"] = empty_xg
        result["xg_fbref"] = empty_xg.copy()

    return result


# ---------------------------------------------------------------------------
# 5. API-Football — meciuri VIITOARE (folosit doar de inference.py)
# ---------------------------------------------------------------------------
# Toate sursele de mai sus (football-data.co.uk, ClubElo, Understat/FBref)
# știu despre meciuri deja JUCATE — perfect pentru antrenare, inutil pentru
# "ce se joacă săptămâna asta". Există DOUĂ surse posibile pentru fixture-uri
# VIITOARE, alese prin config.FIXTURES_SOURCE:
#
#   "football_data_org" (implicit) — planul gratuit include EXPLICIT sezonul
#       curent pentru Premier League. Cont: https://www.football-data.org/client/register
#   "api_football" — mai multe detalii/ligi, DAR planul gratuit acoperă doar
#       un interval istoric fix (ex. "2022 până în 2024"), NU sezonul curent —
#       inutilizabilă pe gratis pentru fixture-uri viitoare, doar dacă ai un
#       plan plătit care acoperă sezonul curent.
#
# config.py are secțiuni întregi dedicate cheilor ambelor — folosite AICI,
# nicăieri altundeva.
def fetch_upcoming_fixtures(
    next_n: int = 10,
    league: str = config.DEFAULT_LEAGUE,
    source: str | None = None,
    matchday: int | None = None,
) -> pd.DataFrame:
    """
    Punct de intrare unic pentru fixture-uri viitoare — desparte pe sursă
    (vezi config.FIXTURES_SOURCE) și deleagă la implementarea potrivită.
    `league` — cod scurt din config.LEAGUES (ex. "PD" pentru La Liga,
    implicit "PL"), alege competiția football-data.org / liga API-Football.
    `source` suprascrie config.FIXTURES_SOURCE pentru un singur apel, dacă
    vrei explicit una sau alta fără să schimbi variabila de mediu — sau
    `"auto"`: încearcă football_data_org întâi, iar dacă eșuează (orice
    excepție — site picat, timeout, etc.), încearcă api_football ca
    rezervă, cu avertisment clar pentru fiecare eșec. Dacă amândouă eșuează,
    ridică o eroare care conține AMBELE mesaje, nu doar ultimul.

    `matchday` (doar pentru football_data_org) — cere DIRECT etapa cu acel
    număr, în loc de "următoarele N meciuri SCHEDULED". Dacă etapa cerută e
    deja jucată, meciurile vin cu Status="FINISHED" (nu "SCHEDULED") — codul
    tot le întoarce (nu filtrează după status când dai matchday explicit),
    dar orice predicție pe ele e retrospectivă, nu o prognoză reală. NU e
    suportat cu source="api_football" sau în modul "auto" (dacă rezerva
    ajunge să fie folosită, ignoră matchday și cere "următoarele N").

    Returnează un DataFrame cu FixtureId, Date (UTC, fără fus orar atașat),
    HomeTeam/AwayTeam (nume brute de la sursă) și HomeTeamCanon/AwayTeamCanon
    (nume canonice, prin team_mapping — aceleași ID-uri canonice folosite și
    pentru meciurile istorice din football-data.co.uk, ca cele două surse să
    se poată alătura în feature_engineering.build_inference_features).
    """
    source = (source or config.FIXTURES_SOURCE).strip().lower()

    if source == "auto":
        try:
            return _fetch_upcoming_fixtures_football_data_org(league=league, next_n=next_n, matchday=matchday)
        except Exception as exc_primary:
            logger.warning(
                "football_data_org a eșuat (%s) — încerc api_football ca rezervă...", exc_primary,
            )
            try:
                return _fetch_upcoming_fixtures_api_football(league=league, next_n=next_n)
            except Exception as exc_fallback:
                raise RuntimeError(
                    f"Ambele surse de fixture-uri au eșuat. football_data_org: {exc_primary}. "
                    f"api_football: {exc_fallback}."
                ) from exc_fallback

    if source == "football_data_org":
        return _fetch_upcoming_fixtures_football_data_org(league=league, next_n=next_n, matchday=matchday)
    if source == "api_football":
        if matchday is not None:
            raise ValueError("`matchday` e suportat doar pentru sursa 'football_data_org' momentan.")
        return _fetch_upcoming_fixtures_api_football(league=league, next_n=next_n)
    raise ValueError(
        f"Sursă necunoscută pentru fixture-uri: {source!r}. Folosește "
        "'football_data_org', 'api_football' sau 'auto' (config.FIXTURES_SOURCE)."
    )


def _fetch_upcoming_fixtures_football_data_org(
    league: str = config.DEFAULT_LEAGUE,
    competition_code: str | None = None,
    next_n: int = 10,
    matchday: int | None = None,
) -> pd.DataFrame:
    """
    NU înghițim excepția în tăcere (spre deosebire de fetch_elo_for_dates/
    fetch_understat_xg/fetch_fbref_xg, surse OPȚIONALE la antrenare): la
    inferență, dacă nu putem afla ce meciuri urmează, nu există nimic de
    prezis — un tabel gol "grațios" ar ascunde o problemă reală (cheie
    greșită, cod de competiție greșit, limită de request depășită) în loc
    s-o semnaleze.
    """
    competition_code = competition_code or config.get_league(league)["fdorg_code"]
    key = config.require_football_data_org_key()
    headers = {"X-Auth-Token": key}
    url = f"{config.FOOTBALL_DATA_ORG_BASE_URL}/competitions/{competition_code}/matches"

    params = {"matchday": matchday} if matchday is not None else {"status": "SCHEDULED"}
    resp = requests.get(url, headers=headers, params=params, timeout=config.SCRAPER_TIMEOUT_SECONDS)

    if resp.status_code == 429:
        raise RuntimeError(
            "football-data.org: prea multe cereri (limită 10/minut pe planul gratuit) "
            "— așteaptă un minut și încearcă din nou."
        )
    if resp.status_code == 403:
        raise RuntimeError(
            f"football-data.org: acces respins (403) pentru competiția '{competition_code}'. "
            "Verifică FOOTBALL_DATA_ORG_KEY (repr(os.environ['FOOTBALL_DATA_ORG_KEY']), ca să "
            "prinzi spații/newline rămase de la copiere) sau dacă planul tău acoperă "
            "competiția asta."
        )
    resp.raise_for_status()
    payload = resp.json()

    matches = payload.get("matches", [])
    if not matches:
        logger.warning(
            "football-data.org nu a întors niciun meci pentru competiția '%s'%s — "
            "verifică FOOTBALL_DATA_ORG_COMPETITION_CODE din config.py, sau dacă numărul "
            "de etapă/perioada chiar au meciuri.", competition_code,
            f" (matchday={matchday})" if matchday is not None else " SCHEDULED",
        )
        return pd.DataFrame(columns=[
            "FixtureId", "Date", "HomeTeam", "AwayTeam", "HomeTeamCanon", "AwayTeamCanon",
            "Status", "Matchday", "HomeGoals", "AwayGoals",
        ])

    rows = []
    for m in matches:
        try:
            home_name = m["homeTeam"]["name"]
            away_name = m["awayTeam"]["name"]
            score = m.get("score", {}).get("fullTime", {}) or {}
            rows.append({
                "FixtureId": m["id"],
                "Date": pd.to_datetime(m["utcDate"], utc=True).tz_localize(None),
                "HomeTeam": home_name,
                "AwayTeam": away_name,
                "HomeTeamCanon": tm.to_canonical(home_name, "football_data_org", league=league),
                "AwayTeamCanon": tm.to_canonical(away_name, "football_data_org", league=league),
                "Status": m.get("status"),
                "Matchday": m.get("matchday"),
                "HomeGoals": score.get("home"),
                "AwayGoals": score.get("away"),
            })
        except (KeyError, TypeError) as exc:
            logger.warning("Meci football-data.org cu structură neașteptată, îl ignor: %s (%s)", m, exc)

    out = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    if matchday is None:
        out = out.head(next_n).reset_index(drop=True)
    if matchday is not None:
        logger.info(
            "football-data.org: %d meciuri găsite pentru etapa %d (competiție=%s).",
            len(out), matchday, competition_code,
        )
    else:
        logger.info(
            "football-data.org: %d meciuri SCHEDULED găsite (competiție=%s), primele %d păstrate.",
            len(rows), competition_code, len(out),
        )
    return out


def _fetch_upcoming_fixtures_api_football(
    league: str = config.DEFAULT_LEAGUE,
    league_id: int | None = None,
    season: int = config.API_FOOTBALL_SEASON,
    next_n: int = 10,
) -> pd.DataFrame:
    """
    Aduce următoarele `next_n` meciuri PROGRAMATE (neîncepute) pentru
    `league_id`/`season` din API-Football — direct de la api-sports.io, sau
    prin RapidAPI dacă `config.USE_RAPIDAPI=True` (headerele diferă între
    cele două căi de acces, gestionat automat mai jos). `league_id` implicit
    se ia din `league` (config.get_league) — dă-l explicit doar dacă vrei
    să suprascrii ID-ul ligii. Vezi docstring-ul modulului mai sus — planul
    gratuit API-Football de regulă NU acoperă sezonul curent; dacă primești
    o eroare de tipul "Free plans do not have access to this season", asta e
    cauza, nu un bug de cod — fie treci la "football_data_org" (implicit),
    fie faci upgrade la un plan care acoperă sezonul curent.
    """
    league_id = league_id or config.get_league(league)["api_football_id"]
    key = config.require_api_football_key()

    if config.USE_RAPIDAPI:
        headers = {"x-rapidapi-key": key, "x-rapidapi-host": config.RAPIDAPI_HOST}
        base_url = f"https://{config.RAPIDAPI_HOST}"
    else:
        headers = {"x-apisports-key": key}
        base_url = config.API_FOOTBALL_BASE_URL

    params = {"league": league_id, "season": season, "next": next_n}
    resp = requests.get(f"{base_url}/fixtures", headers=headers, params=params, timeout=config.SCRAPER_TIMEOUT_SECONDS)
    resp.raise_for_status()
    payload = resp.json()

    api_errors = payload.get("errors")
    if api_errors:
        # API-Football întoarce HTTP 200 chiar și la erori logice (cheie
        # greșită, plan fără acces la sezon, limită de request depășită) —
        # trebuie verificat explicit.
        token_error = ""
        plan_error = ""
        if isinstance(api_errors, dict):
            token_error = str(api_errors.get("token", "")).lower()
            plan_error = str(api_errors.get("plan", "")).lower()
        if "application key" in token_error or "missing" in token_error:
            # Cea mai frecventă cauză pentru "missing": o cheie luată de pe
            # RapidAPI trimisă cu header-ul pentru abonament direct
            # api-sports.io (sau invers) — API-ul răspunde "missing" în
            # ambele cazuri, nu doar când chiar lipsește cheia.
            raise RuntimeError(
                f"API-Football a respins cheia: {api_errors}. Cauze frecvente, în "
                "ordinea probabilității: "
                "(1) cheia e de la RapidAPI, dar config.USE_RAPIDAPI e False (sau invers) — "
                "setează os.environ['USE_RAPIDAPI']='true' ÎNAINTE de a importa "
                "config/data_ingestion/inference (dacă modulele au fost deja importate în "
                "sesiunea curentă, un simplu os.environ nu mai ajunge — repornește runtime-ul); "
                "(2) cheia are spații/newline rămase de la copiere — verifică cu "
                "repr(os.environ['API_FOOTBALL_KEY']); "
                "(3) contul de pe api-football.com nu e încă activat/verificat. "
                "Testează izolat cu: requests.get('https://v3.football.api-sports.io/status', "
                "headers={'x-apisports-key': cheia}) — endpoint-ul /status nu consumă din cotă."
            )
        if "plan" in plan_error or "season" in plan_error:
            raise RuntimeError(
                f"API-Football: {api_errors}. Planul tău nu acoperă sezonul {season} — "
                "asta NU e un bug de cod, e o limitare a planului. Cea mai simplă rezolvare: "
                "folosește sursa implicită football_data_org (nu mai trebuie să faci nimic, "
                "doar nu suprascrie config.FIXTURES_SOURCE la 'api_football'), sau fă upgrade "
                "la un plan API-Football care acoperă sezonul curent."
            )
        raise RuntimeError(f"API-Football a întors erori: {api_errors}")

    fixtures = payload.get("response", [])
    if not fixtures:
        logger.warning(
            "API-Football nu a întors niciun meci viitor pentru league=%s season=%s "
            "(next=%d). Verifică API_FOOTBALL_LEAGUE_ID/API_FOOTBALL_SEASON din "
            "config.py, sau dacă sezonul chiar are meciuri programate acum.",
            league_id, season, next_n,
        )
        return pd.DataFrame(columns=[
            "FixtureId", "Date", "HomeTeam", "AwayTeam", "HomeTeamCanon", "AwayTeamCanon", "Status",
        ])

    rows = []
    for item in fixtures:
        try:
            fixture = item["fixture"]
            home_name = item["teams"]["home"]["name"]
            away_name = item["teams"]["away"]["name"]
            rows.append({
                "FixtureId": fixture["id"],
                "Date": pd.to_datetime(fixture["date"], utc=True).tz_localize(None),
                "HomeTeam": home_name,
                "AwayTeam": away_name,
                "HomeTeamCanon": tm.to_canonical(home_name, "api_football", league=league),
                "AwayTeamCanon": tm.to_canonical(away_name, "api_football", league=league),
                "Status": fixture.get("status", {}).get("short"),
            })
        except (KeyError, TypeError) as exc:
            logger.warning("Fixture API-Football cu structură neașteptată, îl ignor: %s (%s)", item, exc)

    out = pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)
    logger.info("API-Football: %d meciuri viitoare găsite (league=%s, season=%s, next=%d).",
                len(out), league_id, season, next_n)
    return out
