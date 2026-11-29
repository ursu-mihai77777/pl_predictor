"""
european_cups.py
================
Date pentru cupele europene (Champions League acum; Europa/Conference League
după ce proba de surse arată de unde le luăm) + campionate naționale, din
openfootball (GitHub, domeniu public, FĂRĂ cheie API).

De ce openfootball: e singura sursă pe care am putut-o verifica EU, pe date
reale, din sandbox (15 sezoane de Champions League, 2011-12 .. 2025-26, plus
campionatele Angliei, Spaniei, Italiei, Germaniei și Belgiei). Tot ce e aici
a fost testat pe fișierele reale, nu doar pe exemple sintetice.

Ce face:
  1. `parse_footballtxt()` -- citește formatul "football.txt" (rânduri de tip
     `Tue Sep 16 2025` / `18:45  Athletic Club (ESP)  v Arsenal FC (ENG)  0-2 (0-0)`),
     inclusiv prelungiri (`a.e.t.`) și penalty-uri (`pen.`). Scorul "oficial"
     pentru model e cel de la 90 de minute (asta decontează piața 1X2).
  2. `ClubRegistry` -- unifică numele de cluburi între sezoane/surse
     ("Bayern München" = "FC Bayern München"), pe țară, ca să nu confunde
     "Manchester City" cu "Manchester United" sau două "Madrid".
  3. `load_matches()` -- descarcă (cu cache pe disc) și unește Champions
     League + campionatele naționale într-un singur tabel de meciuri cu
     ID-uri canonice de club.
"""
from __future__ import annotations

import difflib
import logging
import re
import time
import unicodedata
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests

import config

logger = logging.getLogger("pl_predictor.european_cups")

OPENFOOTBALL_RAW = "https://raw.githubusercontent.com/openfootball"

# Competițiile europene de cluburi din repo-ul openfootball/champions-league: cheie -> (fișier din folderul sezonului,
# primul sezon care EXISTĂ în repo). Verificat pe GitHub la 2026-10-24: el.txt din 2020-21, conf.txt din 2021-22, ambele până în
# 2024-25; sezonul 2025-26 are DOAR cl.txt (EL și ECL lipsesc din repo la această dată). Sezoanele lipsă (404) se sar automat,
# deci când openfootball le publică, intră singure.
EURO_COMPETITIONS: dict[str, tuple[str, int]] = {"CL": ("cl", 2011), "EL": ("el", 2020), "ECL": ("conf", 2021)}

# Cod țară (cel din fișierele CL: ENG, ESP...) -> șablon de cale în openfootball pentru campionatul național.
# Căile le-am verificat pe GitHub; sezoanele lipsă (404) se sar automat. Țări din CL fără sursă aici
# (Austria, Cehia, Elveția, Danemarca...): Elo-ul lor se actualizează DOAR din meciurile de cupă.
DOMESTIC_SOURCES: dict[str, str] = {
    "ENG": "england/master/{season}/1-premierleague.txt",
    "ESP": "espana/master/{season}/1-liga.txt",
    "ITA": "italy/master/{season}/1-seriea.txt",
    "GER": "deutschland/master/{season}/1-bundesliga.txt",
    "BEL": "belgium/master/{season}/be1.txt",
    "FRA": "europe/master/france/{season}_fr1.txt",
    "NED": "europe/master/netherlands/{season}_nl1.txt",
    "POR": "europe/master/portugal/{season}_pt1.txt",
    "TUR": "europe/master/turkey/{season}_tr1.txt",
    "SCO": "europe/master/scotland/{season}_sco1.txt",
    "GRE": "europe/master/greece/{season}_gr1.txt",
}

_MONTHS = {m: i for i, m in enumerate(
    ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}
_WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

_DATE_RE = re.compile(r"^\s*(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d{1,2})(?:\s+(\d{4}))?\s*$")
_STAGE_RE = re.compile(r"^\s*▪\s*(.+?)\s*$")
_TIME = r"(?:\d{1,2}[:.]\d{2}|--:--)"
_MATCH_RE = re.compile(r"^\s*(?:(" + _TIME + r")\s+)?(?P<home>.+?)\s+v\s+(?P<rest>.+?)\s*$")
_REST_RE = re.compile(r"^(?P<away>.+?)(?:\s+(?P<score>\d+-\d+.*))?$")
_COUNTRY_RE = re.compile(r"^(?P<name>.*?)\s*\((?P<cc>[A-Z]{3})\)\s*$")
_SCORE_PEN = re.compile(r"^(\d+)-(\d+)\s+pen\.\s+(\d+)-(\d+)\s+a\.e\.t\.(?:\s*\((.*)\))?\s*$")
_SCORE_AET = re.compile(r"^(\d+)-(\d+)\s+a\.e\.t\.(?:\s*\((.*)\))?\s*$")
_SCORE_FT = re.compile(r"^(\d+)-(\d+)(?:\s*\((\d+)-(\d+)\))?\s*$")

_KNOCKOUT_RE = re.compile(r"round of|quarter|semi|final|play-?off|knockout", re.I)


def _split_country(team: str, default_country: str | None) -> tuple[str, str | None]:
    m = _COUNTRY_RE.match(team.strip())
    if m:
        return m.group("name").strip(), m.group("cc")
    return team.strip(), default_country


def _parse_score_tail(tail: str | None) -> dict:
    """Interpretează partea de scor. Întoarce dict cu câmpurile numerice și 'ok'.

    FTHG/FTAG = scorul la 90 de minute (ce decontează 1X2). Pentru meciuri cu
    prelungiri, 90' e primul număr din paranteză: `4-1 a.e.t. (3-1, 1-0)` ->
    scor final 4-1, la 90' 3-1, la pauză 1-0. Dacă paranteza are UN singur
    număr într-un meci cu prelungiri (ex. `0-0 a.e.t. (0-0)`), îl tratez ca
    scor la 90' -- verificat pe datele reale (vezi _check_real_cups_data.py:
    numără aceste cazuri)."""
    out = dict(ok=False, FTHG=None, FTAG=None, HTHG=None, HTAG=None,
               ExtraTime=False, Penalties=False, PenHome=None, PenAway=None)
    if not tail:
        return out
    tail = tail.strip()
    m = _SCORE_PEN.match(tail)
    if m:
        ph, pa, eh, ea, par = m.groups()
        nums = re.findall(r"(\d+)-(\d+)", par or "")
        ft = nums[0] if nums else (eh, ea)
        ft = ft if isinstance(ft, tuple) else (ft[0], ft[1])
        out.update(ok=True, ExtraTime=True, Penalties=True, PenHome=int(ph), PenAway=int(pa),
                   FTHG=int(ft[0]), FTAG=int(ft[1]))
        if len(nums) > 1:
            out.update(HTHG=int(nums[1][0]), HTAG=int(nums[1][1]))
        return out
    m = _SCORE_AET.match(tail)
    if m:
        eh, ea, par = m.groups()
        nums = re.findall(r"(\d+)-(\d+)", par or "")
        ft = nums[0] if nums else (eh, ea)
        out.update(ok=True, ExtraTime=True, FTHG=int(ft[0]), FTAG=int(ft[1]))
        if len(nums) > 1:
            out.update(HTHG=int(nums[1][0]), HTAG=int(nums[1][1]))
        return out
    m = _SCORE_FT.match(tail)
    if m:
        h, a, hh, ha = m.groups()
        out.update(ok=True, FTHG=int(h), FTAG=int(a))
        if hh is not None:
            out.update(HTHG=int(hh), HTAG=int(ha))
        return out
    return out


def _resolve_date(weekday: str, mon: str, day: int, year: int | None, cur_year: int, last_month: int):
    """Alege anul pentru o dată fără an folosind ziua săptămânii ca verificare
    (openfootball dă `Tue Sep 27`, fără an, după prima dată din fișier)."""
    m = _MONTHS[mon]
    if year is not None:
        return year, date(year, m, day)
    y = cur_year + 1 if m < last_month else cur_year
    for cand in (y, y - 1, y + 1):
        try:
            d = date(cand, m, day)
        except ValueError:
            continue
        if _WEEKDAYS[d.weekday()] == weekday:
            return cand, d
    return y, date(y, m, day)  # ziua săptămânii nu se potrivește -- păstrăm presupunerea, e rar


_MATCH_B_RE = re.compile(
    r"^\s*(?:(?P<time>" + _TIME + r")\s+)?(?P<home>\S.*?)\s{2,}"
    r"(?P<score>\d+-\d+(?:\s+\(\s*\d+-\d+(?:\s*,\s*\d+-\d+)?\s*\))?)\s{2,}(?P<away>\S.*?)\s*$"
)
_NOTE_RE = re.compile(r"\[([^\]]*)\]")
_SCORER_RE = re.compile(r"\s*(?P<player>[^,;]+?)\s+(?P<minute>\d+(?:\+\d+)?)'\s*(?:\((?P<kind>p|og|pen\.?|o\.g\.)\))?\s*$", re.I)


def _parse_scorers(block: str, home_goals, away_goals) -> tuple[list[dict], list[dict]]:
    """Parsează bucata `(Marcator 12', Alt Marcator 45+1'(p); Oaspete 60')`.

    Convenția fișierelor: `;` separă marcatorii gazdei de cei ai oaspetelui.
    Fără `;` atribuim după scor (dacă a marcat doar o echipă); dacă e
    ambiguu (ambele au marcat, fără `;`) NU ghicim -- întoarcem listele goale.
    `(og)` = autogol: golul se creditează echipei, dar jucătorul e din cealaltă
    -- îl marchez kind='og' ca să nu-l numărăm ca golgheter."""
    inner = block.strip()
    if inner.startswith("("):
        inner = inner[1:]
    if inner.endswith(")"):
        inner = inner[:-1]
    inner = re.sub(r"\s+", " ", inner).strip()
    if not inner:
        return [], []
    parts = [p for p in inner.split(";")]

    def entries(text: str) -> list[dict]:
        out = []
        # separăm pe virgule care NU sunt în interiorul unei paranteze
        for chunk in re.split(r",(?![^()]*\))", text):
            chunk = chunk.strip()
            if not chunk:
                continue
            m = _SCORER_RE.match(chunk)
            if m:
                kind = (m.group("kind") or "").lower()
                out.append(dict(player=m.group("player").strip(), minute=m.group("minute"),
                                kind="pen" if kind.startswith("p") else ("og" if kind else "goal")))
            else:
                # "Nume 12', 45'" -- minut suplimentar pentru ultimul marcator
                mm = re.fullmatch(r"(\d+(?:\+\d+)?)'\s*(?:\((p|og)\))?", chunk)
                if mm and out:
                    out.append(dict(player=out[-1]["player"], minute=mm.group(1),
                                    kind="pen" if mm.group(2) == "p" else ("og" if mm.group(2) else "goal")))
        return out

    if len(parts) == 2:
        return entries(parts[0]), entries(parts[1])
    if len(parts) == 1:
        if home_goals is not None and away_goals is not None:
            if away_goals == 0 and home_goals > 0:
                return entries(parts[0]), []
            if home_goals == 0 and away_goals > 0:
                return [], entries(parts[0])
    return [], []


def parse_footballtxt(text: str, season: str, competition: str, default_country: str | None = None) -> pd.DataFrame:
    """Parsează un fișier football.txt într-un DataFrame (un rând / meci).

    Două formate de rând apar în datele reale (verificat pe toate fișierele):
      A) `Home v Away 2-1 (1-0)`           (CL, sezonul curent, unele campionate)
      B) `Home   2-1 (1-0)   Away`         (multe sezoane vechi + 2025-26), uneori
         urmat de rânduri cu marcatori `(Nume 12', Nume 45'; Nume 70')`.

    `season` -- ex. "2025-26" (anul de start dă anul inițial pentru date).
    `default_country` -- pentru campionate naționale (echipele nu au cod de țară în fișier).
    Meciurile `[awarded]` (decise la birou) au Awarded=True -- NU se folosesc la antrenare.
    """
    start_year = int(season[:4])
    cur_year, last_month = start_year, 0
    cur_date: date | None = None
    stage = ""
    rows: list[dict] = []
    skipped: list[str] = []
    scorer_buf: list[str] | None = None
    scorer_depth = 0

    def finish_scorers() -> None:
        nonlocal scorer_buf, scorer_depth
        if scorer_buf is not None and rows:
            h, a = _parse_scorers(" ".join(scorer_buf), rows[-1]["FTHG"], rows[-1]["FTAG"])
            rows[-1]["HomeScorers"], rows[-1]["AwayScorers"] = h, a
        scorer_buf, scorer_depth = None, 0

    for raw in text.splitlines():
        if scorer_buf is not None:  # suntem în mijlocul unui bloc de marcatori pe mai multe rânduri
            scorer_buf.append(raw.strip())
            scorer_depth += raw.count("(") - raw.count(")")
            if scorer_depth <= 0:
                finish_scorers()
            continue
        if not raw.strip() or raw.lstrip().startswith("#") or raw.lstrip().startswith("="):
            continue
        if rows and re.match(r"^\s+\(", raw) and "'" in raw:
            scorer_buf = [raw.strip()]
            scorer_depth = raw.count("(") - raw.count(")")
            if scorer_depth <= 0:
                finish_scorers()
            continue
        sm = _STAGE_RE.match(raw)
        if sm:
            stage = sm.group(1)
            continue
        dm = _DATE_RE.match(raw)
        if dm:
            wd, mon, day, yr = dm.group(1), dm.group(2), int(dm.group(3)), dm.group(4)
            if mon not in _MONTHS:
                skipped.append(raw)
                continue
            cur_year, cur_date = _resolve_date(wd, mon, day, int(yr) if yr else None, cur_year, last_month)
            last_month = _MONTHS[mon]
            continue

        # notițe de tip [awarded] / [cancelled] / (*) pot apărea oriunde pe rând -- le scot
        # înainte de a separa echipele, altfel ajung în numele clubului.
        notes = _NOTE_RE.findall(raw)
        line = _NOTE_RE.sub("", raw).replace("(*)", "")
        awarded = any("award" in n.lower() for n in notes)
        cancelled = any(re.search(r"cancel|postpon|abandon", n, re.I) for n in notes)

        time_s = home_raw = away_raw = tail = None
        mm = _MATCH_RE.match(line)
        if mm:
            time_s = mm.group(1)
            home_raw = mm.group("home")
            rm = _REST_RE.match(mm.group("rest"))
            away_raw = rm.group("away") if rm else mm.group("rest")
            tail = rm.group("score") if rm else None
        else:
            mb = _MATCH_B_RE.match(line)
            if mb:
                time_s, home_raw, away_raw, tail = mb.group("time"), mb.group("home"), mb.group("away"), mb.group("score")
        if home_raw is None or cur_date is None:
            continue

        tail_clean = tail.strip() if tail else tail
        score = _parse_score_tail(tail_clean)
        if cancelled:
            score = dict(score, ok=False, FTHG=None, FTAG=None, HTHG=None, HTAG=None)
        if tail_clean and not score["ok"] and not cancelled:
            skipped.append(raw)  # scor într-un format necunoscut -- îl raportăm, nu îl ghicim
        home, hcc = _split_country(home_raw, default_country)
        away, acc = _split_country(away_raw, default_country)
        kickoff = None
        if time_s and time_s != "--:--":
            try:
                hh, mi = re.split(r"[:.]", time_s)
                kickoff = datetime(cur_date.year, cur_date.month, cur_date.day, int(hh), int(mi))
            except ValueError:
                kickoff = None
        rows.append(dict(
            Date=pd.Timestamp(cur_date), Kickoff=kickoff, Season=season, Competition=competition,
            Stage=stage,
            StageType="knockout" if _KNOCKOUT_RE.search(stage) else "league",
            Home=home, Away=away, HomeCountry=hcc, AwayCountry=acc,
            FTHG=score["FTHG"], FTAG=score["FTAG"], HTHG=score["HTHG"], HTAG=score["HTAG"],
            ExtraTime=score["ExtraTime"], Penalties=score["Penalties"],
            PenHome=score["PenHome"], PenAway=score["PenAway"],
            Played=bool(score["ok"]), Awarded=awarded, Cancelled=cancelled, RawScore=tail,
            HomeScorers=[], AwayScorers=[],
        ))

    if scorer_buf is not None:
        finish_scorers()
    if skipped:
        logger.warning("%s %s: %d rânduri neînțelese (primele 3): %s", competition, season, len(skipped), skipped[:3])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for c in ("FTHG", "FTAG", "HTHG", "HTAG", "PenHome", "PenAway"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.attrs["skipped_lines"] = skipped
    return df


# ---------------------------------------------------------------------------
# Unificarea numelor de cluburi
# ---------------------------------------------------------------------------
# Cuvinte "de decor" care nu identifică clubul (FC, AFC, Club, ...). Se scot din cheia
# canonică, deci "Arsenal" = "Arsenal FC", "Barcelona" = "FC Barcelona".
# Nu am inclus aici nume de orașe/porecle: "Espanyol Barcelona" trebuie să RĂMÂNĂ diferit
# de "Barcelona" (regula mea inițială de tip 'submulțime de cuvinte' le unea -- greșit,
# detectat pe datele reale, la fel Lazio/Roma și Cercle/Club Brugge).
_STOP = {
    "fc", "afc", "cf", "sc", "ac", "as", "ss", "ssc", "us", "sv", "vfl", "vfb", "tsg", "fk", "sk", "nk", "bk", "if",
    "club", "de", "del", "di", "da", "do", "dos", "e", "la", "le", "los", "the", "calcio", "football", "futbol",
    "futbolu", "kulubu", "sfp", "pae", "rsc", "rc", "rcd", "ud", "cd", "sd", "ca", "kv", "krc", "kaa", "ksc", "royal",
    "royale", "gnk", "bc", "fsv", "ogc", "sg", "bsc", "ks", "acf", "cfc", "uc", "aj", "sbv", "ae", "gd", "jk",
}


_CHAR_FIX = str.maketrans({"ı": "i", "ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ß": "ss", "æ": "ae", "œ": "oe"})


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name.translate(_CHAR_FIX))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("&", " and ")
    s = s.replace(".", "")                      # "C.F." -> "cf", "St." -> "st"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _core_key(name: str) -> str:
    """Cheia canonică a unui club: cuvintele care îl identifică, fără decor (FC/AFC/...) și fără ani."""
    norm = _norm(name)
    toks = ["saint" if t == "st" else t for t in norm.split() if t not in _STOP and not t.isdigit()]
    return " ".join(toks) if toks else norm


# Alias-uri manuale (țară, cheie) -> cheie canonică, pentru nume pe care potrivirea automată
# NU le poate lega (nume complet vs. uzual fără cuvinte comune). Construit după inspecția pe
# datele REALE (_check_real_cups_data.py listează clusterele și posibilele îmbinări ratate).
_MANUAL_ALIASES: dict[tuple[str, str], str] = {
    # Spania
    ("ESP", "espanyol barcelona"): "espanyol",
    ("ESP", "deportivo alaves"): "alaves",
    ("ESP", "rayo vallecano madrid"): "rayo vallecano",
    ("ESP", "celta vigo"): "celta",
    ("ESP", "real betis balompie"): "real betis",
    ("ESP", "athletic bilbao"): "athletic",
    ("ESP", "athletic club"): "athletic",
    # Italia
    ("ITA", "internazionale milano"): "inter",
    ("ITA", "internazionale"): "inter",
    ("ITA", "inter milan"): "inter",
    ("ITA", "lazio roma"): "lazio",
    # Germania
    ("GER", "bor monchengladbach"): "borussia monchengladbach",
    ("GER", "monchengladbach"): "borussia monchengladbach",
    ("GER", "borussia m gladbach"): "borussia monchengladbach",
    # Franța
    ("FRA", "olympique lyonnais"): "lyon",
    ("FRA", "olympique lyon"): "lyon",
    ("FRA", "olympique marseille"): "marseille",
    # Portugalia
    ("POR", "sporting clube portugal"): "sporting cp",
    ("POR", "sporting lisbon"): "sporting cp",
    ("POR", "sporting lisboa"): "sporting cp",
    ("POR", "sporting clube braga"): "sporting braga",
    ("POR", "sport lisboa benfica"): "benfica",
    ("POR", "sl benfica"): "benfica",
    # Olanda / Belgia / Grecia / Austria / Azerbaidjan
    ("FRA", "es troyes"): "estac troyes",
    ("GRE", "aris saloniki"): "aris thessaloniki",
    ("POR", "estoril praia"): "estoril",
    ("NED", "psv eindhoven"): "psv",
    ("NED", "feyenoord rotterdam"): "feyenoord",
    ("BEL", "waasland beveren"): "beveren",
    ("GRE", "olympiakos piraeus"): "olympiakos",
    ("GRE", "olympiacos piraeus"): "olympiakos",
    ("AUT", "red bull salzburg"): "rb salzburg",
    ("AZE", "qarabag agdam"): "qarabag",
    ("UKR", "shakhtar donetsk"): "shakhtar donetsk",
    ("RUS", "cska moskva"): "cska moscow",
    ("DEN", "copenhagen"): "kobenhavn",
    # Găsite la inspecția pe datele reale (același club, două denumiri în fișiere diferite -> rating și istoric împărțite în două):
    ("FRA", "racing lens"): "lens",
    ("FRA", "lille osc"): "lille",
    ("FRA", "strasbourg alsace"): "strasbourg",
    ("GRE", "aek athen"): "aek",
    ("GRE", "aek athens"): "aek",
    ("GRE", "ofi heraklion"): "ofi",
    ("GRE", "ofi crete"): "ofi",
    ("GRE", "paok saloniki"): "paok",
    ("GRE", "paok thessaloniki"): "paok",
    ("GRE", "volos nfc"): "volos",
    ("NED", "az alkmaar"): "az",
    ("NED", "cambuur leeuwarden"): "cambuur",
    ("NED", "nec nijmegen"): "nec",
    ("NED", "willem ii tilburg"): "willem ii",
    ("TUR", "aytemiz alanyaspor"): "alanyaspor",
    ("TUR", "atiker konyaspor"): "konyaspor",
    ("TUR", "gazisehir gaziantep"): "gaziantep",
    ("POR", "braga"): "sporting braga",
    ("SRB", "red star belgrade"): "crvena zvezda",
    ("CYP", "pafos"): "paphos",
}

# AS Monaco joacă în campionatul Franței, dar în fișierele CL e etichetat (MCO): fără asta ar fi două cluburi.
_COUNTRY_OVERRIDES: dict[tuple[str, str], str] = {("MCO", "monaco"): "FRA"}


class ClubRegistry:
    """Mapează (țară, nume brut) -> ID canonic 'ENG:manchester city'.

    Reguli, DOAR în interiorul aceleiași țări (evită confuzia a două cluburi
    cu nume asemănător din țări diferite):
      1. cheia canonică (_core_key: fără FC/AFC/Club/ani/accente);
      2. alias manual (_MANUAL_ALIASES);
      3. similaritate difflib >= 0.9 pe cheie, doar pentru chei de >= 6 caractere
         (prinde diferențe de transliterare: Olympiakos/Olympiacos).
    Un nume necunoscut devine club nou -- NU e forțat într-unul existent. Ce e
    ambiguu rămâne separat și apare în raportul de îmbinări posibil ratate,
    ca să-l văd cu ochii mei pe datele reale (vezi _check_real_cups_data.py).
    """

    FUZZY_MIN_RATIO = 0.9
    FUZZY_MIN_LEN = 6

    def __init__(self) -> None:
        self._name_cache: dict[tuple[str, str], str] = {}
        self._ids_by_country: dict[str, set[str]] = {}
        self._display_votes: dict[str, dict[str, int]] = {}

    def resolve(self, name: str, country: str | None, create: bool = True) -> str | None:
        country = country or "UNK"
        name = name.strip()
        ck = (country, name)
        if ck in self._name_cache:
            cid = self._name_cache[ck]
            self._vote(cid, name)
            return cid
        key = _MANUAL_ALIASES.get((country, _core_key(name)), _core_key(name))
        country = _COUNTRY_OVERRIDES.get((country, key), country)
        cid = f"{country}:{key}"
        known = self._ids_by_country.setdefault(country, set())
        if cid not in known:
            hit = None
            if len(key) >= self.FUZZY_MIN_LEN:
                best_r = 0.0
                for other in known:
                    okey = other.split(":", 1)[1]
                    if len(okey) < self.FUZZY_MIN_LEN:
                        continue
                    r = difflib.SequenceMatcher(None, key, okey).ratio()
                    if r > best_r:
                        hit, best_r = other, r
                if best_r < self.FUZZY_MIN_RATIO:
                    hit = None
            if hit is not None:
                cid = hit
            elif create:
                known.add(cid)
            else:
                return None
        self._name_cache[ck] = cid
        self._vote(cid, name)
        return cid

    def _vote(self, cid: str, raw: str) -> None:
        v = self._display_votes.setdefault(cid, {})
        v[raw] = v.get(raw, 0) + 1

    def display_name(self, cid: str) -> str:
        votes = self._display_votes.get(cid)
        if not votes:
            return cid.split(":", 1)[-1].title()
        # cel mai frecvent nume brut; la egalitate, cel mai scurt (de obicei forma uzuală)
        return sorted(votes.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]

    def clusters(self) -> dict[str, list[str]]:
        """Pentru inspecție manuală: id canonic -> numele brute unite sub el."""
        return {cid: sorted(v) for cid, v in self._display_votes.items()}

    def all_ids(self) -> list[str]:
        return sorted(self._display_votes)

    def country_of(self, cid: str) -> str:
        return cid.split(":", 1)[0]

    def add_alias(self, raw_name: str, cid: str) -> None:
        """Leagă manual un nume brut (ex. 'Man City' din football-data.co.uk) de un club EXISTENT. Nu votează
        numele afișat -- afișarea rămâne cea din openfootball."""
        country = self.country_of(cid)
        self._ids_by_country.setdefault(country, set()).add(cid)
        self._name_cache[(country, raw_name.strip())] = cid

    def find(self, name: str, country: str | None = None) -> str | None:
        """Caută un club EXISTENT după nume (pentru fixture-uri din API, unde
        țara nu e cunoscută). Fără `country`, întoarce rezultat DOAR dacă e unic
        în toate țările; altfel None -- nu ghicim."""
        if country:
            return self.resolve(name, country, create=False)
        hits = {self.resolve(name, c, create=False) for c in list(self._ids_by_country)}
        hits.discard(None)
        return hits.pop() if len(hits) == 1 else None


# ---------------------------------------------------------------------------
# Descărcare + cache
# ---------------------------------------------------------------------------
def _cache_dir() -> Path:
    d = config.DATA_DIR / "openfootball"
    d.mkdir(parents=True, exist_ok=True)
    return d


NEGATIVE_CACHE_H = 12      # un fișier care a dat 404 nu se mai cere încă atâtea ore (sezoane nepublicate: altfel fiecare rulare cere zeci de adrese inutile și GitHub răspunde 429)


def fetch_text(url: str, cache_name: str, refresh: bool = False, timeout: int = 40) -> str | None:
    """Descarcă (sau citește din cache) un fișier text. Întoarce None dacă nu
    există (404) -- ex. sezonul 2026-27 al CL încă nepublicat; «nu există» se ține minte `NEGATIVE_CACHE_H` ore (fișier `<nume>.404`), ca rulările
    dese să nu repete cereri inutile. Alte erori (rețea, 429) se propagă ca excepție, ca să nu le confundăm cu 'fișier lipsă'; singura excepție:
    la o re-descărcare (`refresh`) eșuată, dacă există o copie în cache, se folosește ea (mai bine datele de ieri decât nicio pagină)."""
    path = _cache_dir() / cache_name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    neg = path.with_name(cache_name + ".404")
    if not path.exists() and neg.exists() and (time.time() - neg.stat().st_mtime) < NEGATIVE_CACHE_H * 3600:
        return None
    try:
        r = requests.get(url, timeout=timeout)
        if r.status_code == 404:
            neg.write_text(url, encoding="utf-8")
            return None
        r.raise_for_status()
    except requests.RequestException as exc:
        if path.exists():
            logger.warning("re-descărcarea %s a eșuat (%s): folosesc copia din cache", cache_name, str(exc)[:80])
            return path.read_text(encoding="utf-8")
        raise
    r.encoding = "utf-8"
    path.write_text(r.text, encoding="utf-8")
    if neg.exists():
        neg.unlink()
    return r.text


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def load_matches(
    first_season: int = 2011,
    last_season: int | None = None,
    domestic: bool = True,
    refresh_seasons: tuple[str, ...] = (),
    registry: ClubRegistry | None = None,
    competitions: tuple[str, ...] = ("CL", "EL", "ECL"),
) -> tuple[pd.DataFrame, ClubRegistry]:
    """Tabel unic de meciuri: competițiile europene cerute (implicit CL + Europa League + Conference League) +
    (opțional) campionatele naționale disponibile. Coloane noi: HomeId / AwayId (ID-uri canonice).

    `refresh_seasons` -- sezoane de re-descărcat chiar dacă există în cache
    (ex. sezonul curent, ca să prinzi rezultatele noi)."""
    last_season = last_season or current_season_start()
    registry = registry or ClubRegistry()
    frames: list[pd.DataFrame] = []

    for comp in competitions:
        fname, first_exists = EURO_COMPETITIONS[comp]
        for y in range(max(first_season, first_exists), last_season + 1):
            s = season_label(y)
            txt = fetch_text(f"{OPENFOOTBALL_RAW}/champions-league/master/{s}/{fname}.txt", f"{comp}_{s}.txt", refresh=s in refresh_seasons)
            if txt:
                frames.append(parse_footballtxt(txt, s, comp))

    if domestic:
        for cc, tpl in DOMESTIC_SOURCES.items():
            for y in range(first_season, last_season + 1):
                s = season_label(y)
                txt = fetch_text(f"{OPENFOOTBALL_RAW}/{tpl.format(season=s)}", f"{cc}_{s}.txt", refresh=s in refresh_seasons)
                if txt:
                    df = parse_footballtxt(txt, s, f"LEAGUE_{cc}", default_country=cc)
                    frames.append(df)

    frames = [f for f in frames if not f.empty]
    if not frames:
        raise RuntimeError("Nu am putut încărca niciun meci (verifică conexiunea la raw.githubusercontent.com).")
    matches = pd.concat(frames, ignore_index=True)

    # ordinea de rezolvare contează puțin pentru nume -- procesăm cronologic ca "numele recent" să voteze ultimul
    matches = matches.sort_values(["Date", "Kickoff"], kind="stable").reset_index(drop=True)
    matches["HomeId"] = [registry.resolve(n, c) for n, c in zip(matches["Home"], matches["HomeCountry"])]
    matches["AwayId"] = [registry.resolve(n, c) for n, c in zip(matches["Away"], matches["AwayCountry"])]
    return matches, registry
