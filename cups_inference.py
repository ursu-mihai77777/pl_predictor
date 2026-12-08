"""
cups_inference.py
=================
Partea "live": încarcă datele, completează cu rezultatele recente (openfootball are ~1 lună întârziere
și NU are încă Champions League 2026-27), antrenează modelul și produce predicții + context
(ultimele 5, H2H, marcatori) pentru meciuri viitoare.

Surse de rezultate recente (toate GRATUITE; niciuna nu a putut fi testată din sandbox -- rețeaua de aici
blochează API-urile de fotbal. De aceea `probe_sources.py` există și de aceea fiecare funcție de aici
întoarce un RAPORT cu ce a mers și ce nu, în loc să presupună):
  1. football-data.co.uk  -> rezultate campionate (CSV, fără cheie)     fetch_fd_couk_recent()
  2. football-data.org    -> meciuri CL + cele 5 campionate, inclusiv viitoare (cheie gratuită) fetch_fdorg_competition()
  3. un CSV al tău        -> orice altceva                               parse_results_csv()
"""
from __future__ import annotations

import difflib
import io
import logging
import re
from datetime import date

import numpy as np
import pandas as pd
import requests

import cups_exotics as cx
import cups_model as cm
import cups_players as cp
import european_cups as ec

logger = logging.getLogger("pl_predictor.cups_inference")

FD_COUK_CODES = {"ENG": "E0", "ESP": "SP1", "ITA": "I1", "GER": "D1", "FRA": "F1",
                 "NED": "N1", "POR": "P1", "BEL": "B1", "SCO": "SC0", "TUR": "T1", "GRE": "G1"}
FD_COUK_URL = "https://www.football-data.co.uk/mmz4281/{season}/{code}.csv"
LEAGUE_TO_COUNTRY = {"PL": "ENG", "PD": "ESP", "SA": "ITA", "BL1": "GER", "FL1": "FRA"}
FDORG_STAGES = {  # stage football-data.org -> (text, tip)
    "LEAGUE_STAGE": ("League", "league"), "PLAYOFFS": ("Knockout Round Play-offs", "knockout"),
    "LAST_16": ("Round of 16", "knockout"), "QUARTER_FINALS": ("Quarter-finals", "knockout"),
    "SEMI_FINALS": ("Semi-finals", "knockout"), "FINAL": ("Final", "knockout"),
}
STAGE_CHOICES = ["League phase", "Knockout Round Play-offs", "Round of 16", "Quarter-finals", "Semi-finals", "Final"]

# Competițiile pentru care interfața poate prezice. Cheia = valoarea din coloana `Competition` a datelor.
COMPETITIONS = {
    "CL": dict(label="Champions League", kind="cup", fdorg="CL", country=None, aliases=("cl", "ucl", "champions league", "liga campionilor")),
    # Europa / Conference League: istoric din openfootball (până în 2024-25); football-data.org NU le include în planul gratuit
    # (confirmat de `probe_report.txt` din 2026-10-24) => `fdorg=None`: nu există sursă verificată pentru rezultate recente / meciuri viitoare.
    "EL": dict(label="Europa League", kind="cup", fdorg=None, country=None, aliases=("el", "uel", "europa league", "liga europa")),
    "ECL": dict(label="Conference League", kind="cup", fdorg=None, country=None,
                aliases=("ecl", "uecl", "conference league", "europa conference league", "conf league", "liga conferinței")),
    "LEAGUE_ENG": dict(label="Premier League", kind="league", fdorg="PL", country="ENG", aliases=("pl", "epl", "premier league")),
    "LEAGUE_ESP": dict(label="La Liga", kind="league", fdorg="PD", country="ESP", aliases=("pd", "la liga", "laliga")),
    "LEAGUE_ITA": dict(label="Serie A", kind="league", fdorg="SA", country="ITA", aliases=("sa", "serie a", "seriea")),
    "LEAGUE_GER": dict(label="Bundesliga", kind="league", fdorg="BL1", country="GER", aliases=("bl1", "bl", "bundesliga")),
    "LEAGUE_FRA": dict(label="Ligue 1", kind="league", fdorg="FL1", country="FRA", aliases=("fl1", "ligue 1", "ligue1")),
}
TOP5_KEYS = [k for k in COMPETITIONS if k.startswith("LEAGUE_")]


def is_league(comp: str) -> bool:
    return str(comp).startswith("LEAGUE_")


def competition_from_text(text: str | None) -> str | None:
    """'Premier League' / 'PL' / 'CL' / cheia internă -> cheia competiției; altceva -> None (nu ghicim)."""
    t = (text or "").strip().lower()
    if not t:
        return None
    for key, meta in COMPETITIONS.items():
        if t == key.lower() or t == meta["label"].lower() or t in meta["aliases"]:
            return key
    return None


# ---------------------------------------------------------------------------
# Rânduri de meci în schema din european_cups
# ---------------------------------------------------------------------------
def season_for(d: pd.Timestamp) -> str:
    y = d.year if d.month >= 7 else d.year - 1
    return ec.season_label(y)


def make_match_rows(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        row = dict(Kickoff=None, Stage="", StageType="league", HomeCountry=None, AwayCountry=None,
                   HTHG=np.nan, HTAG=np.nan, ExtraTime=False, Penalties=False, PenHome=np.nan, PenAway=np.nan,
                   Played=True, Awarded=False, Cancelled=False, RawScore="", HomeScorers=[], AwayScorers=[])
        row.update(r)
        row["Date"] = pd.Timestamp(row["Date"]).normalize()
        row.setdefault("Season", season_for(row["Date"]))
        rows.append(row)
    return pd.DataFrame(rows)


def stage_type_for(stage: str) -> str:
    return "knockout" if cm.re_ko(stage) else "league"


# ---------------------------------------------------------------------------
# Punte de nume: team_mapping (cele 132 de echipe top-5) -> registrul de cluburi
# ---------------------------------------------------------------------------
def bridge_team_mapping(registry: ec.ClubRegistry) -> dict:
    """Numele din football-data.co.uk ('Man City', 'Ath Madrid') / football-data.org ('Arsenal FC') nu seamănă cu
    cele din openfootball. Tabelul `team_mapping` (deja existent în proiect) le cunoaște; aici le legăm de
    cluburile din registru. Ce nu se leagă e raportat, nu ghicit."""
    try:
        import team_mapping as tm
    except Exception as exc:  # pragma: no cover
        return dict(linked=0, unlinked=[], error=str(exc))
    linked, unlinked = 0, []
    for canon, names in tm._CANONICAL_TEAMS.items():
        country = LEAGUE_TO_COUNTRY.get(names.get("league"))
        if not country:
            continue
        raws = [names[k] for k in ("football_data_org", "api_football", "soccerdata", "fd_couk") if names.get(k)]
        cid = None
        for raw in raws:
            cid = registry.find(raw, country)
            if cid:
                break
        if cid is None:
            unlinked.append(canon)
            continue
        for raw in raws:
            registry.add_alias(raw, cid)
        linked += 1
    return dict(linked=linked, unlinked=sorted(unlinked))


def load_alias_csv(path_or_text, registry: ec.ClubRegistry) -> dict:
    """CSV cu coloanele `alias,club` (club = numele unui club EXISTENT, ex. 'Real Madrid'). Pentru ce nu se potrivește singur."""
    text = path_or_text if "\n" in str(path_or_text) or "," in str(path_or_text) else open(path_or_text, encoding="utf-8").read()
    df = pd.read_csv(io.StringIO(text))
    ok, bad = 0, []
    for r in df.itertuples(index=False):
        cid = registry.find(str(r.club))
        if cid is None:
            bad.append(str(r.club))
            continue
        registry.add_alias(str(r.alias), cid)
        ok += 1
    return dict(added=ok, unknown_clubs=bad)


# ---------------------------------------------------------------------------
# Rezultate recente
# ---------------------------------------------------------------------------
def _decode(content: bytes) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError:
        return content.decode("latin-1")


def parse_fd_couk_csv(text: str, country: str, registry: ec.ClubRegistry) -> tuple[pd.DataFrame, list[str]]:
    """CSV football-data.co.uk (Date dd/mm/yyyy, HomeTeam, AwayTeam, FTHG, FTAG). Întoarce (meciuri jucate, nume noi create)."""
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    need = {"Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"}
    if not need <= set(df.columns):
        raise ValueError(f"CSV fără coloanele {sorted(need - set(df.columns))}; are: {list(df.columns)[:12]}")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    df["ParsedDate"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["ParsedDate"])
    known_before = set(registry.all_ids())
    recs = []
    for r in df.itertuples(index=False):
        h, a = registry.resolve(str(r.HomeTeam), country), registry.resolve(str(r.AwayTeam), country)
        recs.append(dict(Date=r.ParsedDate, Competition=f"LEAGUE_{country}",
                         Home=str(r.HomeTeam), Away=str(r.AwayTeam), HomeCountry=country, AwayCountry=country,
                         HomeId=h, AwayId=a, FTHG=int(r.FTHG), FTAG=int(r.FTAG)))
    new = sorted(set(registry.all_ids()) - known_before)
    return (make_match_rows(recs) if recs else pd.DataFrame()), new


def fetch_fd_couk_recent(registry: ec.ClubRegistry, countries=("ENG", "ESP", "ITA", "GER", "FRA"),
                         season_start: int | None = None, timeout: int = 25) -> tuple[pd.DataFrame, dict]:
    start = season_start or ec.current_season_start()
    code = f"{start % 100:02d}{(start + 1) % 100:02d}"
    frames, report = [], {}
    for c in countries:
        url = FD_COUK_URL.format(season=code, code=FD_COUK_CODES[c])
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            df, new = parse_fd_couk_csv(_decode(r.content), c, registry)
            frames.append(df)
            report[c] = dict(rows=len(df), new_clubs_created=new)
        except Exception as exc:
            report[c] = dict(error=f"{type(exc).__name__}: {exc}")
    return (pd.concat([f for f in frames if len(f)], ignore_index=True) if any(len(f) for f in frames) else pd.DataFrame()), report


def parse_fdorg_matches(js: dict, registry: ec.ClubRegistry, competition: str = "CL") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """JSON football-data.org /competitions/{CL|PL|PD|SA|BL1|FL1}/matches -> (jucate, viitoare, raport).
    Scorul = cel de la 90 de minute (`regularTime` dacă există, altfel `fullTime` doar când meciul s-a terminat în
    timpul regulamentar). Pentru campionate numele se caută întâi în țara ligii (mai sigur)."""
    country = COMPETITIONS.get(competition, {}).get("country")
    league = is_league(competition)

    def _find(name: str):
        """Într-un campionat, un club aparține țării ligii: un nume care s-ar potrivi doar cu un club din ALTĂ țară rămâne
        nerecunoscut (mai bine raportat decât un meci atribuit clubului greșit)."""
        if not country:
            return registry.find(name)
        cid = registry.find(name, country)
        if cid is None:
            g = registry.find(name)
            cid = g if g and g.split(":")[0] == country else None
        return cid
    played, upcoming, unresolved, skipped = [], [], set(), 0
    for m in js.get("matches", []):
        hn, an = (m.get("homeTeam") or {}).get("name"), (m.get("awayTeam") or {}).get("name")
        if not hn or not an:
            continue                                           # echipe încă necunoscute (tragere la sorți nefăcută)
        h, a = _find(hn), _find(an)
        if h is None:
            unresolved.add(hn)
        if a is None:
            unresolved.add(an)
        if league:
            stage_txt, stype = (f"Matchday {m['matchday']}" if m.get("matchday") else "Matchday"), "league"
        else:
            stage_txt, stype = FDORG_STAGES.get(m.get("stage"), (str(m.get("stage") or ""), "league"))
            if stype == "league" and m.get("matchday"):
                stage_txt = f"League, Matchday {m['matchday']}"
        d = pd.Timestamp(m["utcDate"]).tz_localize(None).normalize() if m.get("utcDate") else None
        if d is None:
            continue
        status = m.get("status")
        base = dict(Date=d, Competition=competition, Stage=stage_txt, StageType=stype, Home=hn, Away=an, HomeId=h, AwayId=a)
        if status in ("FINISHED", "AWARDED"):
            sc = m.get("score") or {}
            ft = sc.get("regularTime") or (sc.get("fullTime") if sc.get("duration") in (None, "REGULAR") else None)
            if not ft or ft.get("home") is None:
                skipped += 1
                continue
            if h and a:
                played.append(dict(base, FTHG=int(ft["home"]), FTAG=int(ft["away"]), Awarded=(status == "AWARDED")))
        elif status in ("SCHEDULED", "TIMED", "IN_PLAY", "PAUSED", "LIVE"):         # un meci în desfășurare nu dispare din pagină până nu are scor final
            try:
                kick = pd.Timestamp(m["utcDate"]).tz_convert("Europe/Paris").tz_localize(None)       # ora Europei Centrale, ca în CSV-ul european (UEFA.com)
            except (TypeError, ValueError):
                kick = pd.NaT
            upcoming.append(dict(base, Kickoff=kick))
    rep = dict(played=len(played), upcoming=len(upcoming), unresolved_names=sorted(unresolved), skipped_without_90min_score=skipped)
    return (make_match_rows(played) if played else pd.DataFrame()), pd.DataFrame(upcoming), rep


def parse_fdorg_cl(js: dict, registry: ec.ClubRegistry) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    return parse_fdorg_matches(js, registry, "CL")


def fetch_fdorg_competition(api_key: str, competition: str, registry: ec.ClubRegistry, season: int | None = None, timeout: int = 30):
    """Necesită cheie gratuită football-data.org (header X-Auth-Token). Endpoint-ul și câmpurile sunt cele din
    documentația publică; NU am putut verifica răspunsul real din sandbox -- `probe_sources.py` o face la tine."""
    code = COMPETITIONS[competition]["fdorg"]
    params = {"season": season or ec.current_season_start()}
    r = requests.get(f"https://api.football-data.org/v4/competitions/{code}/matches", headers={"X-Auth-Token": api_key},
                     params=params, timeout=timeout)
    r.raise_for_status()
    return parse_fdorg_matches(r.json(), registry, competition)


def fetch_fdorg_cl(api_key: str, registry: ec.ClubRegistry, season: int | None = None, timeout: int = 30):
    return fetch_fdorg_competition(api_key, "CL", registry, season, timeout)


def parse_results_csv(path_or_text, registry: ec.ClubRegistry, default_competition: str = "CL") -> tuple[pd.DataFrame, dict]:
    """CSV propriu: Date,Home,Away,FTHG,FTAG[,Competition][,Stage][,HomeCountry][,AwayCountry]. Numele se caută în
    registru (cu țara dacă o dai); ce nu se găsește e raportat (nu se creează cluburi fantomă)."""
    text = path_or_text if "\n" in str(path_or_text) else open(path_or_text, encoding="utf-8").read()
    df = pd.read_csv(io.StringIO(text))
    recs, unknown = [], set()
    for r in df.itertuples(index=False):
        hc, ac = getattr(r, "HomeCountry", None), getattr(r, "AwayCountry", None)
        hc = None if pd.isna(hc) else hc
        ac = None if pd.isna(ac) else ac
        h, a = registry.find(str(r.Home), hc), registry.find(str(r.Away), ac)
        if not h:
            unknown.add(str(r.Home))
        if not a:
            unknown.add(str(r.Away))
        if not (h and a):
            continue
        comp = getattr(r, "Competition", None)
        comp = default_competition if comp is None or pd.isna(comp) else (competition_from_text(str(comp)) or str(comp))
        stage = getattr(r, "Stage", "")
        stage = "" if pd.isna(stage) else stage
        recs.append(dict(Date=pd.to_datetime(r.Date, dayfirst=False), Competition=comp, Stage=stage,
                         StageType=stage_type_for(stage), Home=str(r.Home), Away=str(r.Away), HomeId=h, AwayId=a,
                         FTHG=int(r.FTHG), FTAG=int(r.FTAG)))
    return (make_match_rows(recs) if recs else pd.DataFrame()), dict(rows=len(recs), unknown_names=sorted(unknown))


EURO_CSV_COLUMNS = ["Date", "Time", "Competition", "Stage", "Home", "HomeCountry", "Away", "AwayCountry", "FTHG", "FTAG"]
EURO_CSV_COMPETITIONS = ("CL", "EL", "ECL")


def parse_euro_csv(path_or_text, registry: ec.ClubRegistry, today=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """CSV cu meciuri de cupe europene, rezultate ȘI meciuri de jucat într-un singur fișier (singura cale pentru Europa / Conference League
    în 2026-27: nicio sursă gratuită verificată nu le oferă -- vezi README 8.16).

    Coloane: `Date` (AAAA-LL-ZZ), `Time` (HH:MM, opțional: ora de pe UEFA.com, adică Europa Centrală), `Competition` (CL/EL/ECL), `Stage`
    (ex. «Matchday 4»), `Home`, `HomeCountry`, `Away`, `AwayCountry` (cod din 3 litere: ROU, ENG...), `FTHG`, `FTAG` (golurile după 90 de minute).
    Rând cu AMBELE scoruri completate = meci jucat; cu ambele goale = meci de jucat; doar unul completat = eroare (rândul se ignoră și se raportează).

    Numele: se caută mai întâi în registru (țara dată sau, fără țară, doar dacă numele e unic); un club CU țară care nu e în registru (promovat,
    din alt campionat) se CREEAZĂ cu rating de pornire din `EloConfig` și apare în `report["created"]` ca să-l poți verifica cu ochii. Un nume fără
    țară și negăsit NU se creează: se raportează în `unknown_names` și rândul se sare.
    Întoarce (jucate, de jucat, raport); `de jucat` are coloanele pe care le are și `engine.upcoming` (+ `Kickoff`, `Source="csv"`)."""
    text = path_or_text if "\n" in str(path_or_text) else open(path_or_text, encoding="utf-8").read()
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in ("Date", "Competition", "Home", "Away") if c not in df.columns]
    if missing:
        raise ValueError(f"CSV-ul european nu are coloanele obligatorii: {', '.join(missing)} (are: {', '.join(df.columns)})")
    played, upcoming, errors, unknown, created = [], [], [], set(), []
    known_new: dict[tuple, str] = {}

    def club(name: str, country: str) -> str | None:
        name, country = name.strip(), country.strip().upper()
        cid = registry.find(name, country) if country else registry.find(name)
        if cid is None and country:
            if (name, country) in known_new:
                return known_new[(name, country)]
            cid = registry.resolve(name, country, create=True)
            known_new[(name, country)] = cid
            created.append(dict(name=name, country=country, id=cid))
        return cid

    for i, r in df.iterrows():
        line = i + 2
        get = lambda c: str(r.get(c, "")).strip()                                   # noqa: E731
        try:
            d = pd.Timestamp(datetime_strict(get("Date")))
        except ValueError:
            errors.append(f"rândul {line}: data «{get('Date')}» nu e în formatul AAAA-LL-ZZ")
            continue
        comp = competition_from_text(get("Competition"))
        if comp not in EURO_CSV_COMPETITIONS:
            errors.append(f"rândul {line}: competiția «{get('Competition')}» nu e CL / EL / ECL")
            continue
        sh, sa = get("FTHG"), get("FTAG")
        if bool(sh) != bool(sa):
            errors.append(f"rândul {line}: {get('Home')} - {get('Away')}: e completat doar un scor")
            continue
        if sh and not (sh.isdigit() and sa.isdigit()):
            errors.append(f"rândul {line}: scorul «{sh}-{sa}» nu e format din numere întregi")
            continue
        h, a = club(get("Home"), get("HomeCountry")), club(get("Away"), get("AwayCountry"))
        for nm, cid in ((get("Home"), h), (get("Away"), a)):
            if cid is None:
                unknown.add(nm)
        if h is None or a is None:
            continue
        if h == a:
            errors.append(f"rândul {line}: gazda și oaspetele sunt același club ({get('Home')})")
            continue
        kick = None
        if get("Time"):
            try:
                hh, mm = (int(x) for x in get("Time").split(":")[:2])
                if not (0 <= hh < 24 and 0 <= mm < 60):
                    raise ValueError
                kick = d + pd.Timedelta(hours=hh, minutes=mm)
            except ValueError:
                errors.append(f"rândul {line}: ora «{get('Time')}» nu e HH:MM (rândul rămâne, fără oră)")
        stage = get("Stage")
        rec = dict(Date=d.normalize(), Competition=comp, Stage=stage, StageType=stage_type_for(stage), Home=get("Home"), Away=get("Away"),
                   HomeId=h, AwayId=a)
        if sh:
            played.append(dict(rec, FTHG=int(sh), FTAG=int(sa), Kickoff=kick))
        else:
            upcoming.append(dict(rec, Kickoff=kick if kick is not None else pd.NaT, Source="csv"))
    by_comp: dict[str, dict] = {}
    for comp in sorted({x["Competition"] for x in played + upcoming}):
        pl = [x["Date"] for x in played if x["Competition"] == comp]
        up = [x["Date"] for x in upcoming if x["Competition"] == comp]
        by_comp[comp] = dict(played=len(pl), upcoming=len(up), last_played=str(max(pl).date()) if pl else None,
                             next_date=str(min(up).date()) if up else None, last_date=str(max(pl + up).date()))
    rep = dict(rows=len(df), played=len(played), upcoming=len(upcoming), created=created, unknown_names=sorted(unknown),
               errors=errors[:30], n_errors=len(errors), by_competition=by_comp)
    return (make_match_rows(played) if played else pd.DataFrame()), pd.DataFrame(upcoming), rep


def datetime_strict(text: str):
    """AAAA-LL-ZZ și nimic altceva (fără ghicit zi/lună): ValueError dacă formatul nu e acesta."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(text)
    return pd.to_datetime(text, format="%Y-%m-%d")


def apply_euro_csv(matches: pd.DataFrame, registry: ec.ClubRegistry, euro_csv, upcoming: pd.DataFrame | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Citește CSV-ul european, adaugă rezultatele la `matches` (fără duplicate, prioritate au datele existente) și meciurile de jucat la
    `upcoming`. Întoarce (matches, upcoming, raport). Folosit și de `CupEngine.build`, și de `build_site(offline=True)`."""
    extra, upc, rep = parse_euro_csv(euro_csv, registry)
    added = 0
    if len(extra):
        matches, added = merge_matches(matches, extra)
    rep["added"] = added
    if len(upc):
        upcoming = upc if upcoming is None or len(upcoming) == 0 else pd.concat([upcoming, upc], ignore_index=True)
    return matches, (upcoming if upcoming is not None else pd.DataFrame()), rep


def merge_matches(base: pd.DataFrame, extra: pd.DataFrame, tolerance_days: int = 3) -> tuple[pd.DataFrame, int]:
    """Adaugă `extra` peste `base`, ELIMINÂND duplicatele (aceeași pereche gazdă-oaspete la ±tolerance_days).
    Prioritate au datele din `base` (openfootball). Întoarce (rezultat, nr. rânduri adăugate)."""
    if extra is None or len(extra) == 0:
        return base, 0
    seen: dict[tuple, list] = {}
    for r in base[base["Played"]].itertuples(index=False):
        seen.setdefault((r.HomeId, r.AwayId), []).append(r.Date)
    keep = []
    for i, r in enumerate(extra.itertuples(index=False)):
        dates = seen.get((r.HomeId, r.AwayId), [])
        if any(abs((r.Date - d).days) <= tolerance_days for d in dates):
            continue
        keep.append(i)
        seen.setdefault((r.HomeId, r.AwayId), []).append(r.Date)
    add = extra.iloc[keep]
    out = pd.concat([base, add], ignore_index=True) if len(add) else base
    return out, len(add)


# ---------------------------------------------------------------------------
# Etichete de încredere (din backtest-ul walk-forward: vezi cups_backtest_summary.json / README)
# ---------------------------------------------------------------------------
CONFIDENCE_LABELS = {
    # kind -> (etichete pentru încredere <.40, .40-.50, .50-.60, .60-.70, >=.70): cât din predicțiile din interval au fost corecte în backtest.
    # Cifrele vin din `calibration` din cups_backtest_summary.json (un test verifică că nu s-au desprins de ele).
    "cup": ("~41%", "~42%", "~58%", "~68%", "~82%"),        # Champions League, 1372 meciuri
    "league": ("~39%", "~43%", "~53%", "~62%", "~76%"),     # 5 campionate, 17.932 meciuri
    "euro2": ("~37%", "~42%", "~59%", "~68%", "~77%"),      # Europa + Conference League la un loc (1389 meciuri; separat sunt prea puține)
}
_CONF_WORDS = ("foarte nesigur", "nesigur", "moderat", "bun", "ridicat")
_CONF_EDGES = (0.40, 0.50, 0.60, 0.70)


def confidence_kind(competition: str | None) -> str:
    """Ce tabel de încredere se aplică unei competiții: `league` (campionate), `euro2` (EL/ECL) sau `cup` (CL și implicit)."""
    c = str(competition)
    return "league" if is_league(c) else ("euro2" if c in ("EL", "ECL") else "cup")


def confidence_label(conf: float, kind: str = "cup") -> str:
    """Cât de des au fost corecte, în backtest walk-forward, predicțiile cu încredere în acest interval, pentru tipul de competiție.
    Nu e o garanție, e ce s-a întâmplat în trecut."""
    tbl = CONFIDENCE_LABELS[kind]
    i = sum(conf >= e for e in _CONF_EDGES)
    if i == 0:
        return f"{_CONF_WORDS[0]} (în backtest {tbl[0]} din astfel de predicții au fost corecte)"
    return f"{_CONF_WORDS[i]} ({tbl[i]})"


# ---------------------------------------------------------------------------
# Motorul
# ---------------------------------------------------------------------------
class CupEngine:
    def __init__(self, matches: pd.DataFrame, registry: ec.ClubRegistry, report: dict | None = None,
                 today: pd.Timestamp | None = None) -> None:
        self.matches, self.registry = matches, registry
        self.report = report or {}
        self.today = pd.Timestamp(today or date.today()).normalize()
        self.feat, self.state = cm.build_feature_table(matches)
        self.predictor = cm.fit_predictor(self.feat, self.state, registry=registry)
        self.players = cp.PlayerModel(matches)
        self.absences: dict[str, set] = {}
        self.upcoming = pd.DataFrame()      # meciuri viitoare din football-data.org (dacă s-a dat cheia)
        dom = matches[matches["Played"] & matches["Competition"].str.startswith("LEAGUE_")]
        self.domestic_clubs = set(dom["HomeId"]) | set(dom["AwayId"])     # cluburi cu campionat în date (ancorează Elo-ul)

    # -- construire --------------------------------------------------------
    @classmethod
    def build(cls, first_season: int = 2011, fd_couk: bool = True, fdorg_key: str | None = None,
              results_csv=None, aliases_csv=None, refresh: bool = False, today=None, log=print,
              fdorg_competitions=tuple(k for k, m in COMPETITIONS.items() if m["fdorg"]), euro_csv=None) -> "CupEngine":
        report: dict = {}
        matches, reg = ec.load_matches(first_season=first_season, refresh_seasons=(ec.current_season_start(),) if refresh else ())
        report["openfootball_last_dates"] = {k: str(v.date()) for k, v in matches[matches["Played"]].groupby("Competition")["Date"].max().items()}
        report["bridge"] = bridge_team_mapping(reg)
        if aliases_csv:
            report["aliases"] = load_alias_csv(aliases_csv, reg)
        n_before = len(matches)
        if fd_couk:
            extra, rep = fetch_fd_couk_recent(reg)
            report["fd_couk"] = rep
            if len(extra):
                matches, added = merge_matches(matches, extra)
                report["fd_couk_added"] = added
        upcoming_parts: list[pd.DataFrame] = []
        pre_created: list = []
        if euro_csv is not None and fdorg_key:
            # clubul din CSV care nu e în openfootball (Viking, Sabah...) se creează ÎNAINTE de football-data.org, altfel meciurile lui de acolo
            # ar apărea ca «cluburi nerecunoscute» deși CSV-ul le acoperă; `created` rămâne în raport (se unește mai jos cu cel de la `apply_euro_csv`)
            try:
                pre_created = list(parse_euro_csv(euro_csv, reg)[2].get("created") or [])
            except Exception:
                pre_created = []                                                  # eroarea reală o raportează `apply_euro_csv` mai jos
        report["fdorg_key"] = bool(fdorg_key)            # fără cheie, football-data.org se sare (altfel tăcut: Champions League nu are altă sursă)
        if fdorg_key:
            report["fdorg"], report["fdorg_added"] = {}, 0
            for comp in fdorg_competitions:
                try:
                    extra, upc, rep = fetch_fdorg_competition(fdorg_key, comp, reg)
                    if len(upc):
                        upcoming_parts.append(upc)
                    added = 0
                    if len(extra):
                        matches, added = merge_matches(matches, extra)
                    rep["added"] = added
                    report["fdorg"][comp] = rep
                    report["fdorg_added"] += added
                except Exception as exc:
                    report["fdorg"][comp] = dict(error=f"{type(exc).__name__}: {exc}")
        upcoming = pd.concat(upcoming_parts, ignore_index=True) if upcoming_parts else pd.DataFrame()
        if results_csv is not None:
            extra, rep = parse_results_csv(results_csv, reg)
            report["results_csv"] = rep
            if len(extra):
                matches, added = merge_matches(matches, extra)
                report["results_csv_added"] = added
        if euro_csv is not None:
            matches, upcoming, rep = apply_euro_csv(matches, reg, euro_csv, upcoming)
            if pre_created:
                rep["created"] = pre_created + list(rep.get("created") or [])
            report["euro_csv"] = rep
        report["matches_added_total"] = len(matches) - n_before
        eng = cls(matches, reg, report=report, today=today)
        eng.upcoming = upcoming
        return eng

    # -- date / avertismente ----------------------------------------------
    def data_freshness(self) -> pd.DataFrame:
        played = self.matches[self.matches["Played"]]
        g = played.groupby("Competition")["Date"].max().reset_index()
        g["Zile_in_urma"] = (self.today - g["Date"]).dt.days
        return g.sort_values("Zile_in_urma").reset_index(drop=True)

    def club_choices(self, competition: str | None = None, since: str = "2022-07-01") -> list[tuple[str, str]]:
        """(etichetă, id) pentru lista de cluburi din interfață.
        * `CL` / `EL` / `ECL` / None: cluburile care au jucat în acea competiție de la `since` (implicit CL), apoi restul cu meciuri de la `since`.
        * un campionat (`LEAGUE_*`): cluburile sezonului curent (cel mai recent sezon din date; dacă are < 16 cluburi --
          sezon abia început -- se adaugă și cele din sezonul precedent) + cele din meciurile viitoare descărcate."""
        played = self.matches[self.matches["Played"]]
        if competition and is_league(competition):
            lg = played[played["Competition"] == competition]
            ids: set[str] = set()
            if len(lg):
                seasons = sorted(lg["Season"].unique())
                ids = set(lg[lg["Season"] == seasons[-1]][["HomeId", "AwayId"]].to_numpy().ravel())
                if len(ids) < 16 and len(seasons) > 1:
                    ids |= set(lg[lg["Season"] == seasons[-2]][["HomeId", "AwayId"]].to_numpy().ravel())
            if len(self.upcoming) and "Competition" in self.upcoming.columns:
                up = self.upcoming[self.upcoming["Competition"] == competition]
                ids |= {c for c in up[["HomeId", "AwayId"]].to_numpy().ravel() if isinstance(c, str)}
            return [(f"{self.name(c)} ({c.split(':')[0]})", c) for c in sorted(ids, key=self.name)]
        recent = played[played["Date"] >= pd.Timestamp(since)]
        cup_key = competition if competition in ("CL", "EL", "ECL") else "CL"      # cluburi din competiția aleasă mai întâi
        cl = set(recent[recent["Competition"] == cup_key][["HomeId", "AwayId"]].to_numpy().ravel())
        others = set(recent[["HomeId", "AwayId"]].to_numpy().ravel()) - cl
        out = [(f"{self.name(c)} ({c.split(':')[0]})", c) for c in sorted(cl, key=self.name)]
        out += [(f"{self.name(c)} ({c.split(':')[0]})", c) for c in sorted(others, key=self.name)]
        return out

    def infer_competition(self, home_id: str, away_id: str, stage: str | None = None) -> tuple[str | None, str]:
        """Competiția cea mai probabilă când omul nu a specificat-o: același club-țară (ex. două cluburi ENG) fără fază
        de cupă => campionatul țării; țări diferite => Champions League. Întoarce (cheie | None, explicație).
        `None` = n-o putem deduce (ex. două cluburi din Grecia: nu avem campionat evaluat pentru ele)."""
        ch, ca = home_id.split(":")[0], away_id.split(":")[0]
        if ch != ca:
            return "CL", "țări diferite -> Champions League (pentru Europa / Conference League scrie competiția pe rând)"
        key = f"LEAGUE_{ch}"
        cup_stage = bool(stage) and not str(stage).lower().startswith(("league", "matchday")) and cm.re_ko(str(stage))
        if cup_stage:
            return "CL", f"fază eliminatorie '{stage}' -> Champions League"
        if key in COMPETITIONS:
            return key, f"ambele cluburi din {ch} -> {COMPETITIONS[key]['label']}"
        return None, f"ambele cluburi din {ch}, dar campionatul {ch} nu e în cele 5 evaluate"

    def last_match_date(self, competition: str):
        """Data ultimului meci JUCAT din `competition` (sau None)."""
        d = self.matches[self.matches["Played"] & (self.matches["Competition"] == competition)]["Date"]
        return d.max() if len(d) else None

    def name(self, cid: str) -> str:
        return self.registry.display_name(cid)

    def resolve_name(self, text: str) -> tuple[str | None, list[str]]:
        """Nume scris de om -> id de club. Acceptă 'Real Madrid', 'Real Madrid (ESP)' (eticheta din listă) sau numele
        brut din surse. Dacă nu găsește, întoarce (None, sugestii) -- nu ghicește."""
        text = (text or "").strip()
        m = re.match(r"^(.*?)\s*\(([A-Z]{3})\)$", text)
        if m:
            cid = self.registry.find(m.group(1), m.group(2))
            if cid:
                return cid, []
            text = m.group(1)
        cid = self.registry.find(text)
        if cid:
            return cid, []
        by_name: dict[str, str] = {}
        for c in self.registry.all_ids():
            by_name.setdefault(self.name(c).lower(), c)
        low = text.lower()
        if low in by_name:
            return by_name[low], []
        sug = difflib.get_close_matches(low, list(by_name), n=4, cutoff=0.6) + [n for n in by_name if low and low in n][:4]
        sug = list(dict.fromkeys(sug))[:5]
        return None, [f"{self.name(by_name[x])} ({by_name[x].split(':')[0]})" for x in sug]

    def club_warnings(self, cid: str, when: pd.Timestamp) -> list[str]:
        w = []
        games = self.state.games.get(cid)
        if not games:
            return [f"{self.name(cid)}: niciun meci în date -> rating implicit, predicție foarte nesigură."]
        last = games[-1].date
        if (when - last).days > 45:
            w.append(f"{self.name(cid)}: ultimul meci cunoscut e din {last.date()} ({(when - last).days} zile) -> "
                     "forma și ratingul pot fi depășite; adaugă rezultatele recente.")
        if last >= when:
            w.append(f"{self.name(cid)}: datele conțin deja meciuri de la/după {when.date()} -> predicția NU mai e 'din trecut' (are scurgeri).")
        if self.state.n_matches.get(cid, 0) < 15:
            w.append(f"{self.name(cid)}: doar {self.state.n_matches.get(cid, 0)} meciuri în istoric -> rating nesigur.")
        return w

    # -- predicții ---------------------------------------------------------
    def predict(self, fixtures: pd.DataFrame, predictor=None, features: pd.DataFrame | None = None) -> pd.DataFrame:
        """`fixtures`: Date, HomeId, AwayId, [Competition], [Stage], [Leg1GD]. Fără `Competition` => CL (compatibil cu
        versiunea veche). Întoarce predicțiile + cote corecte + dublă șansă.
        `predictor` / `features`: doar pentru meciuri deja jucate (site-ul le predice «ca din trecut»): un model antrenat înainte de
        meci și feature-urile de la data meciului. Implicit: modelul final și starea curentă."""
        fx = fixtures.copy()
        fx["Date"] = pd.to_datetime(fx["Date"])
        out = (predictor or self.predictor).predict(fx, features=features)
        out.insert(1, "Home", [self.name(c) for c in out["HomeId"]])
        out.insert(3, "Away", [self.name(c) for c in out["AwayId"]])
        for col, src in (("FairOddsHome", "ProbHome"), ("FairOddsDraw", "ProbDraw"), ("FairOddsAway", "ProbAway")):
            out[col] = (1.0 / out[src]).round(2)
        out["P_1X"] = out["ProbHome"] + out["ProbDraw"]
        out["P_X2"] = out["ProbDraw"] + out["ProbAway"]
        out["P_12"] = out["ProbHome"] + out["ProbAway"]
        out["ConfidenceLabel"] = [confidence_label(c, confidence_kind(k)) for c, k in zip(out["Confidence"], out["Competition"])]
        if "Leg1GD" in fx.columns:
            out["Leg1GD"] = fx["Leg1GD"].to_numpy()
        return out

    def predict_one(self, home_id: str, away_id: str, when, stage: str = "League phase", leg1_gd: float | None = None,
                    competition: str | None = None) -> pd.Series:
        """Un meci. `competition=None` -> CL (comportamentul vechi); dă `LEAGUE_ENG` etc. pentru un campionat.
        Pentru campionate `stage`/`leg1_gd` sunt ignorate (nu există faze eliminatorii / tur-retur)."""
        comp = competition or "CL"
        if comp not in COMPETITIONS:
            raise ValueError(f"competiție necunoscută: {comp!r}; valide: {list(COMPETITIONS)}")
        if is_league(comp):
            stage_txt, leg1_gd = "Matchday", None
        else:
            stage_txt = "League, Matchday" if stage.lower().startswith("league") else stage
        row = dict(Date=pd.Timestamp(when), Competition=comp, HomeId=home_id, AwayId=away_id, Stage=stage_txt,
                   StageType="league" if is_league(comp) else stage_type_for(stage_txt),
                   Leg1GD=np.nan if leg1_gd is None else float(leg1_gd))
        return self.predict(pd.DataFrame([row])).iloc[0]

    # -- context pentru explicații ------------------------------------------
    def explain(self, pred_row: pd.Series) -> dict:
        when = pd.Timestamp(pred_row["Date"])
        h, a = pred_row["HomeId"], pred_row["AwayId"]
        out = dict(
            last5_home=cm.last_games_summary(self.state, h, before=when),
            last5_away=cm.last_games_summary(self.state, a, before=when),
            h2h=cm.h2h_summary(self.state, h, a, before=when),
            warnings=self.club_warnings(h, when) + self.club_warnings(a, when),
        )
        if not is_league(str(pred_row.get("Competition", "CL"))) and h not in self.domestic_clubs and a not in self.domestic_clubs:
            out["warnings"].insert(0, "Niciunul dintre cluburi nu are campionat în date -> ratingurile vin doar din puținele meciuri de cupă. "
                                      "În backtest, astfel de meciuri au fost prezise la nivelul întâmplării (31.7% corecte, n=60): nu te baza pe această predicție.")
        comp = str(pred_row.get("Competition", "CL"))
        if comp in ("CL", "EL", "ECL"):
            last_c = self.last_match_date(comp)
            label = COMPETITIONS[comp]["label"]
            if last_c is None:
                out["warnings"].insert(0, f"Nu am niciun meci {label} în date -> ratingurile vin doar din campionate și din celelalte competiții europene.")
            elif (when - last_c).days > 120:
                src = ("openfootball nu are {label} după 2024-25 și football-data.org nu o oferă gratuit: rezultatele recente se pot adăuga doar printr-un CSV propriu"
                       if comp != "CL" else "adaugă rezultatele recente (cheie football-data.org sau CSV propriu)").format(label=label)
                out["warnings"].insert(0, f"Ultimul meci {label} din date: {last_c.date()} ({(when - last_c).days} zile înainte de meci) -> meciurile europene mai noi lipsesc "
                                          f"din ratinguri ({src}).")
        out["names"] = {k: self.name(k) for k in {x["opp"] for x in out["last5_home"] + out["last5_away"]} | {h, a}}
        out["h2h"]["recent"] = [dict(r, home_name=self.name(r["home"])) for r in out["h2h"]["recent"]]
        out["players_home"], out["players_away"] = self.scorer_tables(pred_row)
        out["exotics"] = self.exotics(pred_row)
        last_p = {c: self.players.last_data_date(c) for c in (h, a)}
        out["players_note"] = {
            c: ("fără date despre marcatori pentru acest club" if d is None else f"marcatori cunoscuți până la {d.date()}")
            for c, d in last_p.items()}
        return out

    def score_matrix(self, pred_row: pd.Series) -> pd.DataFrame:
        """Matricea de scor (Poisson/Dixon-Coles) a meciului dintr-un rând de predicție: aceeași din care vin Peste/Sub și «ambele marchează»."""
        comp = str(pred_row.get("Competition", "CL"))
        stage = str(pred_row.get("Stage", "") or "")
        fx = dict(Date=pd.Timestamp(pred_row["Date"]), HomeId=pred_row["HomeId"], AwayId=pred_row["AwayId"], Competition=comp, Stage=stage,
                  StageType="league" if is_league(comp) else stage_type_for(stage))
        leg1 = pred_row.get("Leg1GD", np.nan)
        if not is_league(comp) and leg1 is not None and not pd.isna(leg1):
            fx["Leg1GD"] = float(leg1)
        return self.predictor.score_matrices(pd.DataFrame([fx]))[0]

    def exotics(self, pred_row: pd.Series) -> dict:
        """Evenimente neobișnuite pentru un meci: probabilitatea fiecăruia, distribuția numărului de goluri, cele mai probabile scoruri exacte."""
        m = self.score_matrix(pred_row)
        return dict(probs=cx.exotic_probs(m), total_dist=cx.total_distribution(m), top_scores=cx.top_scores(m, 5))

    def scorer_tables(self, pred_row: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Tabelele «cine ar putea marca» (gazde, oaspeți) pentru un rând de predicție, cu absențele introduse de tine scoase."""
        when = pd.Timestamp(pred_row["Date"])
        h, a = pred_row["HomeId"], pred_row["AwayId"]
        return (self.players.scorer_table(h, when, float(pred_row["ExpHomeGoals"]), absent=self.absences.get(h, ())),
                self.players.scorer_table(a, when, float(pred_row["ExpAwayGoals"]), absent=self.absences.get(a, ())))

    def set_absences(self, text: str) -> list[str]:
        """Text liniar: 'Club, Jucător' pe fiecare rând (ex. 'Arsenal, Bukayo SAKA'). Întoarce rândurile neînțelese."""
        self.absences = {}
        bad = []
        for line in (text or "").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in re.split(r"[;,]", line, maxsplit=1)]
            cid = self.resolve_name(parts[0])[0] if len(parts) == 2 else None
            if cid is None:
                bad.append(line)
                continue
            self.absences.setdefault(cid, set()).add(parts[1])
        return bad


def _fdorg_reason(error: str) -> str:
    """Eroarea brută (HTTPError, ConnectionError...) -> o explicație pe înțelesul omului. Cheia nu apare niciodată: stă în antet, nu în adresă."""
    e = str(error or "")
    m = re.search(r"\b(4\d\d|5\d\d)\b", e)
    code = int(m.group(1)) if m else None
    if code == 403:
        return "cheia e respinsă sau planul gratuit nu include competiția (HTTP 403)"
    if code == 401:
        return "cheia nu e recunoscută (HTTP 401): verifică dacă e copiată întreagă, fără spații"
    if code == 429:
        return "prea multe cereri (planul gratuit: 10 pe minut), reîncearcă peste un minut (HTTP 429)"
    if code == 404:
        return "competiția sau sezonul nu există la ei (HTTP 404)"
    if code and code >= 500:
        return f"serverul football-data.org nu răspunde (HTTP {code})"
    if re.search(r"Connection|Timeout|timed out|Max retries|Name or service|resolve", e, re.I):
        return "nu s-a putut ajunge la football-data.org (rețea / timp depășit)"
    return e[:140] or "eroare necunoscută"


def fdorg_status(report: dict | None) -> dict | None:
    """Pentru pagină: ce a făcut football-data.org la ultima construire. `None` = nu s-a încercat (motor offline / de test).
    {key: bool, comps: {cod: {ok, played, upcoming, unresolved[:8], n_unresolved | msg}}}"""
    if not report or "fdorg_key" not in report:
        return None
    comps = {}
    for c, r in (report.get("fdorg") or {}).items():
        if "error" in r:
            comps[c] = dict(ok=False, msg=_fdorg_reason(r["error"]))
        else:
            un = list(r.get("unresolved_names") or [])
            comps[c] = dict(ok=True, played=int(r.get("played", 0)), upcoming=int(r.get("upcoming", 0)), unresolved=un[:8], n_unresolved=len(un))
    return dict(key=bool(report["fdorg_key"]), comps=comps, cl_until=_cl_csv_until(report))


def _cl_csv_until(report: dict | None) -> str | None:
    """Ultima dată cu un meci de Champions League din CSV-ul european (ISO), dacă CSV-ul a fost citit: până atunci CL are program și fără cheie."""
    return (((report or {}).get("euro_csv") or {}).get("by_competition") or {}).get("CL", {}).get("last_date")


def fdorg_lines(report: dict | None) -> list[str]:
    """Rânduri de jurnal pentru build_site: ce a dat football-data.org, pe competiție (în Actions / Colab trebuie să se vadă, nu doar în raport)."""
    st = fdorg_status(report)
    if st is None:
        return []
    if not st["key"]:
        until = st.get("cl_until")
        cl = (f"Champions League vine doar din fișierul livrat europa_2026_27.csv (+ scoruri și ore de la ESPN), până pe {until}; eliminatoriile de după nu vor avea meciuri fără cheie"
              if until else "Champions League 2026-27 nu are altă sursă gratuită, deci NU va avea meciuri în pagină")
        return [f"football-data.org: FĂRĂ CHEIE (FOOTBALL_DATA_ORG_KEY lipsește sau e goală). {cl}. "
                "Cheie gratuită: https://www.football-data.org/client/register ; GitHub: Settings -> Secrets and variables -> Actions -> FOOTBALL_DATA_ORG_KEY."]
    out = []
    for c, r in st["comps"].items():
        label = COMPETITIONS.get(c, {}).get("label", c)
        if not r["ok"]:
            out.append(f"football-data.org {label}: EȘUAT, {r['msg']}")
        else:
            out.append(f"football-data.org {label}: {r['played']} jucate, {r['upcoming']} de jucat"
                       + (f"; {r['n_unresolved']} NUME NERECUNOSCUTE (meciurile lor sunt sărite): {', '.join(r['unresolved'])}" if r["n_unresolved"] else ""))
    return out


def summarize_report(report: dict) -> list[str]:
    """Raportul de construire -> rânduri citibile: ce s-a adăugat, ce a eșuat, ce nume NU s-au potrivit (acestea contează cel mai mult)."""
    out = []
    ol = report.get("openfootball_last_dates") or {}
    if ol:
        out.append("openfootball — ultimul meci pe competiție: " + ", ".join(f"{k} {v}" for k, v in sorted(ol.items())))
    br = report.get("bridge") or {}
    if br:
        out.append(f"nume din team_mapping legate de registru: {br.get('linked', 0)}"
                   + (f" (nelegate: {len(br['unlinked'])})" if br.get("unlinked") else ""))
    for c, v in (report.get("fd_couk") or {}).items():
        if "error" in v:
            out.append(f"football-data.co.uk {c}: EȘUAT — {v['error']}")
        else:
            out.append(f"football-data.co.uk {c}: {v['rows']} meciuri citite"
                       + (f"; CLUBURI NOI create (verifică dacă nu sunt nume alternative ale unor cluburi existente): {', '.join(v['new_clubs_created'])}"
                          if v.get("new_clubs_created") else ""))
    if "fd_couk_added" in report:
        out.append(f"→ din football-data.co.uk au intrat {report['fd_couk_added']} meciuri noi (restul erau deja în openfootball)")
    if report.get("fdorg_key") is False:
        until = _cl_csv_until(report)
        out.append("football-data.org: FĂRĂ CHEIE (FOOTBALL_DATA_ORG_KEY lipsește sau e goală) -> " + (
            f"Champions League vine doar din europa_2026_27.csv + ESPN, până pe {until}; eliminatoriile nu au sursă gratuită" if until
            else "Champions League nu are program și rezultate pentru 2026-27 (nicio altă sursă gratuită)"))
    fd = dict(report.get("fdorg") or {})
    if report.get("fdorg_cl"):                                  # raport în formatul vechi (doar CL)
        fd.setdefault("CL", report["fdorg_cl"])
    for comp, fo in fd.items():
        label = COMPETITIONS.get(comp, {}).get("label", comp)
        if "error" in fo:
            out.append(f"football-data.org ({label}): EȘUAT — {fo['error']}")
            continue
        out.append(f"football-data.org ({label}): {fo['played']} jucate, {fo['upcoming']} viitoare"
                   + (f"; sărite (fără scor la 90'): {fo['skipped_without_90min_score']}" if fo.get("skipped_without_90min_score") else "")
                   + (f"; noi în model: {fo['added']}" if "added" in fo else ""))
        if fo.get("unresolved_names"):
            out.append(f"   NUME NERECUNOSCUTE în {label} (meciurile lor lipsesc din model; adaugă-le în aliasuri): " + ", ".join(fo["unresolved_names"]))
    if "fdorg_added" in report:
        out.append(f"→ din football-data.org au intrat {report['fdorg_added']} meciuri noi")
    rc = report.get("results_csv")
    if rc:
        out.append(f"CSV propriu: {rc['rows']} rânduri folosite" + (f"; nume necunoscute: {', '.join(rc['unknown_names'])}" if rc.get("unknown_names") else ""))
    if "aliases" in report:
        out.append(f"aliasuri din CSV: {report['aliases']['added']} adăugate" + (f"; cluburi necunoscute: {', '.join(report['aliases']['unknown_clubs'])}" if report['aliases'].get("unknown_clubs") else ""))
    out.append(f"total meciuri adăugate peste openfootball: {report.get('matches_added_total', 0)}")
    return out


# ---------------------------------------------------------------------------
# Jurnal de predicții + evaluare pe rezultate reale (ca să vezi acuratețea REALĂ, nu doar backtest-ul meu)
# ---------------------------------------------------------------------------
LOG_COLUMNS = ["Created", "Date", "Competition", "HomeId", "AwayId", "Home", "Away", "Stage", "ProbHome", "ProbDraw", "ProbAway",
               "PredictedResult", "PredictedScore", "Confidence", "ProbOver2.5", "ActualScore", "ActualResult"]


def append_to_log(preds: pd.DataFrame, path: str) -> int:
    import os
    new = preds.copy()
    new["Created"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    new["ActualScore"], new["ActualResult"] = "", ""
    new["Date"] = pd.to_datetime(new["Date"]).dt.strftime("%Y-%m-%d")
    new = new[[c for c in LOG_COLUMNS if c in new.columns]]
    if os.path.exists(path):
        old = pd.read_csv(path, dtype=str)
        key = lambda d: d["Date"].astype(str) + "|" + d["HomeId"] + "|" + d["AwayId"]   # noqa: E731
        # o predicție nouă pentru același meci o înlocuiește pe cea veche (nu rămân dubluri)
        old = old[~key(old).isin(set(key(new)))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return len(new)


def resolve_log(path: str, matches: pd.DataFrame) -> dict:
    """Completează ActualScore/ActualResult din `matches` și calculează acuratețea pe ce s-a jucat."""
    log = pd.read_csv(path, dtype=str).fillna("")
    played = matches[matches["Played"]]
    idx = {(r.HomeId, r.AwayId): [] for r in played.itertuples(index=False)}
    for r in played.itertuples(index=False):
        idx[(r.HomeId, r.AwayId)].append((r.Date, int(r.FTHG), int(r.FTAG)))
    for i, r in log.iterrows():
        if r["ActualResult"]:
            continue
        d = pd.Timestamp(r["Date"])
        for dd, hg, ag in idx.get((r["HomeId"], r["AwayId"]), []):
            if abs((dd - d).days) <= 1:
                log.loc[i, "ActualScore"] = f"{hg}-{ag}"
                log.loc[i, "ActualResult"] = "H" if hg > ag else ("A" if hg < ag else "D")
    log.to_csv(path, index=False)
    done = log[log["ActualResult"] != ""]
    if done.empty:
        return dict(resolved=0, pending=len(log))
    p = done[["ProbHome", "ProbDraw", "ProbAway"]].astype(float).to_numpy()
    y = done["ActualResult"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    acc = float((done["PredictedResult"] == done["ActualResult"]).mean())
    ll = float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean())
    # jurnalele vechi nu au coloana `Competition` (erau doar CL): rândurile fără ea contează ca CL
    comp_col = done["Competition"].replace("", "CL") if "Competition" in done.columns else pd.Series("CL", index=done.index)
    by_comp = {k: dict(n=int(len(g)), accuracy=float((g["PredictedResult"] == g["ActualResult"]).mean()))
               for k, g in done.groupby(comp_col)}
    return dict(resolved=int(len(done)), pending=int(len(log) - len(done)), accuracy=acc, log_loss=ll,
                exact_score_hits=float((done["PredictedScore"] == done["ActualScore"]).mean()), by_competition=by_comp)
