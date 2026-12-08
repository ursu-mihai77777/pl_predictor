"""
odds_data.py -- cotele casei ca etalon și ca informație: citire, probabilități FĂRĂ marjă, legare de cluburile din registru.

Sursa implicită = un set public care adună fișierele football-data.co.uk (cote Bet365 1X2 și Peste/Sub 2.5 pentru cele 5 campionate,
din 2000 până în septembrie 2026), https://github.com/xgabora/Club-Football-Match-Data-2000-2025 (Matches.csv). E o copie făcută de altcineva a
unor date pe care ei le iau de la football-data.co.uk: o descărcăm la rulare (nu o livrăm), iar dacă dispare sau își schimbă coloanele,
`load_matches_odds` spune ce lipsește. Cotele din fișier sunt cele Bet365 de dinainte de meci; nu pretind că sunt cotele de închidere.

Ce NU face: nu dă cote pentru Champions / Europa / Conference League (nu am o sursă gratuită verificată pentru ele) și nu dă cote pentru meciurile
viitoare (setul se oprește la data lui de actualizare). Pentru sezonul curent și meciurile din următoarele zile: `fetch_current_odds` citește direct
fișierele football-data.co.uk (mmz4281/<sezon>/<div>.csv și fixtures.csv). Din sandbox-ul în care am scris codul football-data.co.uk nu era accesibil:
parserul e testat pe date sintetice în formatul lor cunoscut, NU pe fișierele reale; dacă ceva nu se potrivește, pagina merge fără cote și spune de ce.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

MATCHES_URL = "https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/Matches.csv"
DIV_TO_COUNTRY = {"E0": "ENG", "SP1": "ESP", "I1": "ITA", "D1": "GER", "F1": "FRA"}
COUNTRY_TO_COMP = {"ENG": "LEAGUE_ENG", "ESP": "LEAGUE_ESP", "ITA": "LEAGUE_ITA", "GER": "LEAGUE_GER", "FRA": "LEAGUE_FRA"}
NEED_COLS = ["Division", "MatchDate", "HomeTeam", "AwayTeam", "OddHome", "OddDraw", "OddAway"]
STAT_COLS = ["HomeShots", "AwayShots", "HomeTarget", "AwayTarget", "HomeFouls", "AwayFouls", "HomeCorners", "AwayCorners", "HomeYellow", "AwayYellow", "HomeRed", "AwayRed"]
# numele coloanelor de statistici din fișierele football-data.co.uk -> numele din Matches.csv (cele de mai sus)
FD_STAT_RENAME = {"HS": "HomeShots", "AS": "AwayShots", "HST": "HomeTarget", "AST": "AwayTarget", "HF": "HomeFouls", "AF": "AwayFouls",
                  "HC": "HomeCorners", "AC": "AwayCorners", "HY": "HomeYellow", "AY": "AwayYellow", "HR": "HomeRed", "AR": "AwayRed"}
OPT_COLS = ["Over25", "Under25", "FTHome", "FTAway"] + STAT_COLS

# Prescurtări din fișierele football-data care nu seamănă cu numele din registru. Se leagă doar clubul care EXISTĂ în registru;
# restul (cluburi care n-au jucat în campionate după 2011) rămân nelegate și sunt raportate, nu ghicite.
FD_ALIASES = {
    "ENG": {"Bolton": "bolton wanderers", "Blackburn": "blackburn rovers", "Stoke": "stoke city", "Wigan": "wigan athletic", "Swansea": "swansea city",
            "QPR": "queens park rangers", "Nottm Forest": "nottingham forest", "Cardiff": "cardiff city", "Huddersfield": "huddersfield town",
            "Man City": "manchester city", "Man United": "manchester united", "Newcastle": "newcastle united", "Tottenham": "tottenham hotspur",
            "West Ham": "west ham united", "West Brom": "west bromwich albion", "Wolves": "wolverhampton wanderers", "Leicester": "leicester city",
            "Brighton": "brighton and hove albion", "Hull": "hull city", "Norwich": "norwich city", "Leeds": "leeds united", "Ipswich": "ipswich town",
            "Sheffield United": "sheffield united", "Luton": "luton town", "Coventry": "coventry city"},
    "GER": {"MGladbach": "borussia monchengladbach", "Hamburg": "hamburger", "Greuther Furth": "spvgg greuther furth", "Dortmund": "borussia dortmund",
            "Bayern Munich": "bayern munchen", "Leverkusen": "bayer leverkusen", "Ein Frankfurt": "eintracht frankfurt", "FC Koln": "koln",
            "Fortuna Dusseldorf": "fortuna dusseldorf", "Nurnberg": "nurnberg", "Hannover": "hannover", "Hertha": "hertha", "Stuttgart": "stuttgart",
            "Schalke 04": "schalke", "Werder Bremen": "werder bremen", "St Pauli": "saint pauli", "Holstein Kiel": "holstein kiel",
            "Braunschweig": "eintracht braunschweig", "Bielefeld": "arminia bielefeld", "Leipzig": "rb leipzig", "Mainz": "mainz", "Freiburg": "freiburg"},
    "ESP": {"La Coruna": "deportivo coruna", "Santander": "real racing santander", "Zaragoza": "real zaragoza", "Sp Gijon": "sporting gijon",
            "Ath Bilbao": "athletic", "Ath Madrid": "atletico madrid", "Sociedad": "real sociedad", "Betis": "real betis", "Vallecano": "rayo vallecano",
            "Valladolid": "real valladolid", "Oviedo": "real oviedo", "Alaves": "alaves", "Celta": "celta", "Espanol": "espanyol"},
    "FRA": {"Caen": "sm caen", "Nancy": "nancy lorraine", "Guingamp": "ea guingamp", "Dijon": "dijon fco", "Nimes": "nimes olympique", "Ajaccio GFCO": "gazelec ajaccio",
            "Bordeaux": "girondins bordeaux", "Montpellier": "montpellier hsc", "Paris SG": "paris saint germain", "St Etienne": "saint etienne",
            "Troyes": "estac troyes", "Reims": "stade reims", "Rennes": "stade rennais", "Brest": "stade brestois", "Angers": "angers sco",
            "Clermont": "clermont foot", "Le Havre": "havre", "Evian Thonon Gaillard": "evian thonon gaillard", "Ajaccio": "ajaccio"},
    "ITA": {"Chievo": "chievo verona", "Spal": "spal ferrara", "Pescara": "delfino pescara", "Verona": "hellas verona"},
}


def link_aliases(registry) -> dict:
    """Adaugă în registru prescurtările din `FD_ALIASES` pentru cluburile care există. Întoarce {linked, skipped (cluburi absente din registru)}."""
    have = set(registry.all_ids())
    linked, skipped = 0, []
    for country, table in FD_ALIASES.items():
        for raw, slug in table.items():
            cid = f"{country}:{slug}"
            if cid in have:
                registry.add_alias(raw, cid)
                linked += 1
            else:
                skipped.append(f"{country}:{raw}")
    return dict(linked=linked, skipped=sorted(skipped))


# ---------------------------------------------------------------------------
# cote -> probabilități fără marjă
# ---------------------------------------------------------------------------
def _shin_row(q: np.ndarray) -> np.ndarray:
    """Metoda lui Shin (1993) pentru un rând de 1/cotă `q` (suma > 1): găsește z ∈ [0, 1) — «partea de pariori informați» din model — astfel încât
    p_i = (√(z² + 4(1−z)·q_i²/S) − z) / (2(1−z)) să însumeze 1 (S = suma lui q). Ca și «power», scade mai mult probabilitățile mici decât cele mari."""
    S = float(q.sum())
    if S <= 1.0:
        return q / S

    def total(z: float) -> float:
        return float(((np.sqrt(z * z + 4.0 * (1.0 - z) * q * q / S) - z) / (2.0 * (1.0 - z))).sum())
    lo, hi = 0.0, 0.999                        # total(0) = √(Σq²/S)·… ≥ 1 când S > 1; total scade cu z
    if total(lo) <= 1.0:
        return q / S
    for _ in range(100):
        mid = (lo + hi) / 2
        if total(mid) > 1.0:
            lo = mid
        else:
            hi = mid
    z = (lo + hi) / 2
    p = (np.sqrt(z * z + 4.0 * (1.0 - z) * q * q / S) - z) / (2.0 * (1.0 - z))
    return p / p.sum()


def devig(odds, method: str = "proportional") -> np.ndarray:
    """Cote zecimale (n, k) -> probabilități (n, k) care însumează 1, cu marja casei scoasă.
    * `proportional`: 1/cotă împărțit la suma lor (marja se împarte proporțional).
    * `power`: 1/cotă ridicat la k ≥ 1 astfel ca suma să fie 1 — scade mai mult probabilitățile mici (favorite–outsider bias).
    * `shin`: metoda lui Shin (vezi `_shin_row`)."""
    o = np.asarray(odds, dtype=float)
    if o.ndim == 1:
        o = o[None, :]
    if np.any(~np.isfinite(o)) or np.any(o <= 1.0):
        raise ValueError("cote invalide (trebuie să fie zecimale, > 1)")
    q = 1.0 / o
    if method == "proportional":
        return q / q.sum(axis=1, keepdims=True)
    if method == "shin":
        return np.vstack([_shin_row(r) for r in q])
    if method == "power":
        out = np.empty_like(q)
        for i, r in enumerate(q):
            if r.sum() <= 1.0:                      # fără marjă (sau negativă): nimic de scos
                out[i] = r / r.sum()
                continue
            lo, hi = 1.0, 30.0
            for _ in range(80):
                mid = (lo + hi) / 2
                if (r ** mid).sum() > 1.0:
                    lo = mid
                else:
                    hi = mid
            p = r ** ((lo + hi) / 2)
            out[i] = p / p.sum()
        return out
    raise ValueError(f"metodă necunoscută: {method}")


def overround(odds) -> np.ndarray:
    """Marja casei: suma 1/cotă minus 1 (de obicei 2–8% la 1X2)."""
    o = np.asarray(odds, dtype=float)
    if o.ndim == 1:
        o = o[None, :]
    return (1.0 / o).sum(axis=1) - 1.0


# ---------------------------------------------------------------------------
# citire și legare de cluburi
# ---------------------------------------------------------------------------
def fetch_matches_odds(cache_dir, url: str = MATCHES_URL, refresh: bool = False, timeout: int = 180) -> Path:
    """Descarcă (o singură dată, apoi din cache) fișierul cu cote. Ridică eroare clară dacă sursa nu răspunde."""
    import requests
    path = Path(cache_dir) / "odds" / "Matches.csv"
    if path.exists() and not refresh:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=timeout)
    if r.status_code != 200 or len(r.content) < 1_000_000:
        raise RuntimeError(f"nu pot descărca fișierul cu cote ({r.status_code}, {len(r.content)} octeți) de la {url}")
    path.write_bytes(r.content)
    return path


def load_matches_odds(source, registry) -> tuple[pd.DataFrame, dict]:
    """Cotele celor 5 campionate, cu cluburile legate de registru. `source` = calea unui CSV sau un DataFrame cu coloanele fișierului. Întoarce (tabel, raport).
    Coloane: Date, Competition, HomeId, AwayId, oh, od, oa (Bet365 1X2), o_over, o_under (Peste/Sub 2.5, pot lipsi), mh, md, ma (probabilități fără marjă,
    metoda proporțională), mo (Peste 2.5 fără marjă), margin (marja 1X2)."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        head = pd.read_csv(source, nrows=0)
        missing = [c for c in NEED_COLS if c not in head.columns]
        if missing:
            raise ValueError(f"fișierul cu cote nu are coloanele {missing}; are: {list(head.columns)[:14]}")
        raw = pd.read_csv(source, usecols=[c for c in NEED_COLS + OPT_COLS if c in head.columns])
    missing = [c for c in NEED_COLS if c not in raw.columns]
    if missing:
        raise ValueError(f"fișierul cu cote nu are coloanele {missing}")
    raw = raw[raw["Division"].isin(DIV_TO_COUNTRY)].copy()
    raw["Date"] = pd.to_datetime(raw["MatchDate"], errors="coerce")
    n_raw = len(raw)
    raw = raw.dropna(subset=["Date", "OddHome", "OddDraw", "OddAway"])
    raw = raw[(raw[["OddHome", "OddDraw", "OddAway"]] > 1.0).all(axis=1)]
    country = raw["Division"].map(DIV_TO_COUNTRY)
    hid = [registry.find(str(n), c) for n, c in zip(raw["HomeTeam"], country)]
    aid = [registry.find(str(n), c) for n, c in zip(raw["AwayTeam"], country)]
    miss: dict[str, int] = {}
    for n, c, i in list(zip(raw["HomeTeam"], country, hid)) + list(zip(raw["AwayTeam"], country, aid)):
        if i is None:
            k = f"{c}:{n}"
            miss[k] = miss.get(k, 0) + 1
    out = pd.DataFrame(dict(Date=raw["Date"].to_numpy(), Competition=country.map(COUNTRY_TO_COMP).to_numpy(), HomeId=hid, AwayId=aid,
                            oh=raw["OddHome"].to_numpy(float), od=raw["OddDraw"].to_numpy(float), oa=raw["OddAway"].to_numpy(float)))
    out["o_over"] = raw["Over25"].to_numpy(float) if "Over25" in raw else np.nan
    out["o_under"] = raw["Under25"].to_numpy(float) if "Under25" in raw else np.nan
    for c in ("FTHome", "FTAway") + tuple(STAT_COLS):                    # rezultat și statistici de meci (pentru `stats_markets`); lipsă = NaN
        out[c] = pd.to_numeric(raw[c], errors="coerce").to_numpy(float) if c in raw else np.nan
    keep = out["HomeId"].notna() & out["AwayId"].notna()
    out = out[keep].reset_index(drop=True)
    P = devig(out[["oh", "od", "oa"]].to_numpy(), "proportional")
    out["mh"], out["md"], out["ma"] = P[:, 0], P[:, 1], P[:, 2]
    out["margin"] = overround(out[["oh", "od", "oa"]].to_numpy())
    has_ou = (out["o_over"] > 1.0) & (out["o_under"] > 1.0)
    out["mo"] = np.nan
    if has_ou.any():
        out.loc[has_ou, "mo"] = devig(out.loc[has_ou, ["o_over", "o_under"]].to_numpy(), "proportional")[:, 0]
    out = out.drop_duplicates(subset=["Date", "HomeId", "AwayId"]).reset_index(drop=True)
    rep = dict(rows_raw=int(n_raw), rows_linked=int(len(out)), unlinked_names=dict(sorted(miss.items(), key=lambda x: -x[1])[:40]),
               first=str(out["Date"].min().date()) if len(out) else None, last=str(out["Date"].max().date()) if len(out) else None)
    return out, rep


def attach(frame: pd.DataFrame, odds: pd.DataFrame, tol_days: int = 1) -> pd.DataFrame:
    """Leagă cotele de un tabel cu (Date, HomeId, AwayId) (ex. predicțiile modelului). Data poate diferi cu până la `tol_days` zile între surse.
    NU se pierde niciun rând din `frame`: fără cote în toleranță, coloanele de piață rămân NaN (și meciul e numărat ca «fără cote»). Ordinea rămâne cea din `frame`."""
    o = odds.drop(columns=["Competition"], errors="ignore").rename(columns={"Date": "OddsDate"})
    f = frame.reset_index(drop=True).assign(_i=np.arange(len(frame)))
    m = f.merge(o, on=["HomeId", "AwayId"], how="left")
    gap = (m["Date"] - m["OddsDate"]).abs()
    m["_ok"] = (gap <= pd.Timedelta(days=tol_days)).fillna(False)
    m["_gap"] = gap.where(m["_ok"], pd.Timedelta(days=100000))
    m = m.sort_values(["_i", "_gap"], kind="stable").drop_duplicates("_i")
    cols = [c for c in o.columns if c not in ("HomeId", "AwayId", "OddsDate")]
    m.loc[~m["_ok"], cols] = np.nan
    return m.sort_values("_i").drop(columns=["_i", "_gap", "_ok", "OddsDate"]).reset_index(drop=True)


FD_BASE = "https://www.football-data.co.uk"


def season_code(today) -> str:
    """Codul sezonului în adresele football-data (sezonul 2026-27 -> «2627»; sezonul începe în iulie)."""
    t = pd.Timestamp(today)
    y = t.year if t.month >= 7 else t.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _parse_dates(col: pd.Series) -> pd.Series:
    """Zi/lună/an, cu an de 2 sau 4 cifre (fișierele vechi au aa, cele noi aaaa); formatele amestecate într-o coloană nu devin NaT."""
    try:
        return pd.to_datetime(col, dayfirst=True, format="mixed", errors="coerce")
    except (TypeError, ValueError):                       # pandas < 2.0 nu știe format="mixed"
        return pd.to_datetime(col, dayfirst=True, errors="coerce")


def parse_fd_csv(text: str, registry) -> tuple[pd.DataFrame, dict]:
    """Un CSV football-data (fișierul unui campionat dintr-un sezon SAU fixtures.csv) cu cote Bet365 -> același format ca `load_matches_odds`.
    Coloane cerute: Div, Date (zz/ll/aaaa), HomeTeam, AwayTeam, B365H, B365D, B365A; opționale: B365>2.5, B365<2.5. Dacă lipsesc cele cerute,
    ridică eroare clară în loc să ghicească."""
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    need = ["Div", "Date", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"fișier football-data fără coloanele {miss}; are: {list(df.columns)[:14]}")
    ren = {"Div": "Division", "Date": "MatchDate", "B365H": "OddHome", "B365D": "OddDraw", "B365A": "OddAway", "B365>2.5": "Over25", "B365<2.5": "Under25"}
    ren.update({k: v for k, v in FD_STAT_RENAME.items() if k in df.columns})
    ren.update({"FTHG": "FTHome", "FTAG": "FTAway"})
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    df["MatchDate"] = _parse_dates(df["MatchDate"]).dt.strftime("%Y-%m-%d")
    return load_matches_odds(df, registry)


parse_fixtures_odds = parse_fd_csv        # numele vechi


def fetch_current_odds(registry, today, timeout: int = 30, get=None) -> tuple[pd.DataFrame | None, dict]:
    """Cotele sezonului curent (cele 5 campionate) + meciurile următoare (fixtures.csv), direct de la football-data.co.uk.
    Fiecare fișier se încearcă separat; ce nu merge e raportat, nu ascuns. Întoarce (tabel sau None, raport {files: {nume: 'ok N rânduri' | 'eroare ...'}}).
    `get` = funcția de descărcare (implicit requests.get; injectabilă pentru teste)."""
    if get is None:
        import requests
        get = requests.get
    code = season_code(today)
    files = [(f"{div}", f"{FD_BASE}/mmz4281/{code}/{div}.csv") for div in DIV_TO_COUNTRY] + [("fixtures", f"{FD_BASE}/fixtures.csv")]
    frames, rep = [], dict(season=code, files={})
    for name, url in files:
        try:
            r = get(url, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            text = r.content.decode("utf-8-sig", errors="replace")
            t, _ = parse_fd_csv(text, registry)
            frames.append(t)
            rep["files"][name] = f"ok {len(t)} rânduri"
        except Exception as ex:                       # un fișier lipsă/schimbat nu oprește restul
            rep["files"][name] = f"eroare {type(ex).__name__}: {str(ex)[:120]}"
    if not frames:
        return None, rep
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["Date", "HomeId", "AwayId"], keep="first").reset_index(drop=True)
    rep["rows"] = int(len(out))
    return out, rep


# ---------------------------------------------------------------------------
# cote pe meciurile din pagină + jurnal de cote (pentru comparația «real» cu piața)
# ---------------------------------------------------------------------------
def match_odds(matches: list[dict], odds: pd.DataFrame | None, method: str = "proportional", tol_days: int = 1) -> dict[str, dict]:
    """Pentru fiecare meci din pagină (cu `id` = «dată|competiție|gazdă|oaspete») caută cotele (data poate diferi cu ≤ `tol_days`).
    Întoarce {id: {o:[1,X,2], p:[1,X,2 fără marjă], m: marja, ou:[Peste,Sub]|None, po: Peste 2.5 fără marjă|None, src}}. Meciurile fără cote lipsesc din dict."""
    if odds is None or not len(odds):
        return {}
    idx: dict[tuple, list] = {}
    for r in odds.itertuples(index=False):
        idx.setdefault((r.HomeId, r.AwayId), []).append(r)
    out: dict[str, dict] = {}
    for m in matches:
        parts = m["id"].split("|")
        if len(parts) < 4:
            continue
        d = pd.Timestamp(m["date"])
        best = None
        for r in idx.get((parts[2], parts[3]), []):
            gap = abs((pd.Timestamp(r.Date) - d).days)
            if r.Competition != parts[1]:                  # cotele sunt de campionat: același cuplu într-o cupă nu primește cotele campionatului
                continue
            if gap <= tol_days and (best is None or gap < best[0]):
                best = (gap, r)
        if best is None:
            continue
        r = best[1]
        o = [float(r.oh), float(r.od), float(r.oa)]
        item = dict(o=o, p=[float(x) for x in devig(o, method)[0]], m=float(overround(o)[0]), ou=None, po=None, src="Bet365")
        if pd.notna(r.o_over) and pd.notna(r.o_under) and r.o_over > 1.0 and r.o_under > 1.0:
            item["ou"] = [float(r.o_over), float(r.o_under)]
            item["po"] = float(devig(item["ou"], method)[0][0])
        out[m["id"]] = item
    return out


ODDS_LOG_COLUMNS = ["mid", "made_at", "oh", "od", "oa", "o_over", "o_under"]


API_LOG_NAME = "odds_log_api.csv"


def api_log_path(path) -> Path:
    """Fișierul-soră în care stau cotele de la The Odds API. NU se salvează în depozitul public (termenii The Odds API interzic redistribuirea
    cotelor ca fișier descărcabil): trece de la o rulare la alta prin cache-ul GitHub Actions, ca `odds_api_cache.json`."""
    return Path(path).with_name(API_LOG_NAME)


def _read_odds_log_file(p: Path) -> pd.DataFrame:
    if not p.exists() or p.stat().st_size == 0:
        return pd.DataFrame(columns=ODDS_LOG_COLUMNS)
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    for c in ODDS_LOG_COLUMNS:
        if c not in df.columns:
            df[c] = ""
    for c in ("oh", "od", "oa", "o_over", "o_under"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[ODDS_LOG_COLUMNS]


def load_odds_log(path) -> pd.DataFrame:
    """Jurnalul de cote: fișierul dat + fișierul-soră cu cotele The Odds API (dacă există), în ordinea scrierii pe fiecare."""
    a, b = _read_odds_log_file(Path(path)), _read_odds_log_file(api_log_path(path))
    if b.empty:
        return a
    return pd.concat([x for x in (a, b) if not x.empty], ignore_index=True)


def update_odds_log(path, matches: list[dict], now) -> dict:
    """Adaugă (append-only) cotele meciurilor NEjucate, doar înainte de meci (aceeași regulă anti-scurgere ca registrul de predicții) și doar dacă
    s-au schimbat față de ultimul rând al meciului. Cotele The Odds API se scriu în fișierul-soră `odds_log_api.csv` (nu în depozitul public).
    Întoarce {new, unchanged, too_late}."""
    import cups_history as ch
    now = pd.Timestamp(now)
    log = load_odds_log(path)
    last: dict[str, pd.Series] = {}
    for r in log.sort_values("made_at").itertuples(index=False):
        last[r.mid] = r
    rows, rep = [], dict(new=0, unchanged=0, too_late=0)
    for m in matches:
        k = m.get("mkt")
        if not k or m.get("res") or m.get("missing_result"):
            continue
        if not ch.is_prematch(now, m["date"], m.get("t")):
            rep["too_late"] += 1
            continue
        ou = k.get("ou") or [np.nan, np.nan]
        row = dict(mid=m["id"], made_at=now.strftime("%Y-%m-%dT%H:%M"), oh=k["o"][0], od=k["o"][1], oa=k["o"][2], o_over=ou[0], o_under=ou[1])
        row["_api"] = str(k.get("src") or "").startswith("The Odds API")             # cotele The Odds API merg în fișierul-soră (nu în depozitul public)
        prev = last.get(m["id"])
        if prev is not None and all(abs(float(getattr(prev, c)) - float(row[c])) < 1e-9 or (pd.isna(getattr(prev, c)) and pd.isna(row[c])) for c in ("oh", "od", "oa", "o_over", "o_under")):
            rep["unchanged"] += 1
            continue
        rows.append(row)
        rep["new"] += 1
    for api, p in ((False, Path(path)), (True, api_log_path(path))):
        part = [r for r in rows if r["_api"] == api]
        if part:
            p.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(part)[ODDS_LOG_COLUMNS].to_csv(p, mode="a", header=not (p.exists() and p.stat().st_size > 0), index=False)
    return rep
