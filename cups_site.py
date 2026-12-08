"""
cups_site.py -- datele pentru site: TOATE meciurile dintr-un interval de zile (Champions/Europa/Conference League + cele 5 campionate),
fiecare cu același rezumat ca fișa de meci din interfață (probabilități, scor, goluri, marcatori, pronostic, evenimente neobișnuite,
ultimele 5, H2H) + rezultatul real și «a ieșit / nu a ieșit» pentru meciurile deja jucate.

Reguli de onestitate (testate în _test_cups_site.py):
  * Un meci DEJA JUCAT e prezis «ca din trecut»: feature-urile sunt cele de la data meciului (din tabelul walk-forward, fără rezultatele de
    după el) și modelul e antrenat doar pe meciurile dinaintea ferestrei afișate. Nu poți vedea o «predicție» care a văzut rezultatul.
  * Un meci VIITOR e prezis cu modelul final și starea curentă; dacă datele se opresc cu zile/săptămâni înaintea meciului, site-ul o spune.
  * Orice cifră de acuratețe de pe site vine din meciurile jucate din fereastră (calculate în pagină) sau din cups_backtest_summary.json.

Funcții fără rețea și fără interfață: `build_payload(engine, today, days_back, days_ahead)` -> dict JSON-serializabil; `to_json_text` îl
face sigur pentru a fi pus într-un <script>.
"""
from __future__ import annotations

import bisect
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import cups_bets as cb
import cups_combos as ccm
import cups_exotics as cx
import cups_history as ch
import cups_inference as ci
import cups_model as cm
import cups_picks as cpk
import market_base as mb
import odds_api as oa
import availability as avm
import odds_benchmark as ob
import odds_data as od
import stats_site as ss
import simulate as sm

_HERE = Path(__file__).resolve().parent
SITE_COMPETITIONS = list(ci.COMPETITIONS)
SHORT = {"CL": "CL", "EL": "EL", "ECL": "ECL", "LEAGUE_ENG": "PL", "LEAGUE_ESP": "LL", "LEAGUE_ITA": "SA", "LEAGUE_GER": "BL", "LEAGUE_FRA": "L1"}
MIN_TRAIN_ROWS = 200                 # sub atât nu antrenez un model «de trecut»: meciurile jucate rămân fără predicție
SOURCE_PRIORITY = {"csv": 0, "football-data.org": 1, "date": 2}     # la același meci din două surse rămâne cea mai actuală (CSV-ul tău > football-data.org > openfootball)
GAP_WARN_DAYS = {"league": 10, "cup": 21}      # peste atâtea zile între ultimul rezultat din date și meci -> avertisment
FRESH_LEVELS = {"league": (10, 21), "cup": (21, 60), "euro2": (21, 60)}    # (ok până la, avertisment până la) zile în urma lui `today`


def load_summary(path=None) -> dict | None:
    p = Path(path) if path else _HERE / "cups_backtest_summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Programul de meciuri
# ---------------------------------------------------------------------------
def collect_schedule(engine: ci.CupEngine, start, end) -> tuple[pd.DataFrame, dict]:
    """Meciurile din [start, end]: jucate și programate din date + meciurile viitoare din football-data.org (`engine.upcoming`).
    Duplicatele (același meci din două surse, ±5 zile) se elimină: un rezultat câștigă peste un program, football-data.org (data
    mai actuală) peste openfootball."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    M = engine.matches
    cols = ["Date", "Kickoff", "Competition", "Stage", "StageType", "HomeId", "AwayId", "Played", "FTHG", "FTAG"]
    sel = M[(M["Date"] >= start) & (M["Date"] <= end) & M["Competition"].isin(SITE_COMPETITIONS)]
    for flag in ("Cancelled", "Awarded"):
        if flag in sel.columns:
            sel = sel[~sel[flag].fillna(False).astype(bool)]
    base = sel[cols].copy()
    base["Source"] = "date"
    parts = [base]
    up = getattr(engine, "upcoming", None)
    if up is not None and len(up):
        u = up[(up["Date"] >= start) & (up["Date"] <= end) & up["Competition"].isin(SITE_COMPETITIONS)].copy()
        if len(u):
            u["Kickoff"] = pd.to_datetime(u["Kickoff"], errors="coerce") if "Kickoff" in u.columns else pd.NaT       # CSV-ul european are oră; football-data.org nu
            u["Source"] = u["Source"].fillna("football-data.org") if "Source" in u.columns else "football-data.org"
            u["Played"], u["FTHG"], u["FTAG"] = False, np.nan, np.nan
            if "StageType" not in u.columns:
                u["StageType"] = "league"
            parts.append(u[cols + ["Source"]])
    allm = pd.concat(parts, ignore_index=True)
    rep = dict(rows=int(len(allm)), unresolved=0, duplicates=0)
    ok = allm["HomeId"].notna() & allm["AwayId"].notna() & (allm["HomeId"] != allm["AwayId"])
    rep["unresolved"] = int((~ok).sum())
    allm = allm[ok].copy()
    allm["Played"] = allm["Played"].fillna(False).astype(bool)
    allm = allm.sort_values(["Date", "Kickoff"], kind="stable").reset_index(drop=True)
    drop = set()
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in allm.iterrows():
        groups[(r["Competition"], r["HomeId"], r["AwayId"])].append(i)
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        for a_i in range(len(idxs)):
            for b_i in range(a_i + 1, len(idxs)):
                i, j = idxs[a_i], idxs[b_i]
                if i in drop or j in drop or abs((allm.at[i, "Date"] - allm.at[j, "Date"]).days) > 5:
                    continue
                pi, pj = bool(allm.at[i, "Played"]), bool(allm.at[j, "Played"])
                if pi != pj:
                    drop.add(j if pj is False else i)           # rămâne cel jucat
                elif allm.at[i, "Source"] != allm.at[j, "Source"]:
                    keep_fd = i if SOURCE_PRIORITY.get(allm.at[i, "Source"], 9) <= SOURCE_PRIORITY.get(allm.at[j, "Source"], 9) else j
                    gone = j if keep_fd == i else i
                    if pd.isna(allm.at[keep_fd, "Kickoff"]) and not pd.isna(allm.at[gone, "Kickoff"]):
                        allm.at[keep_fd, "Kickoff"] = allm.at[gone, "Kickoff"]
                    drop.add(gone)
                else:
                    drop.add(j)
    rep["duplicates"] = len(drop)
    allm = allm.drop(index=sorted(drop)).sort_values(["Date", "Kickoff", "Competition", "HomeId"], kind="stable").reset_index(drop=True)
    return allm, rep


# ---------------------------------------------------------------------------
# Istoric «la data meciului» (ultimele 5, H2H): din tabelul de meciuri jucate, nu din starea finală
# ---------------------------------------------------------------------------
class History:
    def __init__(self, matches: pd.DataFrame) -> None:
        pl = matches[matches["Played"]].copy()
        for flag in ("Cancelled",):
            if flag in pl.columns:
                pl = pl[~pl[flag].fillna(False).astype(bool)]
        pl = pl.sort_values(["Date", "Kickoff"], kind="stable")
        self.games: dict[str, list] = defaultdict(list)
        self.dates: dict[str, list] = defaultdict(list)
        self.pairs: dict[tuple, list] = defaultdict(list)
        for r in pl.itertuples(index=False):
            hg, ag = int(r.FTHG), int(r.FTAG)
            self.games[r.HomeId].append((r.Date, r.AwayId, hg, ag, "H", r.Competition))
            self.games[r.AwayId].append((r.Date, r.HomeId, ag, hg, "A", r.Competition))
            self.pairs[tuple(sorted((r.HomeId, r.AwayId)))].append((r.Date, r.HomeId, hg, ag, r.Competition))
        for k, v in self.games.items():
            self.dates[k] = [g[0] for g in v]
        self.pair_dates = {k: [m[0] for m in v] for k, v in self.pairs.items()}
        self._tables: dict = {}

    def last(self, club: str, when: pd.Timestamp, n: int = 5) -> list[tuple]:
        i = bisect.bisect_left(self.dates.get(club, []), when)       # strict înainte de `when`
        return self.games.get(club, [])[max(0, i - n):i][::-1]

    def stats(self, club: str, when: pd.Timestamp, venue: str | None = None, n: int = 10) -> dict | None:
        """Statistici din ultimele `n` meciuri ÎNAINTE de `when` (toate competițiile din date); cu `venue` («H»/«A») doar cele de pe acel teren.
        Întoarce None fără meciuri. Procente = fracția meciurilor din eșantion; medii pe meci."""
        i = bisect.bisect_left(self.dates.get(club, []), when)
        gs = [g for g in self.games.get(club, [])[:i] if venue is None or g[4] == venue][-n:]
        if not gs:
            return None
        k = len(gs)
        gf, ga = sum(g[2] for g in gs), sum(g[3] for g in gs)
        return dict(n=k, w=sum(g[2] > g[3] for g in gs), d=sum(g[2] == g[3] for g in gs), l=sum(g[2] < g[3] for g in gs),
                    gf=round(gf / k, 2), ga=round(ga / k, 2), cs=round(sum(g[3] == 0 for g in gs) / k, 3),
                    btts=round(sum(g[2] > 0 and g[3] > 0 for g in gs) / k, 3), o25=round(sum(g[2] + g[3] > 2 for g in gs) / k, 3))

    def table(self, comp: str, when: pd.Timestamp) -> dict[str, dict]:
        """Clasamentul campionatului `comp` în sezonul lui `when` (sezon = 1 iulie – 30 iunie), din meciurile din date jucate ÎNAINTE de `when`:
        {club: {pos, of, pts, gp, gd}}. Nu include penalizări de puncte și e incomplet dacă datele au zile lipsă."""
        start = pd.Timestamp(year=when.year if when.month >= 7 else when.year - 1, month=7, day=1)
        key = (comp, start, when)
        if key in self._tables:
            return self._tables[key]
        rows = []
        for club, gs in self.games.items():
            lo, hi = bisect.bisect_left(self.dates[club], start), bisect.bisect_left(self.dates[club], when)
            sel = [g for g in gs[lo:hi] if g[5] == comp]
            if sel:
                rows.append((club, sum(3 if g[2] > g[3] else (1 if g[2] == g[3] else 0) for g in sel), sum(g[2] - g[3] for g in sel), sum(g[2] for g in sel), len(sel)))
        rows.sort(key=lambda r: (-r[1], -r[2], -r[3], r[0]))
        out = {r[0]: dict(pos=i + 1, of=len(rows), pts=int(r[1]), gp=int(r[4]), gd=int(r[2])) for i, r in enumerate(rows)}
        self._tables[key] = out
        return out

    def count_before(self, club: str, when: pd.Timestamp) -> int:
        return bisect.bisect_left(self.dates.get(club, []), when)

    def h2h(self, home: str, away: str, when: pd.Timestamp, limit: int = 4) -> dict:
        key = tuple(sorted((home, away)))
        i = bisect.bisect_left(self.pair_dates.get(key, []), when)
        ms = self.pairs.get(key, [])[:i]
        w = d = l = 0
        for _d, h, hg, ag, _c in ms:
            gf, ga = (hg, ag) if h == home else (ag, hg)
            w, d, l = w + (gf > ga), d + (gf == ga), l + (gf < ga)
        return dict(n=len(ms), home_w=int(w), draws=int(d), away_w=int(l), recent=ms[-limit:][::-1])


# ---------------------------------------------------------------------------
# Feature-uri «la data meciului»
# ---------------------------------------------------------------------------
def match_features(engine: ci.CupEngine, sched: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Feature-urile fiecărui meci din `sched`. Meci jucat -> rândul lui din tabelul walk-forward (fără rezultate de după); meci nejucat
    -> starea curentă. Întoarce (X aliniat cu sched, masca «are feature-uri de la data meciului»)."""
    key = ["Date", "Competition", "HomeId", "AwayId"]
    f_idx = engine.feat.drop_duplicates(key).set_index(key)
    rows, asof = [], []
    for r in sched.itertuples(index=False):
        if r.Played and (r.Date, r.Competition, r.HomeId, r.AwayId) in f_idx.index:
            rows.append(f_idx.loc[(r.Date, r.Competition, r.HomeId, r.AwayId)].drop(labels=["Season", "Stage", "StageType", "FTHG", "FTAG", "Result"], errors="ignore"))
            asof.append(True)
        else:
            fx = pd.DataFrame([dict(Date=r.Date, Competition=r.Competition, HomeId=r.HomeId, AwayId=r.AwayId, Stage=r.Stage, StageType=r.StageType)])
            rows.append(engine.predictor._feature_frame(fx).iloc[0])
            asof.append(False)
    return pd.DataFrame(rows).reset_index(drop=True), np.array(asof, bool)


# ---------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------
def _num(x):
    if x is None:
        return None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if (math.isnan(x) or math.isinf(x)) else float(x)
    return x


def clean(o):
    """Recursiv: numpy -> tipuri Python, NaN/inf -> None, Timestamp -> text ISO. Rezultatul trece prin json.dumps(allow_nan=False)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [clean(v) for v in o.tolist()]
    if isinstance(o, pd.Timestamp):
        return o.date().isoformat()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if o is pd.NaT:
        return None
    return _num(o)


def to_json_text(payload: dict) -> str:
    """JSON sigur de pus într-un <script>: fără NaN, fără `</script>` care să închidă eticheta, fără U+2028/2029."""
    txt = json.dumps(clean(payload), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return txt.replace("</", "<\\/").replace("<!--", "\\u003c!--").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def freshness(engine: ci.CupEngine, today: pd.Timestamp) -> list[dict]:
    out = []
    pl = engine.matches[engine.matches["Played"]]
    last = pl.groupby("Competition")["Date"].max()
    for comp in SITE_COMPETITIONS:
        kind = ci.confidence_kind(comp)
        d = last.get(comp)
        if d is None or pd.isna(d):
            out.append(dict(comp=comp, label=ci.COMPETITIONS[comp]["label"], last=None, days=None, level="none"))
            continue
        days = int((today - d).days)
        ok, warn = FRESH_LEVELS[kind]
        out.append(dict(comp=comp, label=ci.COMPETITIONS[comp]["label"], last=d.date().isoformat(), days=days,
                        level="ok" if days <= ok else ("warn" if days <= warn else "stale")))
    return out


def _reference(summary: dict | None) -> dict:
    """Cifrele de backtest de pe site, DIN cups_backtest_summary.json (nu scrise de mână)."""
    if not summary:
        return {}
    ref: dict = {}
    try:
        cl, lg = summary["models"]["blend0.75"], summary["leagues"]
        ref["cup"] = dict(label="Champions League", n=summary["n"], acc=cl["accuracy"], ci=summary["acc_ci95"], base=summary["models"]["base"]["accuracy"])
        ref["league"] = dict(label="Top 5 campionate", n=lg["n"], acc=lg["acc"], ci=lg["acc_ci95"], base=lg["base_acc"])
        el, ecl = summary["extra_cups"]["EL"], summary["extra_cups"]["ECL"]
        n_e = el["n"] + ecl["n"]
        ref["euro2"] = dict(label="Europa + Conference League", n=n_e, acc=(el["acc"] * el["n"] + ecl["acc"] * ecl["n"]) / n_e,
                            ci=None, base=(el["base_acc"] * el["n"] + ecl["base_acc"] * ecl["n"]) / n_e)
        for kind in ("cup", "league", "euro2"):
            pk = (summary.get("picks") or {}).get(kind) or {}
            ref[kind]["picks"] = {k: dict(n=v["n"], hit=v["hit"], avg_prob=v["avg_prob"]) for k, v in pk.items() if isinstance(v, dict) and "hit" in v}
            nb = ((summary.get("exotics") or {}).get(kind) or {}).get("notable", {}).get("overall")
            if nb:
                ref[kind]["notable"] = dict(n=nb["n"], actual=nb["actual"], usual=nb["usual"], avg_prob=nb["avg_prob"])
    except (KeyError, TypeError, ZeroDivisionError):
        return {}
    return ref


def track_record(matches: list[dict]) -> dict:
    """Acuratețea măsurată pe meciurile JUCATE din listă, prezise «ca din trecut» (`asof`). «baza» = pariezi mereu gazda."""
    pl = [m for m in matches if m.get("hit") and m.get("asof")]
    n = len(pl)
    out = dict(n=n)
    if not n:
        return out
    out["x12"] = sum(m["hit"]["x12"] for m in pl) / n
    out["base_home"] = sum(m["res"]["hg"] > m["res"]["ag"] for m in pl) / n
    out["score"] = sum(m["hit"]["score"] for m in pl) / n
    for k in ("main", "goals", "o25", "btts"):
        v = [m["hit"][k] for m in pl if m["hit"].get(k) is not None]
        out[k] = dict(n=len(v), hit=(sum(v) / len(v)) if v else None)
    return out


class SiteBuilder:
    def __init__(self, engine: ci.CupEngine, today=None, days_back: int = 30, days_ahead: int = 14, summary: dict | None = None,
                 history_dir=None, now=None, odds: pd.DataFrame | None = None, odds_report: dict | None = None, benchmark: dict | None = None,
                 euro_fetch: dict | None = None, odds_api_key: str | None = None, odds_api_get=None, market_base: bool = True,
                 model_w: float | None = None, odds_log: bool = True, simulate: bool = True, sim_n: int = sm.DEFAULT_N, log=None,
                 availability_key: str | None = None, availability_get=None, stats_cache_dir=None, stats_ref=None, stats_history=None) -> None:
        """`stats_cache_dir`: folderul unde se ține Matches.csv (istoricul de statistici); dacă e dat, se calculează statisticile de meci (cornere, cartonașe, suturi, faulturi) pentru meciurile de campionat (vezi `stats_site.py`); `stats_ref` / `stats_history`: referința backtestului și istoricul deja citit, pentru teste.
        `availability_key`: cheia API-Football (plan gratuit) pentru loturile de start și absenți (vezi `availability.py`; NU schimbă probabilitățile 1X2, doar tabelul «cine ar putea marca» și afișarea); `availability_get` = funcția de descărcare, pentru teste.
        `simulate`: simulări Monte Carlo ale clasamentelor (faza de ligă CL/EL/ECL + cele 5 campionate), `sim_n` repetări; vezi `simulate.py`. `odds_api_key`: cheia The Odds API (cotele Europa / Conference / Champions League pentru meciurile de jucat; `odds_api_get` = funcția de descărcare, pentru teste).
        `market_base`: când un meci are cote, probabilitățile lui sunt cele ale pieței (`market_base.py`), cu ponderea modelului din etalon (`model_w` o înlocuiește); `False` = doar modelul.
        `odds_log`: meciurile fără cote din surse proaspete le primesc din jurnalul de cote (înregistrate înainte de meci), dacă există în `history_dir`.
        `euro_fetch`: rezumatul `euro_fetch.slim(...)` al actualizării automate a CSV-ului european (apare în pagină ca avertisment dacă n-a mers). `history_dir`: folderul registrului (ledger.csv + proposals.jsonl + odds_log.csv); fără el nu se citește și nu se scrie nimic (pagina rămâne fără istoric).
        `now`: momentul rulării în UTC, fără fus (implicit: miezul nopții lui `today`); contează pentru regula «înainte de meci».
        `odds`: cote în formatul `odds_data.load_matches_odds` / `fetch_current_odds` (opțional; fără ele pagina nu arată piața). `benchmark`: rezultatul
        etalonului model–piață (implicit: odds_benchmark.json de lângă cod, dacă există)."""
        self.e = engine
        self.odds, self.odds_report = odds, odds_report
        self.euro_fetch = euro_fetch
        self.odds_api_key, self.odds_api_get, self.use_market, self.model_w, self.use_odds_log = odds_api_key, odds_api_get, market_base, model_w, odds_log
        self.odds_api_report: dict | None = None
        self.avail_key, self.avail_get = availability_key, availability_get
        self.stats_dir, self.stats_ref, self.stats_hist = (Path(stats_cache_dir) if stats_cache_dir else None), stats_ref, stats_history
        self.stats: dict | None = None
        self.avail: dict[str, dict] = {}
        self.avail_report: dict | None = None
        self.simulate, self.sim_n = simulate, int(sim_n)
        self.log = log or (lambda *_: None)
        self.benchmark = (benchmark if benchmark is not None else ob.load_benchmark()) or None          # {} sau lipsă = fără etalon
        self.market_method = (self.benchmark or {}).get("devig") or "proportional"
        self.history_dir = Path(history_dir) if history_dir else None
        self.today = pd.Timestamp(today or engine.today).normalize()
        self.start = self.today - pd.Timedelta(days=days_back)
        self.end = self.today + pd.Timedelta(days=days_ahead)
        self.summary = summary if summary is not None else load_summary()
        self.now = pd.Timestamp(now) if now is not None else self.today
        self.hist = History(engine.matches)
        pl = engine.matches[engine.matches["Played"]]
        self.last_by_comp = pl.groupby("Competition")["Date"].max().to_dict()

    # -- avertismente (la data meciului) -------------------------------------
    def _warnings(self, comp: str, h: str, a: str, when: pd.Timestamp, played: bool) -> list[str]:
        e, w = self.e, []
        for cid in (h, a):
            n = self.hist.count_before(cid, when)
            if n == 0:
                w.append(f"{e.name(cid)}: niciun meci în date -> rating implicit, predicție foarte nesigură.")
                continue
            last = self.hist.games[cid][n - 1][0]
            if (when - last).days > 45:
                w.append(f"{e.name(cid)}: ultimul meci cunoscut e din {last.date()} ({(when - last).days} zile) -> forma și ratingul pot fi depășite.")
            elif n < 15:
                w.append(f"{e.name(cid)}: doar {n} meciuri în istoric -> rating nesigur.")
        if not played:
            kind = "league" if ci.is_league(comp) else "cup"
            last_c = self.last_by_comp.get(comp)
            label = ci.COMPETITIONS[comp]["label"]
            if last_c is None:
                w.append(f"Nu am niciun meci {label} în date: ratingurile vin din celelalte competiții.")
            elif (when - last_c).days > GAP_WARN_DAYS[kind]:
                w.append(f"Datele {label} se opresc la {last_c.date()} ({(when - last_c).days} zile înainte de meci): rezultatele recente lipsesc din ratinguri și din forma ultimelor 5.")
        if not ci.is_league(comp) and h not in e.domestic_clubs and a not in e.domestic_clubs:
            w.append("Niciunul dintre cluburi nu are campionat în date: predicția e foarte nesigură (în backtest, la nivelul întâmplării).")
        elif comp in ("EL", "ECL"):
            for cid in (h, a):
                if cid not in e.domestic_clubs:
                    w.append(f"{e.name(cid)}: campionatul lui intern nu e în datele mele -> ratingul vine doar din cupele europene (ultimul sezon complet: 2024-25, apoi doar meciurile din CSV-ul european).")
        return w

    def _team_ctx(self, cid: str, when: pd.Timestamp, venue: str | None = None, comp: str | None = None) -> dict:
        """Ultimele 5 + statistici din meciurile dinainte de `when`: `st` = ultimele 10 (toate competițiile), `sv` = ultimele 10 pe terenul
        meciului (`venue` H = acasă / A = deplasare), `tb` = locul în clasamentul campionatului (doar pentru meciuri de campionat)."""
        e = self.e
        last = [dict(d=g[0].date().isoformat(), o=e.name(g[1]), s=f"{g[2]}-{g[3]}", v=g[4], c=SHORT.get(g[5], g[5]),
                     r="W" if g[2] > g[3] else ("D" if g[2] == g[3] else "L")) for g in self.hist.last(cid, when, 5)]
        out = dict(id=cid, name=e.name(cid), last5=last, pts=sum({"W": 3, "D": 1, "L": 0}[x["r"]] for x in last),
                   st=self.hist.stats(cid, when), sv=(self.hist.stats(cid, when, venue) if venue else None), tb=None)
        if comp and ci.is_league(comp):
            out["tb"] = self.hist.table(comp, when).get(cid)
        return out

    # -- cotele (piața) ---------------------------------------------------------
    @staticmethod
    def _mid(sr) -> str:
        return f"{pd.Timestamp(sr['Date']).date()}|{sr['Competition']}|{sr['HomeId']}|{sr['AwayId']}"

    def _logged_market(self, pre: list[dict], have: set[str]) -> dict[str, dict]:
        """Cotele înregistrate în jurnal (`history/odds_log.csv`, doar dinainte de meci) pentru meciurile fără alte cote: ultimul rând al fiecărui meci.
        Un meci de jucat primește cote din jurnal doar dacă sunt mai noi de 72 h (altfel ar fi prea vechi pentru a fi «piața de acum»)."""
        if self.history_dir is None or not self.use_odds_log:
            return {}
        log = od.load_odds_log(self.history_dir / "odds_log.csv")
        if log.empty:
            return {}
        last = log.sort_values("made_at").groupby("mid").tail(1).set_index("mid")
        out = {}
        for m in pre:
            if m["id"] in have or m["id"] not in last.index:
                continue
            r = last.loc[m["id"]]
            made = pd.Timestamp(r["made_at"])
            if not m["played"] and (self.now - made) > pd.Timedelta(hours=72):
                continue
            o = [float(r["oh"]), float(r["od"]), float(r["oa"])]
            if not all(x > 1.0 for x in o):
                continue
            item = dict(o=o, p=[float(x) for x in od.devig(o, self.market_method)[0]], m=float(od.overround(o)[0]), ou=None, po=None,
                        src=f"cote înregistrate înainte de meci ({made.strftime('%Y-%m-%d %H:%M')} UTC)", asof=made.strftime("%Y-%m-%dT%H:%MZ"))
            if pd.notna(r["o_over"]) and pd.notna(r["o_under"]) and r["o_over"] > 1.0 and r["o_under"] > 1.0:
                item["ou"] = [float(r["o_over"]), float(r["o_under"])]
                item["po"] = float(od.devig(item["ou"], self.market_method)[0][0])
            out[m["id"]] = item
        return out

    def _market_lookup(self, pre: list[dict]) -> dict[str, dict]:
        """{id meci: cote} din toate sursele, în ordinea: Bet365 (football-data.co.uk, campionate) > The Odds API (cupe, meciuri de jucat) > jurnalul de cote."""
        mk = od.match_odds(pre, self.odds, self.market_method)
        for m in pre:
            if m["id"] in mk:
                mk[m["id"]].setdefault("asof", None)
        if self.odds_api_key:
            cups = [m for m in pre if m["id"] not in mk and not m["played"]]
            got, self.odds_api_report = oa.cup_odds(cups, self.odds_api_key, cache_dir=self.history_dir, now=self.now, method=self.market_method,
                                                    get=self.odds_api_get, log=self.log)
            mk.update(got)
        mk.update(self._logged_market(pre, set(mk)))
        return mk

    # -- construirea -----------------------------------------------------------
    def build(self) -> dict:
        e = self.e
        sched, srep = collect_schedule(e, self.start, self.end)
        X, asof = match_features(e, sched)
        played = sched["Played"].to_numpy()
        # model «de trecut» pentru meciurile jucate: antrenat doar pe meciurile dinaintea ferestrei
        honest = None
        if played.any():
            cutoff = sched.loc[sched["Played"], "Date"].min()
            train = e.feat[e.feat["Date"] < cutoff]
            if len(train) >= MIN_TRAIN_ROWS:
                honest = cm.fit_predictor(train, e.state, registry=e.registry)
        ref = _reference(self.summary)
        results = e.matches[e.matches["Played"]][["Date", "HomeId", "AwayId", "FTHG", "FTAG"]]
        cals = None
        if self.history_dir is not None:
            led0 = ch.load_ledger(self.history_dir / "ledger.csv")
            d0 = ch.with_outcomes(ch.resolve(led0, results))
            cals = ch.learn(d0) if len(d0) else ch.learn(pd.DataFrame(columns=["date", "kindc"]))
        notable_base = {k: cx.base_rates(v) for k, v in ((self.summary or {}).get("exotics") or {}).items() if isinstance(v, dict) and "markets" in v}
        pre = [dict(id=self._mid(r), date=pd.Timestamp(r["Date"]).date().isoformat(), comp=r["Competition"], hn=e.name(r["HomeId"]), an=e.name(r["AwayId"]),
                    played=bool(r["Played"]), t=(None if pd.isna(r["Kickoff"]) else pd.Timestamp(r["Kickoff"]).strftime("%H:%M"))) for _, r in sched.iterrows()]
        mk_all = self._market_lookup(pre)
        self.avail, self.avail_report = ({}, None)
        if self.avail_key:
            self.avail, self.avail_report = avm.fetch_availability(pre, self.avail_key, cache_dir=self.history_dir, now=self.now, get=self.avail_get, log=self.log)
        w_model = mb.model_weight(self.benchmark, self.model_w)
        matches: list[dict] = []
        skipped_no_model = 0
        for grp_played in (True, False):
            idx = [i for i in range(len(sched)) if (bool(played[i]) == grp_played) and not (grp_played and (honest is None or not asof[i]))]
            if grp_played:
                skipped_no_model = int(played.sum()) - len(idx)
            if not idx:
                continue
            fx = sched.iloc[idx].reset_index(drop=True)
            Xg = X.iloc[idx].reset_index(drop=True)
            pr = honest if grp_played else e.predictor
            preds = e.predict(fx, predictor=pr, features=Xg)
            mats = pr.goal_model.matrices(Xg)
            for k in range(len(fx)):
                row_k, mat_k, raw = preds.iloc[k], mats[k], None
                base = "model"
                if self.use_market and mk_all.get(self._mid(fx.iloc[k])):
                    row_k, mat_k, raw = mb.apply_market(row_k, mat_k, mk_all[self._mid(fx.iloc[k])], w_model)       # piața ca bază (peste recalibrare: nu se mai aplică)
                    base = "market" if raw is not None else "model"
                if raw is None and cals is not None and not grp_played:         # recalibrarea se aplică doar meciurilor viitoare (cele jucate ar fi în datele de învățare)
                    row_k, mat_k, raw = ch.apply_calibration(row_k, mat_k, cals.get(ci.confidence_kind(fx.iloc[k]["Competition"])))
                m_one = self._one(fx.iloc[k], row_k, mat_k, grp_played, notable_base)
                m_one["base"] = base
                m_one["pm"] = list(raw["p"]) if raw is not None else list(m_one["p"])           # probabilitățile BRUTE ale modelului (1X2)
                m_one["pmo"] = float(raw["o25"]) if raw is not None else float(m_one["ov"]["o25"])
                if raw is not None:
                    m_one["raw"] = raw
                matches.append(m_one)
        matches.sort(key=lambda m: (m["date"], m["t"] or "99:99", m["comp"], m["h"]["name"]))
        fresh = freshness(e, self.today)
        mk = {m["id"]: mk_all[m["id"]] for m in matches if m["id"] in mk_all}
        for m in matches:
            if m["id"] in mk:
                m["mkt"] = mk[m["id"]]
        self.stats = None
        if self.stats_dir is not None:
            self.stats = ss.build(matches, e.registry, self.odds, self.stats_dir, self.history_dir, self.now, self.today, ref=self.stats_ref, history_df=self.stats_hist, log=self.log)
            for line in ss.summary_lines(self.stats):
                self.log(line)
        bets = cb.bets_by_day(matches, ref, self.now)
        history, bets = self._history(matches, bets, results, cals)
        sims = self._simulations(mk_all, w_model, cals)
        return dict(
            meta=dict(
                generated=pd.Timestamp.now().isoformat(timespec="minutes"), generated_utc=self.now.strftime("%Y-%m-%dT%H:%MZ"), today=self.today.date().isoformat(),
                start=self.start.date().isoformat(), end=self.end.date().isoformat(), n=len(matches),
                n_played=sum(1 for m in matches if m["res"]), n_upcoming=sum(1 for m in matches if not m["res"] and not m["missing_result"]),
                n_missing_result=sum(1 for m in matches if m["missing_result"]),
                trained_until=e.predictor.trained_until.date().isoformat(), honest_trained_until=(honest.trained_until.date().isoformat() if honest else None),
                freshness=fresh, schedule_report=dict(srep, skipped_no_model=skipped_no_model), euro_fetch=self.euro_fetch, fdorg=ci.fdorg_status(e.report),
                competitions=[dict(key=k, label=ci.COMPETITIONS[k]["label"], short=SHORT[k], kind=ci.confidence_kind(k)) for k in SITE_COMPETITIONS],
                reference=ref, track_record=track_record(matches), blend_w=cm.FINAL_BLEND_W,
                market=dict(benchmark=self.benchmark, window=self._market_window(matches), n_odds=len(mk), method=self.market_method, report=self.odds_report,
                            odds_api=oa.slim(self.odds_api_report),
                            base=dict(on=bool(self.use_market), w_model=w_model, w_measured=bool(self.benchmark and self.benchmark.get("blend_w") is not None) and self.model_w is None,
                                      n_market=sum(1 for m in matches if m.get("base") == "market"), n=len(matches),
                                      by_kind={k: sum(1 for m in matches if m.get("base") == "market" and ci.confidence_kind(m["comp"]) == k) for k in ("league", "cup", "euro2")})),
                availability=avm.slim(self.avail_report),
                thresholds=dict(main=cpk.MAIN_MIN_P, double=cpk.DOUBLE_MIN_P, ou25=cpk.OU25_MIN_P, o15=cpk.O15_MIN_P),
                bet_rules=dict(top_singles=cb.TOP_SINGLES, single_min_p=cb.SINGLE_MIN_P, ticket_min_p=cb.TICKET_MIN_P, ticket_max_legs=cb.TICKET_MAX_LEGS,
                               odd_n=cb.ODD_N, odd_min_p=cb.ODD_MIN_P, value_margin=cpk.VALUE_MIN_EV, value_min_p=cpk.VALUE_MIN_P,
                               stake_pct=cb.STAKE_PCT, stake_max_per_day=cb.STAKE_MAX_PER_DAY, clv_min_n=cb.CLV_MIN_N, clv_half_width=cb.CLV_HALF_WIDTH,
                               tier_safe_min_p=cb.TIER_SAFE_MIN_P, tier_medium_min_p=cb.TIER_MEDIUM_MIN_P, tier_medium_legs=cb.TIER_MEDIUM_LEGS,
                               tier_risky_min_p=cb.TIER_RISKY_MIN_P, bias_min_n=ch.BIAS_MIN_N,
                               dc_min_p=cb.DC_MIN_P, goals_min_p=cb.GOALS_MIN_P, long_min_p=cb.LONG_MIN_P, long_legs=cb.LONG_LEGS, sgp_min_p=cb.SGP_MIN_P, sgp_n=cb.SGP_N),
            ),
            matches=matches, bets=bets, history=history, sims=sims, stats=self.stats)

    # -- simulări Monte Carlo ----------------------------------------------------
    def _simulations(self, mk_all: dict, w_model: float, cals) -> dict | None:
        """Clasamentele finale simulate (vezi `simulate.py`) pentru fiecare competiție cu calendar COMPLET în date; celelalte sunt trecute în `skipped` cu motivul.
        Pentru fiecare meci rămas: matricea de scor a modelului final (starea de azi), peste care vine piața (aceeași regulă ca în pagină) unde sunt cote
        (Bet365 pentru campionate, The Odds API pentru cupe: doar meciurile din următoarele zile) și, unde nu, recalibrarea învățată (dacă a trecut de poarta de învățare)."""
        if not self.simulate:
            return None
        e = self.e
        try:
            start = pd.Timestamp(year=self.today.year if self.today.month >= 7 else self.today.year - 1, month=7, day=1)
            sched, _ = collect_schedule(e, start, start + pd.DateOffset(years=1) - pd.Timedelta(days=1))
            sched = sched[sched["Competition"].isin(list(sm.FORMATS)) & (sched["StageType"] == "league")].reset_index(drop=True)
            unplayed = sched[~sched["Played"]]
            # cote pentru restul sezonului: doar Bet365 pentru ce anunță football-data.co.uk (nu apelez The Odds API pentru meciuri îndepărtate: ar strica și raportul de credite)
            have = dict(mk_all)
            far = [dict(id=self._mid(r), date=pd.Timestamp(r["Date"]).date().isoformat(), comp=r["Competition"], hn="", an="", played=False, t=None)
                   for _, r in unplayed.iterrows() if self._mid(r) not in have]
            have.update(od.match_odds(far, self.odds, self.market_method) if self.odds is not None else {})
            comps, skipped = [], []
            for ci_, (comp, fmt) in enumerate(sm.FORMATS.items()):
                label = ci.COMPETITIONS[comp]["label"]
                s_c = sched[sched["Competition"] == comp]
                if s_c.empty:
                    skipped.append(dict(comp=comp, label=label, reason="niciun meci din sezonul curent în date"))
                    continue
                teams = sorted(set(s_c["HomeId"]) | set(s_c["AwayId"]))
                pl, up = s_c[s_c["Played"]], s_c[~s_c["Played"]].reset_index(drop=True)
                played = [(r.HomeId, r.AwayId, int(r.FTHG), int(r.FTAG)) for r in pl.itertuples()]
                fixtures = [(r.HomeId, r.AwayId) for r in up.itertuples()]
                probs = sm.check_schedule(teams, played, fixtures, fmt)
                if probs:
                    skipped.append(dict(comp=comp, label=label, reason="calendar incomplet în date: " + "; ".join(probs[:2]), n_played=len(played), n_left=len(fixtures)))
                    continue
                mats, n_market, n_cal = [], 0, 0
                if len(up):
                    X, _ = match_features(e, up)
                    preds = e.predict(up, predictor=e.predictor, features=X)
                    gm = e.predictor.goal_model.matrices(X)
                    kind = ci.confidence_kind(comp)
                    for k in range(len(up)):
                        row_k, mat_k, raw = preds.iloc[k], gm[k], None
                        mk = have.get(self._mid(up.iloc[k])) if self.use_market else None
                        if mk:
                            row_k, mat_k, raw = mb.apply_market(row_k, mat_k, mk, w_model)
                            n_market += raw is not None
                        if raw is None and cals is not None:
                            row_k, mat_k, raw = ch.apply_calibration(row_k, mat_k, cals.get(kind))
                            n_cal += raw is not None
                        mats.append(np.asarray(mat_k, float))
                res = sm.simulate_table(teams, played, fixtures, mats, n_sims=self.sim_n, seed=int(self.today.strftime("%Y%m%d")) + ci_)
                last = self.last_by_comp.get(comp)
                comps.append(dict(comp=comp, label=label, short=SHORT[comp], kind=fmt["kind"], fmt={k: v for k, v in fmt.items() if k not in ("kind",)},
                                  n_teams=len(teams), n_played=len(played), n_left=len(fixtures), n_market=int(n_market), n_calibrated=int(n_cal),
                                  n_overdue=int((pd.to_datetime(up["Date"]) < self.today).sum()) if len(up) else 0,
                                  next=(pd.Timestamp(up["Date"].min()).date().isoformat() if len(up) else None), last_result=(pd.Timestamp(last).date().isoformat() if last is not None else None),
                                  rows=sm.summarize(res, fmt, {t: e.name(t) for t in teams})))
            for c in comps:
                self.log(f"Simulări {c['short']}: {c['n_teams']} echipe, {c['n_left']} meciuri rămase ({c['n_market']} cu piața ca bază), {self.sim_n} repetări")
            for sk in skipped:
                self.log(f"Simulări {sk['label']}: sărit — {sk['reason']}")
            return dict(n=self.sim_n, seed=int(self.today.strftime("%Y%m%d")), asof=self.today.date().isoformat(), comps=comps, skipped=skipped,
                        se_max=round(0.5 / math.sqrt(self.sim_n), 4))
        except Exception as ex:                                                       # simulările sunt un bonus: pagina nu cade din cauza lor
            self.log(f"Simulări: eșuat ({type(ex).__name__}: {str(ex)[:160]})")
            return dict(n=self.sim_n, comps=[], skipped=[], error=f"{type(ex).__name__}: {str(ex)[:160]}")

    def _market_window(self, matches: list[dict]) -> dict | None:
        """Model vs piață pe meciurile JUCATE din fereastră (prezise «ca din trecut») care au cote. None fără astfel de meciuri."""
        pl = [m for m in matches if m.get("res") and m.get("asof") and m.get("mkt")]
        if not pl:
            return None
        y = ob.outcome_index([m["res"]["hg"] for m in pl], [m["res"]["ag"] for m in pl])
        return ob.compare_rows(np.array([m["pm"] for m in pl], float), np.array([m["mkt"]["p"] for m in pl], float), y)

    def _history(self, matches: list[dict], bets: dict, results: pd.DataFrame, cals) -> tuple[dict | None, dict]:
        """Scrie în registru (forward + retro + propuneri). Întoarce (secțiunea `history`, pariurile de afișat). Fără `history_dir`: (None, pariurile calculate acum)."""
        if self.history_dir is None:
            return None, bets
        led_path, prop_path = self.history_dir / "ledger.csv", self.history_dir / "proposals.jsonl"
        rep = ch.update_ledger(led_path, matches, self.now)
        rep["proposals_new"] = cb.update_proposals(prop_path, bets, self.now)
        ledger = ch.load_ledger(led_path)
        hist = ch.build_history(ledger, results, cals, rep)
        ev = ch.resolve(ledger, results)
        log_path = self.history_dir / "odds_log.csv"
        hist["market"] = dict(log=od.update_odds_log(log_path, matches, self.now))
        hist["market"]["forward"] = ob.forward_vs_market(ev, od.load_odds_log(log_path), self.market_method)
        by_mid = {r.mid: (int(r.hg), int(r.ag)) for r in ev[ev["done"]].itertuples(index=False)}
        props = cb.load_proposals(prop_path)
        logged_days = {r["day"] for r in props}
        hist["bets"] = dict(forward=cb.evaluate(cb.resolve_proposals(props, by_mid)),
                            retro=cb.evaluate({d: b for d, b in bets.items() if b["mode"] == "retro" and d not in logged_days}))   # o zi cu propuneri din jurnal nu se numără și ca reconstituită
        return hist, cb.overlay_logged(bets, props, by_mid, self.today.date().isoformat())

    def _one(self, sr: pd.Series, row: pd.Series, mat: pd.DataFrame, played: bool, notable_base: dict) -> dict:
        e = self.e
        comp, when = sr["Competition"], pd.Timestamp(sr["Date"])
        hid, aid = sr["HomeId"], sr["AwayId"]
        hn, an = e.name(hid), e.name(aid)
        av = None if played else self.avail.get(self._mid(sr))          # loturi / absenți (doar pentru meciuri de jucat)
        ab_h, w_h, st_h = avm.scorer_adjust(av["h"] if av else None, e.players.goals.get(hid, {}))
        ab_a, w_a, st_a = avm.scorer_adjust(av["a"] if av else None, e.players.goals.get(aid, {}))
        th = e.players.scorer_table(hid, when, float(row["ExpHomeGoals"]), absent=set(e.absences.get(hid, ())) | ab_h, weights=w_h)
        ta = e.players.scorer_table(aid, when, float(row["ExpAwayGoals"]), absent=set(e.absences.get(aid, ())) | ab_a, weights=w_a)
        rec = cpk.recommend(row, th, ta)

        def pk(x):
            return None if not x else dict(code=x["code"], text=cpk.pick_text(x["code"], hn, an), p=x["prob"])
        probs = cx.exotic_probs(mat)
        nb = cx.notable_events(probs, notable_base.get(ci.confidence_kind(comp)), 5)
        kick = sr["Kickoff"]
        out = dict(
            id=f"{when.date()}|{comp}|{hid}|{aid}", date=when.date().isoformat(), t=(None if pd.isna(kick) else pd.Timestamp(kick).strftime("%H:%M")),
            comp=comp, stage=str(sr["Stage"] or ""), h=self._team_ctx(hid, when, "H", comp), a=self._team_ctx(aid, when, "A", comp),
            p=[float(row["ProbHome"]), float(row["ProbDraw"]), float(row["ProbAway"])], pred=str(row["PredictedResult"]),
            conf=float(row["Confidence"]), conf_label=str(row["ConfidenceLabel"]),
            elo=[float(row["EloHome"]), float(row["EloAway"])], xg=[float(row["ExpHomeGoals"]), float(row["ExpAwayGoals"])],
            score=str(row["PredictedScore"]), score_p=float(row["ScoreProb"]),
            ov=dict(o15=float(row["ProbOver1.5"]), o25=float(row["ProbOver2.5"]), o35=float(row["ProbOver3.5"]), btts=float(row["ProbBTTS"])),
            dc=[float(row["P_1X"]), float(row["P_X2"]), float(row["P_12"])],
            sgp={k: round(v, 5) for k, v in ccm.sgp_probs(mat).items()},
            pick=dict(main=pk(rec["main"]), safer=pk(rec["safer"]), goals=(None if not rec["goals"] else dict(code=rec["goals"]["code"], p=rec["goals"]["prob"]))),
            top_scores=[[int(h), int(a), float(p)] for h, a, p in cx.top_scores(mat, 3)], tdist=[float(x) for x in cx.total_distribution(mat)],
            notable=[dict(id=n["id"], text=cx.label_text(n["id"], hn, an), p=n["prob"], base=n["base"], lift=n["lift"]) for n in nb],
            scorers=dict(h=self._scorers_from(th, st_h), a=self._scorers_from(ta, st_a)),
            h2h=self._h2h(hid, aid, when), warn=self._warnings(comp, hid, aid, when, played),
            asof=bool(played), res=None, hit=None, missing_result=bool((not played) and when < self.today),
        )
        if av:
            out["av"] = self._av_payload(av, ab_h, ab_a)
        if played:
            hg, ag = int(sr["FTHG"]), int(sr["FTAG"])
            res = "H" if hg > ag else ("A" if ag > hg else "D")
            main, goals = rec["main"], rec["goals"]
            out["res"] = dict(hg=hg, ag=ag, r=res)
            out["hit"] = dict(x12=out["pred"] == res, score=out["score"] == f"{hg}-{ag}", o25=(out["ov"]["o25"] > 0.5) == (hg + ag > 2.5),
                              btts=(out["ov"]["btts"] > 0.5) == (hg > 0 and ag > 0),
                              main=(None if not main else bool(cpk.pick_hit(main["code"], hg, ag))),
                              goals=(None if not goals else bool(cpk.pick_hit(goals["code"], hg, ag))))
        return out

    @staticmethod
    def _scorers_from(tab: pd.DataFrame, status: dict | None = None) -> list[dict]:
        status = status or {}
        return [dict(n=str(r.Player), p=float(r.P_score), pen=bool(r.Pen_taker), **({"st": status[r.Player]} if status.get(r.Player) in ("x", "b", "d") else {}))
                for r in tab.head(3).itertuples(index=False)]

    @staticmethod
    def _av_payload(av: dict, ab_h: set, ab_a: set) -> dict:
        """Ce se pune în pagină despre loturi / absenți (compact).  `rm` = marcatori scoși din tabel pentru că API-ul îi dă absenți confirmați."""
        def side(s: dict, rm: set) -> dict:
            return dict(f=s.get("formation") or None, xi=[x["n"] for x in s.get("xi") or []], b=[str(n) for n in (s.get("bench") or [])][:12],
                        o=[[o["n"], o["kind"], o["why"]] for o in (s.get("out") or [])][:10], rm=sorted(rm))
        return dict(lu=bool(av.get("lineup")), kick=av.get("kick"), asof=av.get("asof"), h=side(av["h"], ab_h), a=side(av["a"], ab_a))

    def _h2h(self, hid: str, aid: str, when: pd.Timestamp) -> dict:
        h = self.hist.h2h(hid, aid, when)
        return dict(n=h["n"], hw=h["home_w"], d=h["draws"], aw=h["away_w"],
                    recent=[dict(d=d.date().isoformat(), home=self.e.name(home), s=f"{hg}-{ag}", c=SHORT.get(c, c)) for d, home, hg, ag, c in h["recent"]])


def build_payload(engine: ci.CupEngine, today=None, days_back: int = 30, days_ahead: int = 14, summary: dict | None = None,
                  history_dir=None, now=None, odds: pd.DataFrame | None = None, odds_report: dict | None = None, benchmark: dict | None = None,
                  euro_fetch: dict | None = None, odds_api_key: str | None = None, odds_api_get=None, market_base: bool = True,
                  model_w: float | None = None, odds_log: bool = True, simulate: bool = True, sim_n: int = sm.DEFAULT_N, log=None,
                  availability_key: str | None = None, availability_get=None, stats_cache_dir=None, stats_ref=None, stats_history=None) -> dict:
    return SiteBuilder(engine, today=today, days_back=days_back, days_ahead=days_ahead, summary=summary, history_dir=history_dir, now=now,
                       odds=odds, odds_report=odds_report, benchmark=benchmark, euro_fetch=euro_fetch, odds_api_key=odds_api_key,
                       odds_api_get=odds_api_get, market_base=market_base, model_w=model_w, odds_log=odds_log, simulate=simulate, sim_n=sim_n, log=log,
                       availability_key=availability_key, availability_get=availability_get,
                       stats_cache_dir=stats_cache_dir, stats_ref=stats_ref, stats_history=stats_history).build()


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
TEMPLATE = _HERE / "site_template.html"
PLACEHOLDER = "__DATA_JSON__"


def render_html(payload: dict, standalone: bool = False, template_path=None) -> str:
    """Pagina cu datele încorporate. `standalone=False`: fragmentul pentru un artifact (platforma pune scheletul HTML în jurul lui);
    `standalone=True`: document complet, de deschis direct în browser / de pus pe orice hosting static."""
    tpl = Path(template_path or TEMPLATE).read_text(encoding="utf-8")
    if tpl.count(PLACEHOLDER) != 1:
        raise ValueError(f"șablonul trebuie să conțină {PLACEHOLDER} exact o dată")
    html = tpl.replace(PLACEHOLDER, to_json_text(payload))
    if not standalone:
        return html
    head = '<!doctype html>\n<html lang="ro"><head><meta charset="utf-8">\n<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    i = html.index('<header class="top">')
    return head + html[:i] + "</head><body>\n" + html[i:] + "\n</body></html>\n"
