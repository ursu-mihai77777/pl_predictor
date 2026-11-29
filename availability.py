"""
availability.py -- loturi de start și absențe (accidentări / suspendări) de la API-Football (https://www.api-football.com), planul gratuit.

CE FACE: pentru meciurile de azi și de mâine (CL / EL / ECL + cele 5 campionate) aduce (a) lotul de start anunțat (apare de obicei cu 20–40 de minute înainte
de meci; competițiile mici pot să nu aibă deloc) și (b) lista de absenți / incerți, o leagă de meciurile din pagină și o pune în pagină.  Absenții
CONFIRMAȚI (accidentați / suspendați) ies din tabelul «cine ar putea marca»; titularii anunțați primesc o bifă, rezervele greutate mai mică.

CE NU FACE (măsurat, nu presupus): NU modifică probabilitățile 1X2 / Peste-Sub.  `lineup_experiment.py` a testat pe 1135 de meciuri din Premier League
(2022-23 … 2025-26, cu «titular» = `starts` real) dacă «cât din valoarea primului unsprezece lipsește» ajută peste cotele casei sau peste Elo: NU ajută
(Δ log-loss ≈ +0,003, intervalul de încredere include 0; mai multe definiții încercate, toate la fel).  Motivul probabil: cotele conțin deja informația
despre absențe.  O primă variantă a testului a ieșit «foarte bună» (Δ −0,014) din cauza unei scurgeri de informație (titular = ≥ 60 de minute JUCATE ÎN
MECIUL EVALUAT) — e păstrată în `lineup_experiment.py` doar ca martor și are test automat.  Deci: informația se arată, nu se «pariază» pe ea.

CE AM VERIFICAT ȘI CE NU (nu pot ajunge la api-sports.io din sandbox; codul e testat pe răspunsuri construite de mine, NU pe răspunsuri reale):
  * confirmat din surse publice: baza `https://v3.football.api-sports.io`, antetul `x-apisports-key`, plic de răspuns {get, parameters, errors, results, paging,
    response} (`errors` gol = ok; poți primi HTTP 200 cu `errors` completat), antetul `x-ratelimit-requests-remaining` (cereri rămase azi), plan gratuit = 100
    cereri/zi; parametrii `fixtures?date=&league=&season=`, `injuries?date=|fixture=|league=&season=|team=`, `fixtures/lineups?fixture=`; câmpurile lineups:
    team, formation, startXI[].player{id,name,number,pos,grid}, substitutes[], coach.
  * DIN MEMORIE, neconfirmat: structura exactă a răspunsului `injuries` (player{id,name,type,reason}, team{id,name}, fixture{id}, league{id}); valorile lui `type`
    («Missing Fixture» = nu joacă, «Questionable» = incert) și ale lui `reason`; id-urile ligilor (39, 140, 135, 78, 61, 2, 3, 848).  Parserul e tolerant (câmp lipsă
    = rând sărit, nu eroare); dacă ceva nu se potrivește, raportul din pagină spune câte rânduri n-au putut fi citite.
  * NECUNOSCUT: dacă planul gratuit are acces la sezonul curent (pagina lor spune «sezoane recente»).  Dacă nu are, API-ul întoarce un mesaj în `errors`, pe care îl arăt
    în raport; restul paginii merge neschimbat.

Bugetul de cereri (100/zi): 1 cerere `fixtures?date=` + 1 `injuries?date=` pe zi (azi și mâine), apoi 1 cerere pe meci pentru lot, DOAR în fereastra
[−80 min, +3 h] față de meci și doar dacă lotul nu e deja salvat; max. `RUN_MAX` cereri pe rulare și `DAILY_MAX` pe zi (numărate de mine) și nu mai apelez
dacă API-ul spune că au rămas sub `MIN_REMAINING`.  Cheia nu apare niciodată în mesaje.  Fără cheie (`API_FOOTBALL_KEY`): nu se întâmplă nimic.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

import euro_fetch as ef

BASE = "https://v3.football.api-sports.io"
LEAGUE_IDS = {"CL": 2, "EL": 3, "ECL": 848, "LEAGUE_ENG": 39, "LEAGUE_ESP": 140, "LEAGUE_ITA": 135, "LEAGUE_GER": 78, "LEAGUE_FRA": 61}
COMP_BY_LEAGUE = {v: k for k, v in LEAGUE_IDS.items()}
HORIZON_DAYS = 1                  # azi și mâine
FIXTURES_MAX_AGE_H = 6.0
INJURIES_MAX_AGE_H = 3.0
STALE_MAX_H = 30.0                # un apel eșuat poate folosi răspunsul salvat doar dacă e mai nou de atât
LINEUP_LEAD_MIN = 80              # încep să caut lotul cu atâtea minute înainte de meci
LINEUP_AFTER_H = 3.0              # și mă opresc la 3 h după începutul meciului
LINEUP_RETRY_MIN = 15             # lot încă neanunțat: reîncerc după cel puțin atâtea minute
RUN_MAX = 30                      # cereri maxime într-o rulare
DAILY_MAX = 85                    # cereri maxime pe zi UTC (planul gratuit are 100; păstrez rezervă)
MIN_REMAINING = 8
BENCH_WEIGHT = 0.30               # ipoteză: o rezervă joacă ~25 de minute din ~85 -> ~0,3 din șansa unui titular.  NEVALIDATĂ pe date.
CACHE_NAME = "availability_cache.json"
PRUNE_DAYS = 6


class AvailabilityError(RuntimeError):
    pass


def _scrub(text: str, key: str | None) -> str:
    return text.replace(key, "***") if key else text


def _iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%MZ")


def _utc(text) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(text)
        return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t
    except Exception:
        return None


# ---------------------------------------------------------------------------
# nume de jucători
# ---------------------------------------------------------------------------
def _tokens(name) -> list[str]:
    s = unicodedata.normalize("NFKD", str(name or "")).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.\-'’]", " ", s)
    return [t for t in re.split(r"\s+", s) if t]


def match_player(name: str, pool) -> str | None:
    """Numele din API (ex. «B. Saka») -> numele din tabelul meu de marcatori (ex. «Bukayo Saka»), SAU None.  Reguli stricte: același nume normalizat (fără diacritice /
    puncte), sau același ultim cuvânt și aceeași inițială (când ambele au prenume); dacă rămân 2+ candidate -> None (nu ghicesc)."""
    t = _tokens(name)
    if not t:
        return None
    cands = []
    for p in pool:
        pt = _tokens(p)
        if not pt:
            continue
        if pt == t:
            return p
        if len(t) == 1:                                             # un singur cuvânt («Rodri»): trebuie să fie un cuvânt al numelui din pool
            ok = t[0] in pt and len(t[0]) >= 4
        else:
            ok = pt[-1] == t[-1] and (len(pt) == 1 or pt[0][0] == t[0][0])
        if ok:
            cands.append(p)
    return cands[0] if len(cands) == 1 else None


# ---------------------------------------------------------------------------
# răspunsurile API -> structuri simple
# ---------------------------------------------------------------------------
def _dig(d, *path):
    for k in path:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def parse_fixtures(resp) -> tuple[list[dict], int]:
    """response[] -> [{id, t (UTC ISO), lg, hid, aid, home, away, st}], numărul de rânduri neînțelese."""
    out, bad = [], 0
    for it in resp or []:
        fid, t = _dig(it, "fixture", "id"), _utc(_dig(it, "fixture", "date"))
        lg, h, a = _dig(it, "league", "id"), _dig(it, "teams", "home"), _dig(it, "teams", "away")
        if not isinstance(fid, int) or t is None or not isinstance(lg, int) or not isinstance(h, dict) or not isinstance(a, dict) or not h.get("name") or not a.get("name"):
            bad += 1
            continue
        out.append(dict(id=fid, t=_iso(t), lg=lg, hid=h.get("id"), aid=a.get("id"), home=str(h["name"]), away=str(a["name"]), st=str(_dig(it, "fixture", "status", "short") or "")))
    return out, bad


def _kind(typ, reason) -> str:
    """«out» = confirmat că nu joacă (accidentat); «susp» = suspendat; «doubt» = incert.  Orice tip necunoscut = «doubt» (nu scot jucătorul din tabel pe o bănuială)."""
    t, r = str(typ or "").lower(), str(reason or "").lower()
    if "missing" in t:
        return "susp" if ("suspen" in r or "card" in r or "ban" in r) else "out"
    return "doubt"


def parse_injuries(resp) -> tuple[list[dict], int]:
    """response[] -> [{fx (id meci), team (id echipă), n (nume), kind, why}], numărul de rânduri neînțelese."""
    out, bad = [], 0
    for it in resp or []:
        pl = it.get("player") if isinstance(it, dict) else None
        n = (pl or {}).get("name") if isinstance(pl, dict) else None
        fx, team = _dig(it, "fixture", "id"), _dig(it, "team", "id")
        if not n or not isinstance(fx, int):
            bad += 1
            continue
        out.append(dict(fx=fx, team=team, n=str(n), kind=_kind(pl.get("type"), pl.get("reason")), why=str(pl.get("reason") or "")[:40]))
    return out, bad


def parse_lineups(resp) -> list[dict]:
    """response[] -> [{team (id), formation, xi:[{n, pos, num}], bench:[nume]}] pentru echipele cu 11 titulari întregi (altfel lotul nu e considerat anunțat)."""
    out = []
    for it in resp or []:
        if not isinstance(it, dict):
            continue
        xi = [dict(n=str(p["player"]["name"]), pos=str(p["player"].get("pos") or ""), num=p["player"].get("number")) for p in (it.get("startXI") or [])
              if isinstance(p, dict) and isinstance(p.get("player"), dict) and p["player"].get("name")]
        bench = [str(p["player"]["name"]) for p in (it.get("substitutes") or []) if isinstance(p, dict) and isinstance(p.get("player"), dict) and p["player"].get("name")]
        if len(xi) == 11:
            out.append(dict(team=_dig(it, "team", "id"), formation=str(it.get("formation") or ""), xi=xi, bench=bench))
    return out


# ---------------------------------------------------------------------------
# apel
# ---------------------------------------------------------------------------
def _get(path: str, params: dict, api_key: str, get=None, timeout: int = 30) -> tuple[list, dict]:
    """Un apel. Întoarce (response, {remaining}).  HTTP != 200 sau `errors` completat -> AvailabilityError cu mesajul curățat de cheie."""
    if get is None:
        import requests
        get = requests.get
    try:
        r = get(f"{BASE}/{path}", params=params, headers={"x-apisports-key": api_key}, timeout=timeout)
    except Exception as ex:
        raise AvailabilityError(f"apelul a eșuat ({type(ex).__name__}): {_scrub(str(ex), api_key)[:160]}") from None
    if r.status_code != 200:
        why = {401: "cheie invalidă", 403: "acces refuzat", 429: "prea multe cereri"}.get(r.status_code, "")
        raise AvailabilityError(f"HTTP {r.status_code}" + (f" ({why})" if why else "") + f": {_scrub(str(getattr(r, 'text', ''))[:120], api_key)}")
    try:
        body = r.json()
    except Exception:
        raise AvailabilityError("răspuns care nu e JSON valid") from None
    if not isinstance(body, dict):
        raise AvailabilityError("răspuns neașteptat (nu e un obiect JSON)")
    errs = body.get("errors")
    if errs:                                                          # [] / {} = ok; altfel dict sau listă cu mesaje
        msg = "; ".join(str(v) for v in (errs.values() if isinstance(errs, dict) else errs))
        raise AvailabilityError(_scrub(msg, api_key)[:200])
    hdr = getattr(r, "headers", {}) or {}
    try:
        rem = int(float(hdr.get("x-ratelimit-requests-remaining")))
    except (TypeError, ValueError):
        rem = None
    resp = body.get("response")
    return (resp if isinstance(resp, list) else []), dict(remaining=rem)


def _load_cache(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_cache(path: Path | None, cache: dict) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _age_h(entry: dict | None, now: pd.Timestamp) -> float | None:
    ft = _utc((entry or {}).get("fetched_at"))
    return None if ft is None else round(float((now - ft).total_seconds() / 3600.0), 2)


class _Budget:
    def __init__(self, cache: dict, now: pd.Timestamp, run_max: int, daily_max: int) -> None:
        self.cache, self.day, self.run, self.run_max, self.daily_max = cache, now.strftime("%Y-%m-%d"), 0, run_max, daily_max
        cache.setdefault("calls", {})

    def left(self) -> int:
        rem = self.cache.get("remaining")
        cap = min(self.run_max - self.run, self.daily_max - self.cache["calls"].get(self.day, 0))
        if rem is not None and self.cache.get("remaining_day") == self.day:
            cap = min(cap, rem - MIN_REMAINING)
        return max(0, cap)

    def spend(self, meta: dict | None = None) -> None:
        self.run += 1
        self.cache["calls"][self.day] = self.cache["calls"].get(self.day, 0) + 1
        if meta and meta.get("remaining") is not None:
            self.cache["remaining"], self.cache["remaining_day"] = meta["remaining"], self.day


# ---------------------------------------------------------------------------
# legarea de meciurile din pagină
# ---------------------------------------------------------------------------
def link_fixtures(fixtures: list[dict], matches: list[dict], tol_days: int = 1) -> tuple[dict, list[str]]:
    """{id meci din pagină: fixture API}.  Aceeași competiție (id ligă), data la cel mult `tol_days` zile, AMBELE nume potrivite (gazdă cu gazdă); inversat = nu se potrivește."""
    out, used, miss = {}, set(), []
    for m in matches:
        lg = LEAGUE_IDS.get(m["comp"])
        d = pd.Timestamp(m["date"]).normalize()
        hit = None
        for f in fixtures:
            if f["id"] in used or f["lg"] != lg:
                continue
            t = _utc(f["t"])
            if t is None or abs((t.normalize() - d).days) > tol_days:
                continue
            if ef.same_club(f["home"], m["hn"]) and ef.same_club(f["away"], m["an"]):
                hit = f
                break
        if hit is None:
            miss.append(f"{m['date']} {m['comp']} {m['hn']} – {m['an']}")
        else:
            used.add(hit["id"])
            out[m["id"]] = hit
    return out, miss


def _side(f: dict, team_id) -> str | None:
    if team_id is not None and team_id == f.get("hid"):
        return "h"
    if team_id is not None and team_id == f.get("aid"):
        return "a"
    return None


# ---------------------------------------------------------------------------
# principalul: ce se știe despre fiecare meci
# ---------------------------------------------------------------------------
def fetch_availability(matches: list[dict], api_key: str | None, cache_dir=None, now=None, get=None, log=print,
                       run_max: int = RUN_MAX, daily_max: int = DAILY_MAX) -> tuple[dict, dict]:
    """`matches`: dict-uri cu id, date, comp, hn, an, played, t (HH:MM local, neutilizat aici).  Întoarce ({id meci: info}, raport).
    info = {fx, kick (UTC ISO), lineup (bool), asof, h: {formation, xi, bench, out}, a: {...}}; `out` = [{n, kind (out|susp|doubt), why}].
    Fără cheie: ({}, {"status": "fără cheie …"})."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    rep: dict = dict(status="", calls=0, remaining=None, errors=[], matched=0, with_lineup=0, with_absent=0, unparsed=0, no_fixture=[], dates={})
    if not api_key:
        rep["status"] = "fără cheie (API_FOOTBALL_KEY): loturile și accidentările nu se descarcă"
        return {}, rep
    path = Path(cache_dir) / CACHE_NAME if cache_dir else None
    cache = _load_cache(path)
    for sect in ("fixtures", "injuries", "lineups"):
        cache.setdefault(sect, {})
    bud = _Budget(cache, now, run_max, daily_max)
    horizon = now.normalize() + pd.Timedelta(days=HORIZON_DAYS)
    todo = [m for m in matches if m["comp"] in LEAGUE_IDS and not m.get("played") and now.normalize() - pd.Timedelta(days=1) <= pd.Timestamp(m["date"]) <= horizon]
    days = sorted({pd.Timestamp(m["date"]).strftime("%Y-%m-%d") for m in todo})
    if not todo:
        rep["status"] = "niciun meci de azi / mâine din competițiile urmărite"
        return {}, rep

    def pull(sect: str, key: str, path_: str, params: dict, max_age: float):
        """Răspunsul din cache dacă e proaspăt; altfel apel; la eșec, răspunsul vechi (≤ STALE_MAX_H) cu mențiune.  Întoarce (items, sursă)."""
        entry = cache[sect].get(key)
        age = _age_h(entry, now)
        if entry is not None and age is not None and age < max_age:
            return entry["items"], "cache", entry.get("bad", 0)
        if bud.left() <= 0:
            if entry is not None and age is not None and age <= STALE_MAX_H:
                return entry["items"], "cache (buget epuizat)", entry.get("bad", 0)
            rep["errors"].append(f"{sect} {key}: buget de cereri epuizat")
            return None, "fără buget", 0
        try:
            resp, meta = _get(path_, params, api_key, get=get)
            bud.spend(meta)
            items, bad = (parse_fixtures(resp) if sect == "fixtures" else parse_injuries(resp))
            cache[sect][key] = dict(fetched_at=_iso(now), items=items, bad=bad)
            return items, "api", bad
        except AvailabilityError as ex:
            bud.spend()
            rep["errors"].append(f"{sect} {key}: {ex}")
            if entry is not None and age is not None and age <= STALE_MAX_H:
                return entry["items"], f"cache vechi ({age:.0f} h)", entry.get("bad", 0)
            return None, "eșec", 0

    fixtures: list[dict] = []
    injuries: list[dict] = []
    for d in days:
        fx, src, bad = pull("fixtures", d, "fixtures", dict(date=d), FIXTURES_MAX_AGE_H)
        rep["dates"][d] = dict(fixtures=src)
        rep["unparsed"] += bad
        if fx:
            fixtures += [f for f in fx if f["lg"] in COMP_BY_LEAGUE]
        inj, src2, bad2 = pull("injuries", d, "injuries", dict(date=d), INJURIES_MAX_AGE_H)
        rep["dates"][d]["injuries"] = src2
        rep["unparsed"] += bad2
        if inj:
            injuries += inj
    link, miss = link_fixtures(fixtures, todo)
    rep["no_fixture"] = miss
    info: dict[str, dict] = {}
    # loturi: doar în fereastra dinaintea / din timpul meciului, doar ce nu e deja salvat
    for m in todo:
        f = link.get(m["id"])
        if f is None:
            continue
        kick = _utc(f["t"])
        lu = cache["lineups"].get(str(f["id"]))
        have = bool(lu and lu.get("teams"))
        if not have and kick is not None and kick - pd.Timedelta(minutes=LINEUP_LEAD_MIN) <= now <= kick + pd.Timedelta(hours=LINEUP_AFTER_H):
            age_m = None if not lu else (_age_h(lu, now) or 0.0) * 60.0
            if (lu is None or age_m is None or age_m >= LINEUP_RETRY_MIN) and bud.left() > 0:
                try:
                    resp, meta = _get("fixtures/lineups", dict(fixture=f["id"]), api_key, get=get)
                    bud.spend(meta)
                    cache["lineups"][str(f["id"])] = lu = dict(fetched_at=_iso(now), teams=parse_lineups(resp))
                except AvailabilityError as ex:
                    bud.spend()
                    rep["errors"].append(f"lot {m['hn']} – {m['an']}: {ex}")
        teams = (lu or {}).get("teams") or []
        sides = {"h": None, "a": None}
        for t in teams:
            s = _side(f, t.get("team"))
            if s:
                sides[s] = t
        item = dict(fx=f["id"], kick=f["t"], lineup=bool(sides["h"] and sides["a"]), asof=_iso(now), h=dict(formation="", xi=[], bench=[], out=[]), a=dict(formation="", xi=[], bench=[], out=[]))
        for s in ("h", "a"):
            if sides[s]:
                item[s].update(formation=sides[s]["formation"], xi=sides[s]["xi"], bench=sides[s]["bench"])
        for r in injuries:
            if r["fx"] == f["id"]:
                s = _side(f, r["team"])
                if s:
                    item[s]["out"].append(dict(n=r["n"], kind=r["kind"], why=r["why"]))
        info[m["id"]] = item
        rep["matched"] += 1
        rep["with_lineup"] += int(item["lineup"])
        rep["with_absent"] += int(bool(item["h"]["out"] or item["a"]["out"]))
    # curățenie: păstrez doar ultimele zile
    cut = (now.normalize() - pd.Timedelta(days=PRUNE_DAYS)).strftime("%Y-%m-%d")
    for sect in ("fixtures", "injuries"):
        cache[sect] = {k: v for k, v in cache[sect].items() if k >= cut}
    cache["lineups"] = {k: v for k, v in cache["lineups"].items() if (_utc(v.get("fetched_at")) or now) >= now - pd.Timedelta(days=PRUNE_DAYS)}
    cache["calls"] = {k: v for k, v in cache["calls"].items() if k >= cut}
    _save_cache(path, cache)
    rep["calls"], rep["remaining"] = bud.run, (cache.get("remaining") if cache.get("remaining_day") == bud.day else None)
    rep["status"] = (f"{rep['matched']} din {len(todo)} meciuri legate; loturi anunțate: {rep['with_lineup']}; meciuri cu absenți raportați: {rep['with_absent']}; "
                     f"cereri în această rulare: {bud.run}" + (f"; rămase azi: {rep['remaining']}" if rep["remaining"] is not None else ""))
    for line in summary_lines(rep):
        log(line)
    return info, rep


def summary_lines(rep: dict) -> list[str]:
    out = ["Loturi / accidentări (API-Football): " + rep.get("status", "?")]
    for e in (rep.get("errors") or [])[:5]:
        out.append("  eroare: " + e)
    if rep.get("unparsed"):
        out.append(f"  rânduri din API care n-au putut fi citite: {rep['unparsed']} (format diferit de cel așteptat?)")
    if rep.get("no_fixture"):
        out.append("  fără meci găsit în API: " + "; ".join(rep["no_fixture"][:5]) + (f" … +{len(rep['no_fixture']) - 5}" if len(rep["no_fixture"]) > 5 else ""))
    return out


def slim(rep: dict | None) -> dict | None:
    if not rep:
        return None
    return dict(status=rep.get("status"), calls=rep.get("calls"), remaining=rep.get("remaining"), matched=rep.get("matched", 0), with_lineup=rep.get("with_lineup", 0),
                with_absent=rep.get("with_absent", 0), unparsed=rep.get("unparsed", 0), errors=(rep.get("errors") or [])[:3], no_fixture=(rep.get("no_fixture") or [])[:5])


# ---------------------------------------------------------------------------
# folosirea în tabelul «cine ar putea marca»
# ---------------------------------------------------------------------------
def scorer_adjust(side: dict | None, pool) -> tuple[set, dict, dict]:
    """Pentru o echipă: (absenți = jucători din `pool` CONFIRMAȚI absenți, greutăți {jucător: multiplicator} pentru rezerve, stări {jucător: 'x' titular | 'b' rezervă | 'o' absent | 'd' incert}).
    Se folosește DOAR ce se potrivește strict cu numele din pool; un nume care nu se potrivește nu schimbă nimic (nu scot un marcator pentru că API-ul l-a scris altfel)."""
    absent: set = set()
    weights: dict = {}
    status: dict = {}
    if not side:
        return absent, weights, status
    pool = list(pool)
    for o in side.get("out") or []:
        p = match_player(o["n"], pool)
        if p is None:
            continue
        if o["kind"] in ("out", "susp"):
            absent.add(p)
            status[p] = "o"
        else:
            status.setdefault(p, "d")
    for x in side.get("xi") or []:
        p = match_player(x["n"], pool)
        if p is not None and p not in absent:
            status[p] = "x"
    xi_known = bool(side.get("xi"))
    if xi_known:
        for n in side.get("bench") or []:
            p = match_player(n, pool)
            if p is not None and p not in absent and status.get(p) != "x":
                weights[p] = BENCH_WEIGHT
                status[p] = "b"
    return absent, weights, status
