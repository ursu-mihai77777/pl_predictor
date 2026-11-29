"""
odds_api.py -- cotele pentru Champions / Europa / Conference League de la The Odds API (https://the-odds-api.com), planul gratuit.

De ce: pentru cele 5 campionate cotele vin gratuit de la football-data.co.uk (`odds_data.fetch_current_odds`); pentru cupele europene n-am o sursă
gratuită de cote istorice, dar The Odds API dă cotele MECIURILOR VIITOARE (nu istoricul) și are plan gratuit. Cu ele, `market_base.apply_market` poate
pune piața ca bază și pentru cupe, iar `odds_data.update_odds_log` le înregistrează înainte de meci (CLV, comparația model–piață pe predicții reale).

Ce am verificat în documentația lor (the-odds-api.com/liveapi/guides/v4): adresa `GET /v4/sports/{sport}/odds/?apiKey&regions&markets&oddsFormat`,
structura răspunsului (`bookmakers[].markets[].outcomes[]` cu `name`, `price`, `point`), costul = piețe × regiuni pe apel, antetele `x-requests-remaining`
/ `x-requests-used` / `x-requests-last`, apelul `/v4/sports` care nu consumă credite, cheile `soccer_uefa_champs_league`, `soccer_uefa_europa_league`,
`soccer_uefa_europa_conference_league`. Ce NU am putut verifica: din sandbox nu pot ajunge la api.the-odds-api.com, deci codul e testat pe răspunsuri
construite de mine în formatul documentat, NU pe răspunsuri reale; numele cluburilor pot fi scrise altfel decât în registrul meu (meciul rămâne atunci fără cote
și apare în raport), iar numele rezultatului «egal» la 1X2 (aici «Draw») e din ce știu, nu din documentație; îl recunosc și ca «orice nume care nu e echipă».

Credite: 1 per piață și regiune, deci `h2h,totals` pe regiunea `eu` = 2 credite pe sport și pe apel. Ca să nu le irosesc: (1) apelez doar sporturile care
au meci în următoarele `HORIZON_DAYS` zile, (2) refolosesc ultimul răspuns dacă e mai nou de `MIN_AGE_H` ore, (3) nu apelez deloc sub `MIN_REMAINING` credite
rămase, (4) un apel eșuat folosește ultimul răspuns salvat (cel mult `STALE_MAX_H` ore) și spune asta. Cheia nu apare niciodată în mesaje.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import euro_fetch as ef
import odds_data as od

BASE = "https://api.the-odds-api.com/v4"
SPORT_KEYS = {"CL": "soccer_uefa_champs_league", "EL": "soccer_uefa_europa_league", "ECL": "soccer_uefa_europa_conference_league"}
REGIONS = "eu"
MARKETS = "h2h,totals"
HORIZON_DAYS = 3             # apelez un sport doar dacă are meci în următoarele atâtea zile
MIN_AGE_H = 8.0              # sub atâtea ore de la ultimul apel reiau răspunsul salvat
STALE_MAX_H = 36.0           # un apel eșuat poate folosi răspunsul salvat doar dacă e mai nou de atât
MIN_REMAINING = 15           # sub atâtea credite rămase nu mai apelez
CACHE_NAME = "odds_api_cache.json"
MAX_OVERROUND = 0.25         # o cotă mediană cu marja peste 25% nu e o piață 1X2 normală: o ignor


class OddsApiError(RuntimeError):
    pass


def _scrub(text: str, key: str | None) -> str:
    return text.replace(key, "***") if key else text


def _iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%MZ")


def _utc(text) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(text)
        t = t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t
        return t
    except Exception:
        return None


# ---------------------------------------------------------------------------
# răspunsul API -> evenimente simple
# ---------------------------------------------------------------------------
def parse_events(payload) -> list[dict]:
    """Lista de evenimente din răspunsul JSON -> [{id, t (UTC ISO), home, away, books:[{key, h2h:[1,X,2]|None, ou:[Peste,Sub]|None}]}].
    Un eveniment fără nicio casă cu 1X2 complet e păstrat (books gol), ca să se vadă în raport. Cote ≤ 1 sau lipsă = piața respectivă lipsește."""
    out = []
    if not isinstance(payload, list):
        raise OddsApiError("răspuns neașteptat (nu e o listă de evenimente)")
    for ev in payload:
        if not isinstance(ev, dict):
            continue
        home, away = str(ev.get("home_team") or ""), str(ev.get("away_team") or "")
        t = _utc(ev.get("commence_time"))
        if not home or not away or t is None:
            continue
        books = []
        for b in ev.get("bookmakers") or []:
            h2h, ou = None, None
            for mk in b.get("markets") or []:
                outs = mk.get("outcomes") or []
                if mk.get("key") == "h2h":
                    price = {str(o.get("name")): o.get("price") for o in outs}
                    ph, pa = price.get(home), price.get(away)
                    pd_ = price.get("Draw")
                    if pd_ is None:                                      # «egalul» = singurul rezultat care nu e o echipă
                        rest = [v for k, v in price.items() if k not in (home, away)]
                        pd_ = rest[0] if len(rest) == 1 else None
                    if all(isinstance(x, (int, float)) and x > 1.0 for x in (ph, pd_, pa)):
                        h2h = [float(ph), float(pd_), float(pa)]
                elif mk.get("key") == "totals":
                    over = next((o.get("price") for o in outs if str(o.get("name")).lower() == "over" and o.get("point") == 2.5), None)
                    under = next((o.get("price") for o in outs if str(o.get("name")).lower() == "under" and o.get("point") == 2.5), None)
                    if all(isinstance(x, (int, float)) and x > 1.0 for x in (over, under)):
                        ou = [float(over), float(under)]
            if h2h or ou:
                books.append(dict(key=str(b.get("key") or b.get("title") or "?"), h2h=h2h, ou=ou))
        out.append(dict(id=str(ev.get("id") or ""), t=_iso(t), home=home, away=away, books=books))
    return out


def consensus(ev: dict, method: str = "power") -> dict | None:
    """Cotele unui eveniment = MEDIANA fiecărei cote între casele returnate (rezistentă la o casă cu o cotă ciudată), apoi marja scoasă cu `method`.
    Întoarce {o, p, m, ou, po, src, n_books} sau None dacă nicio casă n-are 1X2 complet sau marja medianei e nerezonabilă."""
    h = [b["h2h"] for b in ev["books"] if b.get("h2h")]
    if not h:
        return None
    o = [float(np.median([x[i] for x in h])) for i in range(3)]
    mg = float(od.overround(o)[0])
    if not (-0.02 <= mg <= MAX_OVERROUND):
        return None
    item = dict(o=o, p=[float(x) for x in od.devig(o, method)[0]], m=mg, ou=None, po=None, n_books=len(h),
                src=f"The Odds API, mediana a {len(h)} case" if len(h) > 1 else "The Odds API, 1 casă")
    u = [b["ou"] for b in ev["books"] if b.get("ou")]
    if u:
        ou = [float(np.median([x[0] for x in u])), float(np.median([x[1] for x in u]))]
        if od.overround(ou)[0] <= MAX_OVERROUND:
            item["ou"], item["po"] = ou, float(od.devig(ou, method)[0][0])
    return item


# ---------------------------------------------------------------------------
# legarea de meciurile din pagină
# ---------------------------------------------------------------------------
def match_events(events_by_comp: dict[str, list[dict]], matches: list[dict], method: str = "power", tol_days: int = 1) -> tuple[dict, dict]:
    """Pentru fiecare meci (dict cu `id`, `date`, `comp`, `hn`, `an` = numele gazdei și oaspetelui) caută evenimentul din aceeași competiție, cu data la
    cel mult `tol_days` zile și AMBELE nume potrivite (gazdă cu gazdă). Gazdă și oaspete inversate NU se potrivesc (alt meci sau altă ordine: nu ghicesc).
    Întoarce ({id: mkt}, raport {matched, no_event: [ "data comp gazdă – oaspete" ], swapped, unmatched_events})."""
    mk, used = {}, set()
    rep = dict(matched=0, no_event=[], swapped=[], unmatched_events=[])
    for m in matches:
        evs = events_by_comp.get(m["comp"]) or []
        d = pd.Timestamp(m["date"]).normalize()
        found, swapped = None, False
        for k, ev in enumerate(evs):
            if (m["comp"], k) in used:
                continue
            t = _utc(ev["t"])
            if t is None or abs((t.normalize() - d).days) > tol_days:
                continue
            if ef.same_club(ev["home"], m["hn"]) and ef.same_club(ev["away"], m["an"]):
                found = (k, ev)
                break
            if ef.same_club(ev["home"], m["an"]) and ef.same_club(ev["away"], m["hn"]):
                swapped = True
        if found is None:
            (rep["swapped"] if swapped else rep["no_event"]).append(f"{m['date']} {m['comp']} {m['hn']} – {m['an']}")
            continue
        item = consensus(found[1], method)
        if item is None:
            rep["no_event"].append(f"{m['date']} {m['comp']} {m['hn']} – {m['an']} (fără cote 1X2 utilizabile)")
            continue
        used.add((m["comp"], found[0]))
        item["asof"] = None
        mk[m["id"]] = item
        rep["matched"] += 1
    for comp, evs in events_by_comp.items():
        for k, ev in enumerate(evs):
            if (comp, k) not in used:
                rep["unmatched_events"].append(f"{ev['t'][:10]} {comp} {ev['home']} – {ev['away']}")
    return mk, rep


# ---------------------------------------------------------------------------
# apel + salvare
# ---------------------------------------------------------------------------
def fetch_sport(sport_key: str, api_key: str, regions: str = REGIONS, markets: str = MARKETS, get=None, timeout: int = 30) -> tuple[list[dict], dict]:
    """Un apel pentru un sport. Întoarce (evenimente, {remaining, used, last}). Orice eșec -> OddsApiError cu mesajul curățat de cheie."""
    if get is None:
        import requests
        get = requests.get
    try:
        r = get(f"{BASE}/sports/{sport_key}/odds/", params=dict(apiKey=api_key, regions=regions, markets=markets, oddsFormat="decimal", dateFormat="iso"), timeout=timeout)
    except Exception as ex:
        raise OddsApiError(f"apelul a eșuat ({type(ex).__name__}): {_scrub(str(ex), api_key)[:160]}") from None
    if r.status_code != 200:
        why = {401: "cheie invalidă sau credite epuizate", 422: "parametri respinși", 429: "prea multe cereri"}.get(r.status_code, "")
        raise OddsApiError(f"HTTP {r.status_code}" + (f" ({why})" if why else "") + f": {_scrub(str(getattr(r, 'text', ''))[:120], api_key)}")
    hdr = getattr(r, "headers", {}) or {}

    def num(k):
        try:
            return int(float(hdr.get(k)))
        except (TypeError, ValueError):
            return None
    try:
        events = parse_events(r.json())
    except OddsApiError:
        raise
    except Exception as ex:
        raise OddsApiError(f"răspuns care nu e JSON valid ({type(ex).__name__})") from None
    return events, dict(remaining=num("x-requests-remaining"), used=num("x-requests-used"), last=num("x-requests-last"))


def _load_cache(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def _save_cache(path: Path, cache: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(cache, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass                                                           # cache-ul e un bonus: lipsa lui nu strică nimic


def cup_odds(matches: list[dict], api_key: str | None, cache_dir=None, now=None, method: str = "power", get=None, log=print,
             min_age_h: float = MIN_AGE_H, horizon_days: int = HORIZON_DAYS, regions: str = REGIONS, markets: str = MARKETS) -> tuple[dict, dict]:
    """Cotele meciurilor de cupă NEJUCATE din `matches` (dict-uri cu id, date, comp, hn, an, played). Întoarce ({id: mkt}, raport).
    Fără cheie: ({}, {"status": "fără cheie"}). Raportul: status, per sport {source: api|cache|stale-cache|skipped|error, age_h, events, note},
    credite rămase, evenimente nepotrivite."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    rep: dict = dict(status="", sports={}, remaining=None)
    if not api_key:
        rep["status"] = "fără cheie (ODDS_API_KEY): cotele pentru cupe nu se descarcă"
        return {}, rep
    path = Path(cache_dir) / CACHE_NAME if cache_dir else None
    cache = _load_cache(path) if path else {}
    horizon = now.normalize() + pd.Timedelta(days=horizon_days)
    todo: dict[str, list[dict]] = {}
    for m in matches:
        if m["comp"] in SPORT_KEYS and not m.get("played") and pd.Timestamp(m["date"]) >= now.normalize() - pd.Timedelta(days=1):
            todo.setdefault(m["comp"], []).append(m)
    events_by_comp: dict[str, list[dict]] = {}
    for comp in SPORT_KEYS:
        ms = todo.get(comp)
        sp = rep["sports"][comp] = dict(source="skipped", age_h=None, events=0, note="")
        entry = cache.get(comp) or {}
        age = None
        ft = _utc(entry.get("fetched_at")) if entry else None
        if ft is not None:
            age = round(float((now - ft).total_seconds() / 3600.0), 1)
        if not ms:                                                      # niciun meci de jucat din această competiție: nu e nimic de legat, nu apelez
            continue
        soon = [m for m in ms if pd.Timestamp(m["date"]) <= horizon]
        fresh = entry and age is not None and age < min_age_h
        low = entry.get("remaining") is not None and entry["remaining"] < MIN_REMAINING
        if fresh or (not soon) or low:
            if entry and age is not None and age <= STALE_MAX_H:
                events_by_comp[comp] = entry.get("events", [])
                sp.update(source="cache", age_h=age, events=len(events_by_comp[comp]),
                          note=("sub " + str(MIN_REMAINING) + " credite rămase: nu mai apelez" if low and not fresh else ("nu e încă timpul unui apel nou" if fresh else "meciurile sunt la peste " + str(horizon_days) + " zile")))
            else:
                sp.update(source="skipped", note=("sub " + str(MIN_REMAINING) + " credite rămase" if low else "meciurile sunt la peste " + str(horizon_days) + " zile"))
            continue
        try:
            evs, meta = fetch_sport(SPORT_KEYS[comp], api_key, regions, markets, get=get)
            cache[comp] = dict(fetched_at=_iso(now), events=evs, remaining=meta["remaining"])
            events_by_comp[comp] = evs
            sp.update(source="api", age_h=0.0, events=len(evs), note=f"credite rămase: {meta['remaining']}" if meta["remaining"] is not None else "")
            if meta["remaining"] is not None:
                rep["remaining"] = meta["remaining"]
        except OddsApiError as ex:
            if entry and age is not None and age <= STALE_MAX_H:
                events_by_comp[comp] = entry.get("events", [])
                sp.update(source="stale-cache", age_h=age, events=len(events_by_comp[comp]), note=f"apel eșuat ({ex}); folosesc răspunsul de acum {age} h")
            else:
                sp.update(source="error", note=str(ex))
    if path and cache:
        _save_cache(path, cache)
    allm = [m for ms in todo.values() for m in ms]
    mk, mrep = match_events(events_by_comp, allm, method)
    for comp, sp in rep["sports"].items():                                 # cât de vechi e răspunsul din care a venit fiecare cotă
        for m in todo.get(comp, []):
            if m["id"] in mk:
                mk[m["id"]]["asof"] = (_iso(now - pd.Timedelta(hours=sp["age_h"])) if sp["age_h"] is not None else None)
                if sp["source"] in ("cache", "stale-cache") and sp["age_h"]:
                    mk[m["id"]]["src"] += f" · acum {sp['age_h']:.0f} h"
    rep.update(matched=mrep["matched"], no_event=mrep["no_event"], swapped=mrep["swapped"], unmatched_events=mrep["unmatched_events"][:20])
    if rep["remaining"] is None:
        left = [c.get("remaining") for c in cache.values() if c.get("remaining") is not None]
        rep["remaining"] = min(left) if left else None
    n_need = sum(len(v) for v in todo.values())
    rep["status"] = f"{mrep['matched']} din {n_need} meciuri de cupă au cote" + (f"; credite rămase: {rep['remaining']}" if rep["remaining"] is not None else "")
    for line in summary_lines(rep):
        log(line)
    return mk, rep


def summary_lines(rep: dict) -> list[str]:
    out = ["Cote cupe (The Odds API): " + rep.get("status", "?")]
    for comp, sp in (rep.get("sports") or {}).items():
        if sp["source"] != "skipped" or sp["note"]:
            out.append(f"  {comp}: {sp['source']}" + (f", {sp['events']} evenimente" if sp["events"] else "") + (f" ({sp['note']})" if sp["note"] else ""))
    for k, title in (("no_event", "fără cote găsite"), ("swapped", "gazdă/oaspete inversați (sărite)")):
        if rep.get(k):
            out.append(f"  {title}: " + "; ".join(rep[k][:6]) + (f" … +{len(rep[k]) - 6}" if len(rep[k]) > 6 else ""))
    return out


def slim(rep: dict | None) -> dict | None:
    """Raportul scurt pus în pagină (fără liste lungi)."""
    if not rep:
        return None
    return dict(status=rep.get("status"), remaining=rep.get("remaining"), matched=rep.get("matched", 0),
                sports={k: dict(source=v["source"], age_h=v["age_h"], events=v["events"], note=v["note"]) for k, v in (rep.get("sports") or {}).items()},
                no_event=(rep.get("no_event") or [])[:8], swapped=(rep.get("swapped") or [])[:5])
