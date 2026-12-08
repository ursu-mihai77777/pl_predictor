"""
euro_fetch.py -- ține la zi CSV-ul european (Champions League / Europa League / Conference League) fără să-l completezi de mână.

Ce face (în ordine, la fiecare rulare a site-ului):
  1. `merge_shipped`: copia ta de lucru (`<PL_PREDICTOR_DIR>/europa.csv`) primește rândurile și scorurile din fișierul livrat cu codul
     (`europa_2026_27.csv`, verificat de mine din ≥2 surse) pe care nu le are încă; nu suprascrie niciodată un scor pe care îl are deja.
  2. `fetch_espn`: cere de la ESPN (endpoint public, neoficial, fără cheie) meciurile din fereastra [azi − 3 zile, azi + 14 zile].
  3. `apply_events`: potrivește fiecare meci ESPN cu un rând din CSV (aceeași competiție, aceleași două echipe, dată ±1 zi) și
       * completează scorul DOAR dacă rândul n-are scor și meciul e terminat în 90 de minute;
       * completează ora (CET) DOAR dacă rândul n-are oră;
       * dacă scorul ESPN diferă de al rândului: NU suprascrie, raportează conflict (CSV-ul verificat are prioritate);
       * un meci ESPN fără rând în CSV nu se adaugă (etapa și țara echipelor nu sunt sigure): apare în raport la «de adăugat».
  4. Orice eroare de rețea / format = raport onest în `report["fetch"]`; CSV-ul rămâne cum era. Nu se aruncă excepții spre `build_site`.

CE NU AM VERIFICAT: din mediul în care am scris codul nu pot ajunge la ESPN, deci formatul răspunsului e scris după cum îl cunosc eu
(events[].competitions[0].competitors[{homeAway, score, team.displayName}], events[].status.type.{state, completed, name}) și testat doar
pe răspunsuri-model construite de mine. Dacă ESPN schimbă formatul sau slug-ul unei competiții, raportul spune «0 evenimente» sau
«format neașteptat», nu ghicește. Slug-urile sunt în `ESPN_SLUGS` (uefa.champions e confirmat din documentația unui scraper public;
uefa.europa și uefa.europa.conf urmează aceeași convenție, neconfirmate).

Rulare de mână:   python euro_fetch.py --csv ~/pl_predictor_data/europa.csv --today 2026-11-26
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import european_cups as ec

COLUMNS = ["Date", "Time", "Competition", "Stage", "Home", "HomeCountry", "Away", "AwayCountry", "FTHG", "FTAG"]
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day}"
ESPN_SLUGS = {"CL": "uefa.champions", "EL": "uefa.europa", "ECL": "uefa.europa.conf"}
CET = ZoneInfo("Europe/Paris")                           # «ora de pe UEFA.com» din CSV = Europa Centrală (CET/CEST)
_EXTRA_TIME = re.compile(r"AET|PEN|EXTRA|SHOOT", re.I)   # prelungiri / penalty-uri: scorul ESPN nu mai e cel de la 90 de minute


# Nume pe care ESPN le scrie altfel decât CSV-ul (cheie = nume ESPN normalizat; valoare = cheia din CSV). Ghicite din cunoștințele mele,
# NEVERIFICATE pe răspunsuri reale ESPN: o greșeală aici doar ratează o potrivire (meciul apare în raport la «de adăugat»), nu inventează una.
ALIASES = {"fc copenhagen": "kobenhavn", "copenhagen": "kobenhavn", "red star belgrade": "crvena zvezda", "olympiacos": "olympiakos piraeus",
           "lyon": "olympique lyonnais", "marseille": "olympique marseille", "ferencvaros": "ferencvarosi tc", "ac milan": "milan",
           "hapoel beer sheva": "hapoel be er sheva", "hapoel beersheba": "hapoel be er sheva", "dynamo kyiv": "dynamo kyiv", "rapid vienna": "rapid wien",
           "slavia prague": "slavia praha", "sparta prague": "sparta praha", "viktoria plzen": "viktoria plzen", "pafos": "pafos", "fk crvena zvezda": "crvena zvezda",
           "inter milan": "inter", "gent": "gent", "kaa gent": "gent", "union st gilloise": "union saint gilloise", "royale union saint gilloise": "union saint gilloise",
           "paok": "paok", "paok salonika": "paok", "az": "az alkmaar", "heart of midlothian": "heart of midlothian", "hearts": "heart of midlothian",
           "bayern munich": "bayern munchen", "sporting lisbon": "sporting cp", "internazionale": "inter", "psv": "psv eindhoven", "man united": "manchester united", "man city": "manchester city", "psg": "paris saint germain",
           "nk celje": "celje", "kups": "kups kuopio", "kuopion palloseura": "kups kuopio", "universitatea craiova": "universitatea craiova", "u craiova 1948": "universitatea craiova"}


def _core(name: str) -> str:
    return ALIASES.get(ec._norm(name)) or ec._core_key(name)


def _same_club(a: str, b: str) -> bool:
    """Același club sub nume diferite: chei egale, sau cuvintele celui mai scurt (cel puțin unul de ≥4 litere) incluse în ale celuilalt."""
    ca, cb = _core(a), _core(b)
    if ca == cb:
        return True
    ta, tb = set(ca.split()), set(cb.split())
    small, big = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return bool(small) and small <= big and max(len(t) for t in small) >= 4


same_club = _same_club                                   # numele public (îl folosește și odds_api.py)


def read_rows(path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [{c: (r.get(c) or "").strip() for c in COLUMNS} for r in csv.DictReader(f)]


def write_rows(path, rows: list[dict]) -> None:
    rows = sorted(rows, key=lambda r: (r["Date"], r["Competition"], r["Time"] or "99:99", r["Home"]))
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _has_score(r: dict) -> bool:
    return r["FTHG"] != "" and r["FTAG"] != ""


def _pair_key(r: dict) -> tuple:
    return (r["Competition"], _core(r["Home"]), _core(r["Away"]))


def duplicate_pairs(rows: list[dict]) -> list[str]:
    """În faza de ligă fiecare pereche se joacă o singură dată: aceeași pereche de două ori = amânare nemarcată sau rând dublat."""
    seen: dict[tuple, list[str]] = {}
    for r in rows:
        if "match" in r["Stage"].lower():
            seen.setdefault(_pair_key(r), []).append(r["Date"])
    return [f"{k[0]} {k[1]} – {k[2]}: {', '.join(v)}" for k, v in seen.items() if len(v) > 1]


# ---------------------------------------------------------------- 1. fișierul livrat -> copia de lucru
def merge_shipped(work_path, shipped_path) -> dict:
    """Aduce în copia de lucru ce are fișierul livrat și îi lipsește. Nu schimbă niciodată un scor existent în copia de lucru."""
    work_path, shipped_path = Path(work_path), Path(shipped_path)
    rep = dict(created=False, added=0, filled_scores=0, filled_times=0, conflicts=[], duplicates=[])
    if not shipped_path.exists():
        return rep
    if not work_path.exists():
        work_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shipped_path, work_path)
        rep["created"] = True
        rep["added"] = len(read_rows(work_path))
        return rep
    work, ship = read_rows(work_path), read_rows(shipped_path)
    idx = {(r["Date"],) + _pair_key(r): r for r in work}
    changed = False
    for s in ship:
        k = (s["Date"],) + _pair_key(s)
        w = idx.get(k)
        if w is None:
            work.append(dict(s))
            idx[k] = work[-1]
            rep["added"] += 1
            changed = True
            continue
        if _has_score(s):
            if not _has_score(w):
                w["FTHG"], w["FTAG"] = s["FTHG"], s["FTAG"]
                rep["filled_scores"] += 1
                changed = True
            elif (w["FTHG"], w["FTAG"]) != (s["FTHG"], s["FTAG"]):
                rep["conflicts"].append(f"{s['Date']} {s['Home']} – {s['Away']}: copia ta {w['FTHG']}-{w['FTAG']}, fișierul livrat {s['FTHG']}-{s['FTAG']} (am păstrat-o pe a ta)")
        if s["Time"] and not w["Time"]:
            w["Time"] = s["Time"]
            rep["filled_times"] += 1
            changed = True
    rep["duplicates"] = duplicate_pairs(work)
    if changed:
        write_rows(work_path, work)
    return rep


# ---------------------------------------------------------------- 2. ESPN
def _http_get(url: str, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (tabloul-zilei; +football predictor)", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:                      # noqa: S310 (URL fix, https)
        return json.loads(resp.read().decode("utf-8"))


def parse_events(comp: str, payload: dict) -> tuple[list[dict], list[str]]:
    """Din răspunsul ESPN -> [{comp, home, away, kickoff_utc, state, completed, status_name, hg, ag}], + lista problemelor de format."""
    out, problems = [], []
    if not isinstance(payload, dict) or "events" not in payload:
        return [], ["răspuns fără cheia «events»"]
    for ev in payload.get("events") or []:
        try:
            c = ev["competitions"][0]
            home = next(x for x in c["competitors"] if x.get("homeAway") == "home")
            away = next(x for x in c["competitors"] if x.get("homeAway") == "away")
            st = (ev.get("status") or c.get("status") or {}).get("type") or {}
            when = datetime.fromisoformat(ev["date"].replace("Z", "+00:00"))                      # «2026-11-26T17:45Z» (UTC)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)

            def sc(x):
                v = str(x.get("score", "")).strip()
                return int(v) if re.fullmatch(r"\d+", v) else None
            out.append(dict(comp=comp, home=home["team"]["displayName"], away=away["team"]["displayName"], kickoff_utc=when.astimezone(timezone.utc),
                            state=st.get("state", ""), completed=bool(st.get("completed")), status_name=st.get("name", ""), hg=sc(home), ag=sc(away)))
        except (KeyError, StopIteration, ValueError, TypeError, IndexError) as ex:
            problems.append(f"eveniment cu format neașteptat ({type(ex).__name__}: {str(ex)[:60]})")
    return out, problems


def fetch_espn(today, days_back=3, days_ahead=14, comps=("CL", "EL", "ECL"), get=_http_get, log=print) -> tuple[list[dict], dict]:
    """O cerere pe zi și competiție. După 3 erori de rețea la rând pentru o competiție, renunț la ea (raportat)."""
    today = date.fromisoformat(str(today)[:10])
    events, rep = [], {}
    for comp in comps:
        slug = ESPN_SLUGS[comp]
        r = dict(slug=slug, requests=0, errors=[], events=0, problems=[])
        fails = 0
        for k in range(-days_back, days_ahead + 1):
            day = (today + timedelta(days=k)).strftime("%Y%m%d")
            r["requests"] += 1
            try:
                evs, prob = parse_events(comp, get(ESPN_URL.format(slug=slug, day=day)))
                fails = 0
                events += evs
                r["events"] += len(evs)
                r["problems"] += prob
            except Exception as ex:                                                   # rețea, JSON, timeout: raportat, nu fatal
                fails += 1
                r["errors"].append(f"{day}: {type(ex).__name__}: {str(ex)[:80]}")
                if fails >= 3:
                    r["errors"].append("m-am oprit după 3 erori la rând")
                    break
        rep[comp] = r
    # aceeași competiție/zi poate fi întoarsă de două ori (dacă ESPN ignoră parametrul dates): deduplicare
    seen, uniq = set(), []
    for e in events:
        k = (e["comp"], _core(e["home"]), _core(e["away"]), e["kickoff_utc"])
        if k not in seen:
            seen.add(k)
            uniq.append(e)
    return uniq, rep


# ---------------------------------------------------------------- 3. potrivire
def apply_events(rows: list[dict], events: list[dict]) -> dict:
    rep = dict(matched=0, weak=[], filled_scores=0, filled_times=0, conflicts=[], time_diffs=[], needs_review=[], live=0, to_add=[], ambiguous=[])
    for e in events:
        loc = e["kickoff_utc"].astimezone(CET)
        near = [(r, abs((date.fromisoformat(r["Date"]) - loc.date()).days)) for r in rows if r["Competition"] == e["comp"]]
        cands = [r for r, dd in near if dd <= 1 and _same_club(e["home"], r["Home"]) and _same_club(e["away"], r["Away"])]
        if not cands:
            # o singură echipă recunoscută, aceeași zi, aceeași orientare (gazdă cu gazdă / oaspete cu oaspete): nume diferit la cealaltă; raportat ca «potrivire slabă»
            cands = [r for r, dd in near if dd == 0 and (_same_club(e["home"], r["Home"]) != _same_club(e["away"], r["Away"]))]
            if len(cands) == 1:
                rep["weak"].append(f"{cands[0]['Date']} {e['comp']}: ESPN «{e['home']} – {e['away']}» = CSV «{cands[0]['Home']} – {cands[0]['Away']}»")
            else:
                cands = []
        if len(cands) > 1:
            rep["ambiguous"].append(f"{e['comp']} {e['home']} – {e['away']} ({loc.date()}): {len(cands)} rânduri posibile, nu ating nimic")
            continue
        if not cands:
            if e["state"] in ("pre", "in", "post"):
                rep["to_add"].append(f"{e['comp']} {loc.date()} {loc:%H:%M} {e['home']} – {e['away']}" + (f" ({e['hg']}-{e['ag']})" if e["completed"] and e["hg"] is not None else ""))
            continue
        r = cands[0]
        rep["matched"] += 1
        hhmm = f"{loc:%H:%M}"
        if not r["Time"]:
            r["Time"] = hhmm
            rep["filled_times"] += 1
        elif r["Time"] != hhmm:
            rep["time_diffs"].append(f"{r['Date']} {r['Home']} – {r['Away']}: CSV {r['Time']}, ESPN {hhmm} (am păstrat ora din CSV)")
        if e["state"] == "in":
            rep["live"] += 1
        if not (e["state"] == "post" and e["completed"]) or e["hg"] is None or e["ag"] is None:
            continue
        if _EXTRA_TIME.search(e["status_name"]):
            rep["needs_review"].append(f"{r['Date']} {r['Home']} – {r['Away']}: terminat cu prelungiri/penalty-uri ({e['hg']}-{e['ag']} la ESPN); scorul de la 90 de minute trebuie pus de mână")
            continue
        if not _has_score(r):
            r["FTHG"], r["FTAG"] = str(e["hg"]), str(e["ag"])
            rep["filled_scores"] += 1
        elif (r["FTHG"], r["FTAG"]) != (str(e["hg"]), str(e["ag"])):
            rep["conflicts"].append(f"{r['Date']} {r['Home']} – {r['Away']}: CSV {r['FTHG']}-{r['FTAG']}, ESPN {e['hg']}-{e['ag']} (am păstrat CSV-ul)")
    return rep


# ---------------------------------------------------------------- tot
def update(work_path, shipped_path=None, today=None, days_back=3, days_ahead=14, get=_http_get, fetch=True, log=print) -> dict:
    """Pasii 1-3. Întoarce raportul; nu aruncă excepții de rețea. `fetch=False`: doar pasul 1 (fără rețea)."""
    today = date.fromisoformat(str(today)[:10]) if today else date.today()
    work_path = Path(work_path)
    rep = dict(path=str(work_path), today=str(today), merge=None, fetch=None, apply=None, ok=False, notes=[])
    try:
        rep["merge"] = merge_shipped(work_path, shipped_path) if shipped_path else None
    except Exception as ex:
        rep["notes"].append(f"îmbinarea cu fișierul livrat a eșuat: {type(ex).__name__}: {ex}")
    if not work_path.exists():
        rep["notes"].append("nu există niciun CSV european de actualizat")
        return rep
    if not fetch:
        rep["ok"] = True
        return rep
    events, frep = fetch_espn(today, days_back, days_ahead, get=get, log=log)
    rep["fetch"] = frep
    if not events:
        rep["notes"].append("ESPN n-a întors niciun meci (rețea blocată, slug greșit sau nicio etapă în fereastră): CSV-ul a rămas cum era")
        return rep
    rows = read_rows(work_path)
    arep = apply_events(rows, events)
    rep["apply"] = arep
    if arep["filled_scores"] or arep["filled_times"]:
        write_rows(work_path, rows)
    rep["missing_results"] = [f"{r['Date']} {r['Competition']} {r['Home']} – {r['Away']}" for r in rows if r["Date"] < str(today) and not _has_score(r)]
    rep["ok"] = True
    return rep


def summary_lines(rep: dict) -> list[str]:
    """Rânduri de jurnal în română, fără ocolișuri: ce s-a făcut și ce n-a mers."""
    L = []
    m = rep.get("merge")
    if m:
        L.append(f"CSV european ({rep['path']}): " + ("creat din fișierul livrat" if m["created"] else "îmbinat cu fișierul livrat") +
                 f" (+{m['added']} rânduri, +{m['filled_scores']} scoruri, +{m['filled_times']} ore)")
        L += [f"  CONFLICT cu fișierul livrat: {c}" for c in m["conflicts"]]
        L += [f"  POSIBIL DUBLU: {d}" for d in m["duplicates"]]
    f = rep.get("fetch")
    if f:
        for comp, r in f.items():
            L.append(f"ESPN {comp} ({r['slug']}): {r['events']} meciuri în {r['requests']} cereri" + (f"; {len(r['errors'])} erori, prima: {r['errors'][0]}" if r["errors"] else "") +
                     (f"; {len(r['problems'])} evenimente cu format neașteptat" if r["problems"] else ""))
    a = rep.get("apply")
    if a:
        L += [f"  POTRIVIRE SLABĂ (o singură echipă recunoscută, verifică numele): {w}" for w in a["weak"][:12]]
        L.append(f"  potrivite {a['matched']}, scoruri completate {a['filled_scores']}, ore completate {a['filled_times']}, în desfășurare {a['live']}")
        for k, lab in (("conflicts", "CONFLICT scor"), ("needs_review", "DE VERIFICAT"), ("time_diffs", "ORĂ DIFERITĂ"), ("ambiguous", "AMBIGUU"), ("to_add", "DE ADĂUGAT de mână (nu e în CSV)")):
            L += [f"  {lab}: {x}" for x in a[k][:12]]
            if len(a[k]) > 12:
                L.append(f"  ... încă {len(a[k]) - 12} la «{lab}»")
    mr = rep.get("missing_results") or []
    if mr:
        L.append(f"  ATENȚIE: {len(mr)} meciuri din CSV sunt în trecut și n-au scor (nici la ESPN): " + "; ".join(mr[:6]) + (" ..." if len(mr) > 6 else ""))
    L += [f"  NOTĂ: {n}" for n in rep.get("notes", [])]
    return L


def slim(rep: dict | None) -> dict | None:
    """Rezumatul mic care ajunge în pagină (`meta.euro_fetch`)."""
    if not rep:
        return None
    a, m, f = rep.get("apply") or {}, rep.get("merge") or {}, rep.get("fetch") or {}
    return dict(ok=bool(rep.get("ok")), fetched=bool(f), events=sum(r["events"] for r in f.values()), errors=sum(len(r["errors"]) for r in f.values()),
                added_rows=m.get("added", 0), filled_scores=a.get("filled_scores", 0) + m.get("filled_scores", 0), filled_times=a.get("filled_times", 0) + m.get("filled_times", 0),
                to_add=len(a.get("to_add", [])), needs_review=len(a.get("needs_review", [])), conflicts=len(a.get("conflicts", [])) + len(m.get("conflicts", [])),
                weak=len(a.get("weak", [])), missing=len(rep.get("missing_results", [])), notes=list(rep.get("notes", []))[:3])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="copia de lucru (se creează din fișierul livrat dacă lipsește)")
    ap.add_argument("--shipped", default=str(Path(__file__).resolve().parent / "europa_2026_27.csv"))
    ap.add_argument("--today", default=None)
    ap.add_argument("--no-fetch", action="store_true", help="doar îmbinarea cu fișierul livrat, fără rețea")
    a = ap.parse_args()
    rep = update(a.csv, a.shipped, a.today, fetch=not a.no_fetch)
    print("\n".join(summary_lines(rep)))


if __name__ == "__main__":
    main()
