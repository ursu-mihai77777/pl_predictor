"""
probe_sources.py — verifică ce date GRATUITE există REAL pentru Champions League,
Europa League și Conference League, înainte să construim ceva pe ele.

DE CE EXISTĂ: sandbox-ul meu nu poate ajunge la NICIUN API de fotbal (doar la
GitHub/PyPI), deci nu pot testa live nicio sursă. Pentru Premier League am
corectat mereu pe baza erorilor reale din Colab; aici, în loc să construiesc
orb pe 3 competiții și să descoperim problemele pe rând, rulezi tu o dată
scriptul ăsta (~2 minute) și îmi trimiți `probe_report.txt`. Din el aflu exact
ce sursă dă ce, fără presupuneri.

Rulare (Colab sau local):
    pip install requests
    export FOOTBALL_DATA_ORG_KEY="cheia_ta"        # opțional, dar recomandat
    export API_FOOTBALL_KEY="cheia_ta"             # opțional (doar dacă ai cont)
    python probe_sources.py

NU tipărește și NU salvează cheile. Scrie `probe_report.txt` lângă script.
"""
from __future__ import annotations

import datetime as dt
import os
import re
import time

import requests

TIMEOUT = 25
UA = {"User-Agent": "Mozilla/5.0 (probe_sources.py)"}
# potrivire pe NUMELE COMPLET al competiției: «Championship» (liga a 2-a engleză) și «European Championship» conțin «champions»,
# iar prima variantă a scriptului le-a luat drept Champions League (raportul din 2026-10-24).
COMP_RE = re.compile(r"\b(champions|europa|conference) league\b", re.I)

# slug-urile ESPN și ID-urile TheSportsDB/API-Football de mai jos sunt din
# memorie/căutări, NU verificate live de mine -- exact pentru asta rulezi scriptul.
ESPN_SLUGS = {"CL": "uefa.champions", "EL": "uefa.europa", "ECL": "uefa.europa.conf"}
SPORTSDB_IDS = {"CL": 4480, "EL": 4481, "ECL": 5071}
APIFOOTBALL_IDS = {"CL": 2, "EL": 3, "ECL": 848}

REPORT: list[str] = []
SUMMARY: dict[str, dict[str, str]] = {}


def say(msg: str = "") -> None:
    print(msg)
    REPORT.append(msg)


def section(title: str) -> None:
    say("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def mark(source: str, comp: str, text: str) -> None:
    SUMMARY.setdefault(source, {})[comp] = text


def _get(url: str, headers: dict | None = None, params: dict | None = None):
    """Întoarce (status_code, json_sau_None, text_scurt_sau_eroare). Nu ridică excepții."""
    try:
        r = requests.get(url, headers={**UA, **(headers or {})}, params=params, timeout=TIMEOUT)
    except Exception as exc:  # rețea, DNS, TLS, timeout
        return None, None, f"EXCEPȚIE: {type(exc).__name__}: {str(exc)[:160]}"
    try:
        data = r.json()
    except Exception:
        data = None
    return r.status_code, data, (r.text or "")[:200].replace("\n", " ")


# ---------------------------------------------------------------------------
def probe_football_data_org() -> None:
    section("1) football-data.org (cheie gratuită)")
    key = os.environ.get("FOOTBALL_DATA_ORG_KEY")
    if not key:
        say("FOOTBALL_DATA_ORG_KEY nu e setată -- sar peste (setează-o și rulează din nou).")
        for c in ("CL", "EL", "ECL", "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"):
            mark("football-data.org", c, "netestat (fără cheie)")
        return
    h = {"X-Auth-Token": key}
    code, data, txt = _get("https://api.football-data.org/v4/competitions", headers=h)
    say(f"GET /v4/competitions -> status={code}")
    if code != 200 or not isinstance(data, dict):
        say(f"  eșec: {txt}")
        for c in ("CL", "EL", "ECL", "Premier League", "La Liga", "Serie A", "Bundesliga", "Ligue 1"):
            mark("football-data.org", c, f"EȘEC /competitions ({code})")
        return
    comps = data.get("competitions", [])
    say(f"  {len(comps)} competiții vizibile pentru cheia ta. Cele europene de cupă:")
    matched = []
    for c in comps:
        if COMP_RE.search(c.get("name", "")):
            matched.append(c)
            say(f"   - code={c.get('code')!r} name={c.get('name')!r} plan={c.get('plan')!r} "
                f"sezon_curent={(c.get('currentSeason') or {}).get('startDate')}..{(c.get('currentSeason') or {}).get('endDate')}")
    if not matched:
        say("  NICIO competiție europeană de cupă în lista cheii tale.")
    labels = {"champions league": "CL", "europa league": "EL", "conference league": "ECL"}
    found = set()
    for c in matched:
        name = c.get("name", "").lower()
        lab = next((v for k, v in labels.items() if k in name), None)
        if lab is None:
            continue
        found.add(lab)
        time.sleep(6.5)  # planul gratuit: 10 cereri/minut
        cc, d, t = _get(f"https://api.football-data.org/v4/competitions/{c['code']}/matches", headers=h)
        if cc == 200 and isinstance(d, dict):
            ms = d.get("matches", [])
            by = {}
            for m in ms:
                by[m.get("status")] = by.get(m.get("status"), 0) + 1
            scored = sum(1 for m in ms if (m.get("score", {}).get("fullTime", {}) or {}).get("home") is not None)
            say(f"  {lab} ({c['code']}): {len(ms)} meciuri în sezonul curent, pe status: {by}, cu scor: {scored}")
            mark("football-data.org", lab, f"OK, {len(ms)} meciuri, {scored} cu scor")
            fin = next((m for m in ms if m.get("status") == "FINISHED"), None)
            if fin:
                time.sleep(6.5)
                mc, md, mt = _get(f"https://api.football-data.org/v4/matches/{fin['id']}", headers=h)
                if mc == 200 and isinstance(md, dict):
                    keys = sorted(md.keys())
                    say(f"    detaliu meci {fin['id']}: chei={keys}")
                    for k in ("goals", "bookings", "substitutions", "lineup", "statistics"):
                        v = md.get(k) or (md.get("homeTeam") or {}).get(k)
                        say(f"      {k}: {'PREZENT (' + str(len(v)) + ')' if v else 'gol/absent'}")
                else:
                    say(f"    detaliu meci -> status={mc}: {mt}")
        else:
            say(f"  {lab} ({c['code']}): /matches -> status={cc}: {t}")
            mark("football-data.org", lab, f"BLOCAT/EȘEC ({cc}): {t[:70]}")
    for lab in ("CL", "EL", "ECL"):
        if lab not in found:
            mark("football-data.org", lab, "NU apare în lista cheii tale")
    # campionatele top 5 (necesare ca interfața să prezică și meciuri de campionat cu rezultate recente + etapa următoare)
    by_code = {c.get("code"): c for c in comps}
    say("  Campionatele top 5 (folosite de interfață pentru rezultate recente și meciuri viitoare):")
    for code, lab in (("PL", "Premier League"), ("PD", "La Liga"), ("SA", "Serie A"), ("BL1", "Bundesliga"), ("FL1", "Ligue 1")):
        if code not in by_code:
            say(f"   - {lab} ({code}): NU apare în lista cheii tale")
            mark("football-data.org", lab, "NU apare în lista cheii tale")
            continue
        time.sleep(6.5)
        cc, d, t = _get(f"https://api.football-data.org/v4/competitions/{code}/matches", headers=h)
        if cc == 200 and isinstance(d, dict):
            ms = d.get("matches", [])
            done = sorted(m.get("utcDate", "")[:10] for m in ms if m.get("status") == "FINISHED")
            todo = sorted(m.get("utcDate", "")[:10] for m in ms if m.get("status") in ("SCHEDULED", "TIMED"))
            say(f"   - {lab} ({code}): {len(ms)} meciuri; jucate {len(done)} (ultimul {done[-1] if done else '-'}), viitoare {len(todo)} (următorul {todo[0] if todo else '-'})")
            mark("football-data.org", lab, f"OK, {len(done)} jucate, {len(todo)} viitoare")
        else:
            say(f"   - {lab} ({code}): /matches -> status={cc}: {t}")
            mark("football-data.org", lab, f"BLOCAT/EȘEC ({cc}): {t[:70]}")


# ---------------------------------------------------------------------------
def probe_espn() -> None:
    section("2) ESPN (API public NEOFICIAL, fără cheie) — scoreboard + summary")
    today = dt.date.today()
    f = lambda d: d.strftime("%Y%m%d")   # noqa: E731
    # prima rulare: toate cererile cu `dates=<interval>&limit=300` au dat 400. Nu știu care parametru e vinovat, deci încerc variante.
    variants = {
        "fără parametri": {},
        "o singură zi (azi)": {"dates": f(today)},
        "interval 7 zile": {"dates": f"{f(today - dt.timedelta(days=7))}-{f(today)}"},
        "interval 21+14 zile, fără limit": {"dates": f"{f(today - dt.timedelta(days=21))}-{f(today + dt.timedelta(days=14))}"},
        "interval 21+14 zile + limit=300": {"dates": f"{f(today - dt.timedelta(days=21))}-{f(today + dt.timedelta(days=14))}", "limit": 300},
    }
    for lab, slug in ESPN_SLUGS.items():
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
        data, working = None, None
        for vname, params in variants.items():
            code, d, txt = _get(url, params=params or None)
            say(f"{lab} ({slug}) scoreboard [{vname}] -> status={code}" + ("" if code == 200 else f" {txt[:90]}"))
            if code == 200 and isinstance(d, dict):
                data, working = d, vname
                break
        if data is None:
            mark("ESPN", lab, "EȘEC (toate variantele de parametri)")
            continue
        events = data.get("events", [])
        done = [e for e in events if (e.get("status", {}).get("type", {}) or {}).get("completed")]
        say(f"  variantă care merge: «{working}»; {len(events)} evenimente, {len(done)} terminate")
        for e in events[:3]:
            say(f"    ex.: {e.get('shortName')} | {e.get('date')} | {(e.get('status', {}).get('type', {}) or {}).get('description')}")
        mark("ESPN", lab, f"OK [{working}], {len(events)} evenimente ({len(done)} terminate)")
        if done:
            eid = done[0].get("id")
            sc, sd, st = _get("https://site.api.espn.com/apis/site/v2/sports/soccer/%s/summary" % slug, params={"event": eid})
            if sc == 200 and isinstance(sd, dict):
                box = (sd.get("boxscore") or {}).get("teams") or []
                stats = [s.get("name") for s in (box[0].get("statistics") or [])] if box else []
                say(f"    summary event={eid}: chei={sorted(sd.keys())}")
                say(f"      statistici pe echipă (boxscore): {stats[:12] or 'absente'}")
                say(f"      rosters (formații/jucători): {'PREZENT' if sd.get('rosters') else 'absent'}")
                say(f"      keyEvents (goluri/cartonașe cu nume jucători): {'PREZENT (' + str(len(sd.get('keyEvents') or [])) + ')' if sd.get('keyEvents') else 'absent'}")
            else:
                say(f"    summary -> status={sc}: {st}")


# ---------------------------------------------------------------------------
def probe_thesportsdb() -> None:
    section("3) TheSportsDB (cheie de test gratuită '123'; vechea cheie '3' a fost dezactivată de serviciu)")
    for lab, lid in SPORTSDB_IDS.items():
        code, data, txt = _get("https://www.thesportsdb.com/api/v1/json/123/lookupleague.php", params={"id": lid})
        name = None
        if code == 200 and isinstance(data, dict) and data.get("leagues"):
            name = data["leagues"][0].get("strLeague")
        say(f"{lab}: id={lid} -> status={code}, nume={name!r}")
        code, data, txt = _get("https://www.thesportsdb.com/api/v1/json/123/eventsseason.php", params={"id": lid, "s": "2026-2027"})
        if code == 200 and isinstance(data, dict):
            ev = data.get("events") or []
            scored = sum(1 for e in ev if e.get("intHomeScore") not in (None, ""))
            say(f"  eventsseason 2026-2027: {len(ev)} evenimente, {scored} cu scor")
            mark("TheSportsDB", lab, f"{name or '?'}: {len(ev)} evenimente, {scored} cu scor (cheia gratuită poate TRUNCHIA lista)")
        else:
            say(f"  eventsseason -> status={code}: {txt}")
            mark("TheSportsDB", lab, f"EȘEC ({code})")


# ---------------------------------------------------------------------------
def probe_clubelo() -> None:
    section("4) ClubElo (Elo pentru TOATE cluburile europene)")
    r, lines = None, []
    for back in (0, 1, 3, 7):                      # prima rulare: 502 (eroare de server, posibil trecătoare) -> reîncerc și zile mai vechi
        day = (dt.date.today() - dt.timedelta(days=back)).isoformat()
        try:
            r = requests.get(f"http://api.clubelo.com/{day}", headers=UA, timeout=TIMEOUT)
        except Exception as exc:
            say(f"GET api.clubelo.com/{day} -> EXCEPȚIE: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        lines = r.text.strip().splitlines()
        say(f"GET api.clubelo.com/{day} -> status={r.status_code}, {len(lines) - 1} cluburi")
        if r.status_code == 200 and len(lines) > 1:
            break
        time.sleep(2)
    if r is None or r.status_code != 200 or len(lines) <= 1:
        mark("ClubElo", "toate", f"EȘEC ({getattr(r, 'status_code', 'excepție')})")
        return
    names = {ln.split(",")[1] for ln in lines[1:] if "," in ln}
    wanted = ["Galatasaray", "Sporting", "Benfica", "Porto", "PSV", "Celtic", "Qarabag", "Olympiakos",
              "Slavia Praha", "Ajax", "Club Brugge", "Union SG", "Kairat", "Pafos", "Bodoe Glimt",
              "Copenhagen", "Real Madrid", "Man City", "Inter", "Dortmund", "Lyon", "Roma", "Betis"]
    say("  prezente: " + ", ".join(w for w in wanted if w in names))
    say("  LIPSĂ (alt nume la ClubElo?): " + (", ".join(w for w in wanted if w not in names) or "niciuna"))
    mark("ClubElo", "toate", f"OK, {len(names)} cluburi")


# ---------------------------------------------------------------------------
def probe_openfootball() -> None:
    section("5) openfootball (GitHub, domeniu public) — rezultate istorice CL / Europa League / Conference League")
    base = "https://raw.githubusercontent.com/openfootball/champions-league/master"
    for season in ("2023-24", "2024-25", "2025-26", "2026-27"):
        for fname, lab in (("cl", "CL"), ("el", "EL"), ("conf", "ECL")):
            code, _, txt = _get(f"{base}/{season}/{fname}.txt")
            say(f"  {season}/{fname}.txt -> {code}")
            mark("openfootball", f"{lab} {season}", "OK" if code == 200 else f"lipsește ({code})")


# ---------------------------------------------------------------------------
def probe_api_football() -> None:
    section("6) API-Football (opțional, doar dacă ai cheie gratuită)")
    key = os.environ.get("API_FOOTBALL_KEY")
    if not key:
        say("API_FOOTBALL_KEY nu e setată -- sar peste.")
        return
    h = {"x-apisports-key": key}
    code, data, txt = _get("https://v3.football.api-sports.io/status", headers=h)
    say(f"/status -> {code}: plan={((data or {}).get('response') or {}).get('subscription') if isinstance(data, dict) else txt}")
    for lab, lid in APIFOOTBALL_IDS.items():
        code, data, txt = _get("https://v3.football.api-sports.io/fixtures", headers=h,
                               params={"league": lid, "season": 2026, "last": 5})
        if isinstance(data, dict):
            say(f"  {lab} (league={lid}, season=2026): results={data.get('results')} errors={data.get('errors')}")
            mark("API-Football", lab, f"results={data.get('results')} errors={str(data.get('errors'))[:70]}")
        else:
            say(f"  {lab}: status={code}: {txt}")
            mark("API-Football", lab, f"EȘEC ({code})")


# ---------------------------------------------------------------------------
def probe_football_data_couk() -> None:
    section("7) football-data.co.uk — campionate NAȚIONALE ale cluburilor din cupe (pentru formă/H2H)")
    say("Cluburile din CL/EL/ECL joacă și în campionatele lor; forma 'ultimele 5 meciuri' trebuie")
    say("luată din ACELE campionate. Verific ce fișiere există cu adevărat (404 = nu există).")
    targets = {f"mmz4281/2627/{c}.csv": n for c, n in [
        ("E0", "Anglia (PL)"), ("SP1", "Spania (La Liga)"), ("I1", "Italia (Serie A)"), ("D1", "Germania (Bundesliga)"), ("F1", "Franța (Ligue 1)"),
        ("B1", "Belgia"), ("G1", "Grecia"), ("N1", "Olanda"), ("P1", "Portugalia"), ("SC0", "Scoția"), ("T1", "Turcia")]}
    targets.update({f"new/{c}.csv": n for c, n in [
        ("AUT", "Austria"), ("DNK", "Danemarca"), ("NOR", "Norvegia"), ("POL", "Polonia"),
        ("ROU", "România"), ("SWE", "Suedia"), ("SWZ", "Elveția")]})
    for path, country in targets.items():
        try:
            r = requests.get(f"https://www.football-data.co.uk/{path}", headers=UA, timeout=TIMEOUT)
        except Exception as exc:
            say(f"  {country:<10} {path:<22} EXCEPȚIE: {type(exc).__name__}")
            mark("football-data.co.uk", country, "EȘEC")
            continue
        if r.status_code != 200:
            say(f"  {country:<10} {path:<22} status={r.status_code}")
            mark("football-data.co.uk", country, f"lipsește ({r.status_code})")
            continue
        lines = r.text.strip().splitlines()
        header = lines[0].lstrip("\ufeff").split(",") if lines else []
        last = lines[-1].split(",") if len(lines) > 1 else []
        last_date = last[header.index("Date")] if "Date" in header and len(last) > header.index("Date") else "?"
        say(f"  {country:<10} {path:<22} OK, {len(lines) - 1} meciuri, ultimul: {last_date}, cote: {'da' if 'AvgH' in header or 'B365H' in header or 'AvgCH' in header else 'nu'}")
        if path.startswith("new/"):               # format diferit față de mmz4281: arăt antetul și două rânduri ca să scriu parserul pe fapte
            say(f"      antet: {','.join(header)}")
            say(f"      primul rând: {lines[1][:160] if len(lines) > 1 else '-'}")
            say(f"      ultimul rând: {lines[-1][:160] if len(lines) > 1 else '-'}")
        mark("football-data.co.uk", country, f"OK, {len(lines) - 1} meciuri, ultimul {last_date}")


# ---------------------------------------------------------------------------
def main() -> None:
    say(f"probe_sources.py rulat la {dt.datetime.now().isoformat(timespec='seconds')}")
    for fn in (probe_football_data_org, probe_espn, probe_thesportsdb, probe_clubelo,
               probe_openfootball, probe_api_football, probe_football_data_couk):
        try:
            fn()
        except Exception as exc:  # un probe stricat nu trebuie să le oprească pe celelalte
            say(f"!! {fn.__name__} a căzut: {type(exc).__name__}: {exc}")

    section("REZUMAT")
    for src, comps in SUMMARY.items():
        for comp, status in comps.items():
            say(f"  {src:<18} {comp:<12} {status}")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_report.txt")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT))
    say(f"\nRaport salvat în {out} — trimite-mi fișierul (sau lipește conținutul).")


if __name__ == "__main__":
    main()
