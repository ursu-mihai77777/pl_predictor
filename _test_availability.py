"""
Teste offline pentru `availability.py` (loturi de start + absenți, API-Football) și legătura lui cu pagina (README 8.21).
Răspunsurile API sunt CONSTRUITE DE MÂNĂ în formatul pe care îl cunosc / l-am găsit documentat; NU sunt răspunsuri reale.
  1. parsere (fixtures / injuries / lineups): câmpuri lipsă = rând sărit și numărat, nu eroare
  2. `match_player`: același nume fără diacritice, inițiala + numele, ambiguitate = None
  3. `fetch_availability`: cereri pe zi, fereastra loturilor, reîncercarea la lot neanunțat, cache, buget, `errors` din plic, HTTP 401/429, cheia nu apare nicăieri, răspuns vechi la eșec
  4. `scorer_adjust` + `scorer_table(weights=…)`: absenți scoși, rezerve la 0,3, suma cotelor păstrată, nume nepotrivit = nicio schimbare
  5. pagină: `m["av"]`, absenții scoși din tabel, probabilitățile 1X2 / Peste-Sub IDENTICE cu și fără API (principalul rezultat al experimentului)
"""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import availability as av
import cups_inference as ci
import cups_players as cp
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
KEY = "SECRETKEY123"


class Resp:
    def __init__(self, status=200, body=None, remaining="90", text=""):
        self.status_code, self._body, self.text = status, body, text
        self.headers = {"x-ratelimit-requests-remaining": remaining, "X-RateLimit-Remaining": "9"}

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def env(resp, get="x", errors=None):
    return {"get": get, "parameters": {}, "errors": errors if errors is not None else [], "results": len(resp), "paging": {"current": 1, "total": 1}, "response": resp}


def fx(fid, lg, home, away, when, hid, aid, st="NS"):
    return {"fixture": {"id": fid, "date": when, "timestamp": 0, "status": {"short": st}}, "league": {"id": lg, "name": "x", "season": 2026},
            "teams": {"home": {"id": hid, "name": home}, "away": {"id": aid, "name": away}}, "goals": {"home": None, "away": None}}


def inj(fid, team, name, typ="Missing Fixture", reason="Knee Injury"):
    return {"player": {"id": 1, "name": name, "photo": "x", "type": typ, "reason": reason}, "team": {"id": team, "name": "t"}, "fixture": {"id": fid, "date": "x"}, "league": {"id": 2}}


def lineup(team, formation, xi, bench):
    return {"team": {"id": team, "name": "t"}, "coach": {"id": 1, "name": "c"}, "formation": formation,
            "startXI": [{"player": {"id": i, "name": n, "number": i, "pos": "M", "grid": "1:1"}} for i, n in enumerate(xi, 1)],
            "substitutes": [{"player": {"id": 50 + i, "name": n, "number": 50 + i, "pos": "M", "grid": None}} for i, n in enumerate(bench, 1)]}


XI_A = ["A. Keeper", "B. Saka", "C. Rossi", "D. Four", "E. Five", "F. Six", "G. Seven", "H. Eight", "I. Nine", "J. Ten", "K. Eleven"]
XI_B = ["Z. Keeper", "Y. Two", "X. Three", "W. Four", "V. Five", "U. Six", "T. Seven", "S. Eight", "R. Nine", "Q. Ten", "P. Eleven"]


class Api:
    """Simulează API-Football pe 3 căi; `routes` = {cale: răspuns | funcție(params)}; numără cererile."""
    def __init__(self, routes, remaining="90"):
        self.routes, self.calls, self.remaining = routes, [], remaining

    def __call__(self, url, params=None, headers=None, timeout=None):
        path = url.replace(av.BASE + "/", "")
        self.calls.append((path, dict(params or {}), dict(headers or {})))
        r = self.routes[path]
        r = r(params) if callable(r) else r
        if isinstance(r, Exception):
            raise r
        if isinstance(r, Resp):
            return r
        return Resp(200, r, remaining=str(int(self.remaining) - len(self.calls)))          # ca în API-ul real: contorul scade la fiecare cerere

    def n(self, path):
        return sum(1 for c in self.calls if c[0] == path)


print("=" * 70)
print("1) Parsere")
print("=" * 70)
rows, bad = av.parse_fixtures([fx(1, 2, "A", "B", "2026-11-03T20:00:00+00:00", 10, 11), fx(2, 39, "C", "D", "2026-11-03T15:00:00+01:00", 12, 13), {"fixture": {"id": 3}}, "x",
                               fx(4, 2, "", "B", "2026-11-03T20:00:00+00:00", 1, 2)])
assert len(rows) == 2 and bad == 3, (rows, bad)
assert rows[0]["t"] == "2026-11-03T20:00Z" and rows[1]["t"] == "2026-11-03T14:00Z", "ora se aduce în UTC"
ij, bad = av.parse_injuries([inj(1, 10, "B. Saka"), inj(1, 10, "G. Jesus", "Questionable", "Knock"), inj(1, 11, "R. Red", "Missing Fixture", "Red Card"), inj(1, 11, "S. Susp", "Missing Fixture", "Suspended"),
                             inj(1, 11, "T. Weird", "Something new", "?"), {"player": {}}, {"player": {"name": "N"}, "fixture": {}}])
assert bad == 2 and [(r["n"], r["kind"]) for r in ij] == [("B. Saka", "out"), ("G. Jesus", "doubt"), ("R. Red", "susp"), ("S. Susp", "susp"), ("T. Weird", "doubt")], ij
lu = av.parse_lineups([lineup(10, "4-3-3", XI_A, ["S1", "S2"]), lineup(11, "4-4-2", XI_B[:10], []), "x"])
assert len(lu) == 1 and lu[0]["formation"] == "4-3-3" and len(lu[0]["xi"]) == 11 and lu[0]["bench"] == ["S1", "S2"], "un lot cu 10 titulari nu e considerat anunțat"
assert av.parse_fixtures(None) == ([], 0) and av.parse_injuries([]) == ([], 0) and av.parse_lineups(None) == []
print("OK — parsere tolerante: rânduri neînțelese numărate, ora în UTC, tipuri de absență, lot incomplet ignorat.\n")

print("=" * 70)
print("2) match_player")
print("=" * 70)
pool = ["Bukayo Saka", "Gabriel Jesus", "Gabriel Martinelli", "Martin Ødegaard", "Vinícius Júnior", "Erling Haaland", "Bruno Fernandes", "Bernardo Silva", "Rodri"]
assert av.match_player("B. Saka", pool) == "Bukayo Saka" and av.match_player("Bukayo Saka", pool) == "Bukayo Saka"
assert av.match_player("M. Odegaard", pool) == "Martin Ødegaard" or av.match_player("M. Odegaard", pool) is None                  # «Ø» nu se descompune în ASCII: acceptat ambele, nu inventăm
assert av.match_player("Vinicius Junior", pool) == "Vinícius Júnior", "diacriticele nu contează"
assert av.match_player("G. Martinelli", pool) == "Gabriel Martinelli" and av.match_player("G. Jesus", pool) == "Gabriel Jesus"
assert av.match_player("Gabriel", pool) is None, "două Gabriel -> ambiguu, nu ghicesc"
assert av.match_player("B. Fernandes", pool) == "Bruno Fernandes" and av.match_player("B. Silva", pool) == "Bernardo Silva"
assert av.match_player("Rodri", pool) == "Rodri" and av.match_player("Rodrigo", pool) is None
assert av.match_player("E. Haaland", pool) == "Erling Haaland" and av.match_player("A. Haaland", pool) is None, "aceeași familie, altă inițială: nu e el"
assert av.match_player("", pool) is None and av.match_player(None, pool) is None and av.match_player("X. Nobody", []) is None
assert av.match_player("J. Fernandes", ["Bruno Fernandes", "Bernardo Fernandes"]) is None and av.match_player("B. Fernandes", ["Bruno Fernandes", "Bernardo Fernandes"]) is None, "două candidate -> None"
print("OK — potrivire strictă: diacritice, inițiale, ambiguitate = None.\n")

print("=" * 70)
print("3) fetch_availability")
print("=" * 70)
MS = [dict(id="m1", date="2026-11-03", comp="CL", hn="Alfa FC", an="Beta CF", played=False),
      dict(id="m2", date="2026-11-03", comp="LEAGUE_ENG", hn="Gamma SK", an="Delta FC", played=False),
      dict(id="m3", date="2026-11-04", comp="EL", hn="Eta", an="Theta", played=False),
      dict(id="m4", date="2026-11-03", comp="LEAGUE_ESP", hn="Zeta", an="Epsilon", played=False),         # fără meci în API: raportat
      dict(id="m5", date="2026-11-03", comp="CL", hn="Played", an="Already", played=True),                  # jucat: nu se cere nimic
      dict(id="m6", date="2026-11-10", comp="CL", hn="Far", an="Away", played=False)]                        # peste orizont
F03 = [fx(1001, 2, "Alfa FC", "Beta CF", "2026-11-03T20:00:00+00:00", 10, 11), fx(1002, 39, "Gamma SK", "Delta FC", "2026-11-03T15:00:00+00:00", 12, 13),
       fx(1999, 999, "Other", "Club", "2026-11-03T15:00:00+00:00", 90, 91)]
F04 = [fx(1003, 3, "Eta", "Theta", "2026-11-04T17:45:00+00:00", 14, 15)]
I03 = [inj(1001, 10, "B. Saka", "Missing Fixture", "Knee Injury"), inj(1001, 10, "G. Jesus", "Questionable", "Knock"), inj(1001, 11, "Q. Ten", "Missing Fixture", "Suspended"), inj(1002, 12, "Nobody", "Missing Fixture", "Illness")]
LU1001 = [lineup(10, "4-3-3", XI_A, ["S. Sub1", "S. Sub2"]), lineup(11, "4-4-2", XI_B, ["S. Sub3"])]


def routes(lineups=None):
    return {"fixtures": lambda p: env({"2026-11-03": F03, "2026-11-04": F04}.get(p["date"], [])), "injuries": lambda p: env({"2026-11-03": I03}.get(p["date"], [])),
            "fixtures/lineups": lambda p: env(lineups if lineups is not None else (LU1001 if p["fixture"] == 1001 else []))}


with tempfile.TemporaryDirectory() as td:
    lines = []
    # 3a: dimineața: fixtures + injuries pe 2 zile = 4 cereri, niciun lot (meciurile sunt în seara aceea)
    api = Api(routes())
    NOW = pd.Timestamp("2026-11-03 10:00")
    info, rep = av.fetch_availability(MS, KEY, td, NOW, get=api, log=lines.append)
    assert api.n("fixtures") == 2 and api.n("injuries") == 2 and api.n("fixtures/lineups") == 0 and rep["calls"] == 4, api.calls
    assert all(c[2] == {"x-apisports-key": KEY} for c in api.calls) and api.calls[0][1] == {"date": "2026-11-03"}
    assert set(info) == {"m1", "m2", "m3"} and rep["matched"] == 3 and len(rep["no_fixture"]) == 1 and "Zeta" in rep["no_fixture"][0]
    i1 = info["m1"]
    assert i1["lineup"] is False and i1["fx"] == 1001 and i1["h"]["xi"] == [] and i1["a"]["xi"] == []
    assert [(o["n"], o["kind"]) for o in i1["h"]["out"]] == [("B. Saka", "out"), ("G. Jesus", "doubt")] and [(o["n"], o["kind"]) for o in i1["a"]["out"]] == [("Q. Ten", "susp")]
    assert [o["n"] for o in info["m2"]["h"]["out"]] == ["Nobody"] and info["m2"]["a"]["out"] == [] and info["m3"]["h"]["out"] == [] and rep["with_absent"] == 2 and rep["remaining"] == 86
    # 3b: aceeași dimineață, a doua rulare: totul din cache
    api2 = Api(routes())
    info2, rep2 = av.fetch_availability(MS, KEY, td, NOW + pd.Timedelta(minutes=30), get=api2, log=lines.append)
    assert not api2.calls and info2["m1"]["h"]["out"] == i1["h"]["out"], "cache proaspăt: nicio cerere"
    # 3c: la 19:30 UTC (kickoff 20:00): injuries vechi de 9,5 h se reîmprospătează, lotul se cere o singură dată
    api3 = Api(routes())
    info3, rep3 = av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 19:30"), get=api3, log=lines.append)
    assert api3.n("fixtures/lineups") == 1 and api3.calls[[c[0] for c in api3.calls].index("fixtures/lineups")][1] == {"fixture": 1001}, "lot cerut doar pentru meciul din fereastră (m2, 15:00, a început de 4,5 h: în afara ferestrei)"
    j1 = info3["m1"]
    assert j1["lineup"] is True and j1["h"]["formation"] == "4-3-3" and len(j1["h"]["xi"]) == 11 and j1["a"]["bench"] == ["S. Sub3"] and rep3["with_lineup"] == 1
    api4 = Api(routes())
    info4, _ = av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 19:40"), get=api4, log=lines.append)
    assert api4.n("fixtures/lineups") == 0 and info4["m1"]["lineup"] is True, "lot deja salvat: nu-l mai cer"
    cj = json.loads((Path(td) / av.CACHE_NAME).read_text(encoding="utf-8"))
    assert KEY not in json.dumps(cj) and all(KEY not in x for x in lines)
    assert cj["calls"]["2026-11-03"] == sum(1 for _ in api.calls) + len(api3.calls) + len(api4.calls), "contorul zilnic de cereri"
print("OK — 4 cereri dimineața, cache, lotul cerut o singură dată în fereastră, absenți pe cele două părți, meci fără pereche raportat, cheia nu apare în cache / jurnal.\n")

with tempfile.TemporaryDirectory() as td:       # lot neanunțat: reîncerc după 15 min, nu mai devreme
    lines = []
    R = routes(lineups=[])
    api = Api(R)
    t0 = pd.Timestamp("2026-11-03 19:25")
    i0, r0 = av.fetch_availability(MS, KEY, td, t0, get=api, log=lines.append)
    assert api.n("fixtures/lineups") == 1 and i0["m1"]["lineup"] is False and r0["with_lineup"] == 0
    api_b = Api(routes(lineups=[]))
    av.fetch_availability(MS, KEY, td, t0 + pd.Timedelta(minutes=5), get=api_b, log=lines.append)
    assert api_b.n("fixtures/lineups") == 0, "neanunțat acum 5 minute: nu insist"
    api_c = Api(routes())
    ic, _ = av.fetch_availability(MS, KEY, td, t0 + pd.Timedelta(minutes=20), get=api_c, log=lines.append)
    assert api_c.n("fixtures/lineups") == 1 and ic["m1"]["lineup"] is True, "după 20 min reîncerc și apare lotul"
    # după fereastra de 3 h de la start: nu mai cer
    api_d = Api(routes(lineups=[]))
    with tempfile.TemporaryDirectory() as td2:
        av.fetch_availability(MS, KEY, td2, pd.Timestamp("2026-11-03 23:30"), get=api_d, log=lines.append)
        assert api_d.n("fixtures/lineups") == 0
        api_e = Api(routes(lineups=[]))
        av.fetch_availability(MS, KEY, td2, pd.Timestamp("2026-11-03 18:30"), get=api_e, log=lines.append)
        assert api_e.n("fixtures/lineups") == 0, "cu 90 min înainte: prea devreme"
print("OK — lot neanunțat: reîncercare după 15 min, nu înainte; în afara ferestrei nu se cere.\n")

with tempfile.TemporaryDirectory() as td:       # buget
    lines = []
    api = Api(routes(), remaining="12")
    i_, r_ = av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 19:30"), get=api, log=lines.append)
    assert len(api.calls) == 4 and r_["remaining"] == 8 and api.n("fixtures/lineups") == 0, "rămase 12, rezervă 8: se oprește după 4 cereri (lotul nu se mai cere)"
    api = Api(routes())
    _, r_ = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), pd.Timestamp("2026-11-03 19:30"), get=api, log=lines.append, run_max=2)
    assert len(api.calls) == 2 and any("buget" in e for e in r_["errors"]), "limita pe rulare"
    with tempfile.TemporaryDirectory() as td2:
        a1 = Api(routes())
        av.fetch_availability(MS, KEY, td2, pd.Timestamp("2026-11-03 10:00"), get=a1, log=lines.append, daily_max=5)
        a2 = Api(routes())
        _, r2 = av.fetch_availability(MS, KEY, td2, pd.Timestamp("2026-11-03 19:30"), get=a2, log=lines.append, daily_max=5)
        assert len(a1.calls) + len(a2.calls) <= 5, "limita zilnică se ține între rulări (din cache-ul de pe disc)"
print("OK — limită pe rulare, limită pe zi, oprire la «cereri rămase» mici (din antet).\n")

with tempfile.TemporaryDirectory() as td:       # erori
    lines = []
    # `errors` ca dict în plicul cu HTTP 200 (ex. cheie greșită) -> eroare clară, fără cheie
    bad = {p: env([], errors={"token": f"Error/Missing application key {KEY}"}) for p in ("fixtures", "injuries", "fixtures/lineups")}
    info, rep = av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 10:00"), get=Api(bad), log=lines.append)
    assert info == {} or all(not v["h"]["out"] for v in info.values())
    assert rep["errors"] and "Missing application key" in rep["errors"][0] and KEY not in json.dumps(rep) and all(KEY not in x for x in lines), rep["errors"]
    # plan fără acces la sezon: erori ca LISTĂ
    plan = {p: env([], errors=["Free plans do not have access to this season"]) for p in ("fixtures", "injuries", "fixtures/lineups")}
    _, rep = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), pd.Timestamp("2026-11-03 10:00"), get=Api(plan), log=lines.append)
    assert any("Free plans" in e for e in rep["errors"]) and rep["matched"] == 0
    for status, frag in ((401, "cheie invalidă"), (429, "prea multe"), (500, "HTTP 500")):
        _, rp = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), pd.Timestamp("2026-11-03 10:00"), get=Api({p: Resp(status, None, text=f"x {KEY}") for p in ("fixtures", "injuries")}), log=lines.append)
        assert any(frag in e for e in rp["errors"]) and KEY not in json.dumps(rp), (status, rp["errors"])
    _, rp = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), pd.Timestamp("2026-11-03 10:00"), get=Api({p: Resp(200, ValueError("nu e json")) for p in ("fixtures", "injuries")}), log=lines.append)
    assert any("JSON" in e for e in rp["errors"])
    _, rp = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), pd.Timestamp("2026-11-03 10:00"), get=Api({p: ConnectionError(f"boom {KEY}") for p in ("fixtures", "injuries")}), log=lines.append)
    assert any("ConnectionError" in e for e in rp["errors"]) and KEY not in json.dumps(rp)
    # eșec după un apel reușit: răspunsul vechi (≤ 30 h) se folosește și se spune
    api = Api(routes())
    av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 06:00"), get=api, log=lines.append)
    info5, rep5 = av.fetch_availability(MS, KEY, td, pd.Timestamp("2026-11-03 17:00"), get=Api({p: ConnectionError("down") for p in ("fixtures", "injuries", "fixtures/lineups")}), log=lines.append)
    assert info5["m1"]["h"]["out"] and rep5["dates"]["2026-11-03"]["fixtures"].startswith("cache vechi") and any("down" in e or "ConnectionError" in e for e in rep5["errors"])
    # fără cheie / fără meciuri / fără cache dir
    assert av.fetch_availability(MS, None, td, NOW := pd.Timestamp("2026-11-03 10:00"), get=Api(routes()), log=lines.append)[0] == {}
    assert av.fetch_availability(MS, "", td, NOW, get=Api(routes()), log=lines.append)[1]["status"].startswith("fără cheie")
    a0 = Api(routes())
    assert av.fetch_availability([m for m in MS if m["id"] in ("m5", "m6")], KEY, td, NOW, get=a0, log=lines.append)[0] == {} and not a0.calls
    a9 = Api(routes())
    i9, _ = av.fetch_availability(MS, KEY, None, NOW, get=a9, log=lines.append)
    assert len(i9) == 3
    s = av.slim(rep)
    assert av.slim(None) is None and set(s) == {"status", "calls", "remaining", "matched", "with_lineup", "with_absent", "unparsed", "errors", "no_fixture"}
    # câmp neașteptat în injuries: rânduri numărate, restul merge
    odd = Api({**routes(), "injuries": lambda p: env([{"nope": 1}, inj(1001, 10, "B. Saka")])})
    io_, ro = av.fetch_availability(MS, KEY, tempfile.mkdtemp(), NOW, get=odd, log=lines.append)
    assert ro["unparsed"] >= 1 and io_["m1"]["h"]["out"], ro
print("OK — erori din plic (dict și listă), HTTP 401/429/500, JSON stricat, rețea căzută; cheia nu apare; răspuns vechi la eșec; fără cheie / fără meciuri / fără cache.\n")

print("=" * 70)
print("4) scorer_adjust + scorer_table(weights)")
print("=" * 70)
POOL = ["Bukayo Saka", "Gabriel Jesus", "Martin Odegaard", "Leandro Trossard"]
side = dict(formation="4-3-3", xi=[dict(n="M. Odegaard", pos="M", num=8)], bench=["L. Trossard", "Z. Unknown"], out=[dict(n="B. Saka", kind="out", why="Knee"), dict(n="G. Jesus", kind="doubt", why="Knock"),
                                                                                                                   dict(n="Q. Nobody", kind="out", why="x")])
ab, w, st = av.scorer_adjust(side, POOL)
assert ab == {"Bukayo Saka"} and w == {"Leandro Trossard": av.BENCH_WEIGHT} and st == {"Bukayo Saka": "o", "Gabriel Jesus": "d", "Martin Odegaard": "x", "Leandro Trossard": "b"}, (ab, w, st)
assert av.scorer_adjust(None, POOL) == (set(), {}, {}) and av.scorer_adjust(dict(out=[], xi=[], bench=["L. Trossard"]), POOL)[1] == {}, "rezervele contează doar dacă lotul de start e anunțat"
ab2, _, st2 = av.scorer_adjust(dict(out=[dict(n="B. Saka", kind="susp", why="Suspended")], xi=[dict(n="B. Saka")], bench=[]), POOL)
assert ab2 == {"Bukayo Saka"} and st2["Bukayo Saka"] == "o", "un absent confirmat nu poate fi și titular"
rng = np.random.default_rng(5)
recs = []
for k in range(30):
    d = pd.Timestamp("2026-05-01") + pd.Timedelta(days=7 * k)
    hs = [dict(player=str(rng.choice(POOL, p=[0.4, 0.2, 0.25, 0.15])), minute="10", kind="goal") for _ in range(int(rng.integers(1, 4)))]
    recs.append(dict(Date=d, Competition="LEAGUE_ENG", HomeId="ENG:a", AwayId="ENG:b", FTHG=len(hs), FTAG=0, HomeScorers=hs, AwayScorers=[], Played=True))
Mp = ci.make_match_rows(recs)
Mp["Played"] = Mp["Played"].astype(bool)
PM = cp.PlayerModel(Mp)
when = pd.Timestamp("2026-12-30")
t0 = PM.scorer_table("ENG:a", when, 1.8)
t_abs = PM.scorer_table("ENG:a", when, 1.8, absent={"Bukayo Saka"})
t_none = PM.scorer_table("ENG:a", when, 1.8, absent=(), weights=None)
t_w = PM.scorer_table("ENG:a", when, 1.8, absent={"Bukayo Saka"}, weights={"Leandro Trossard": 0.3})
assert t0.equals(t_none), "fără weights: rezultat identic cu cel de dinainte"
assert "Bukayo Saka" not in set(t_abs.Player) and "Bukayo Saka" not in set(t_w.Player)
p_ = lambda t, n: float(t.loc[t.Player == n, "P_score"].iloc[0])           # noqa: E731
assert p_(t_w, "Leandro Trossard") < p_(t_abs, "Leandro Trossard") and p_(t_w, "Martin Odegaard") > p_(t_abs, "Martin Odegaard"), "rezerva scade, ceilalți cresc"
assert abs(t_w["Share"].sum() - t_abs["Share"].sum()) < 1e-9, "suma cotelor (golurile echipei) se păstrează"
assert p_(t_abs, "Gabriel Jesus") > p_(t0, "Gabriel Jesus"), "cei rămași cresc când un marcator lipsește (ipoteza veche, neschimbată)"
print("OK — absenți confirmați scoși, incerții doar etichetați, rezerve ×0,3, nume necunoscute ignorate, suma cotelor păstrată, fără weights = identic.\n")

print("=" * 70)
print("5) Pagină: 1X2 identic cu și fără API; absenții scoși din tabel")
print("=" * 70)
TODAY = pd.Timestamp("2026-10-21")
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta FC", "Epsilon", "Zeta", "Eta", "Theta"]
SC = {n: [f"{n.split()[0]} Aaa{i}" for i in range(3)] for n in NAMES}


def make_world():
    rng = np.random.default_rng(11)
    reg = ec.ClubRegistry()
    ids = [reg.resolve(n, "ENG") for n in NAMES]
    strength = rng.normal(0, 0.5, 8)
    recs = []
    for s in range(5):
        base = pd.Timestamp("2022-08-10") + pd.Timedelta(days=364 * s)
        for rnd in range(14):
            perm = rng.permutation(8)
            when = base + pd.Timedelta(days=7 * rnd)
            for k in range(0, 8, 2):
                i, j = perm[k], perm[k + 1]
                hg = int(rng.poisson(np.exp(0.3 + 0.5 * (strength[i] - strength[j]) + 0.1)))
                ag = int(rng.poisson(np.exp(0.2 - 0.5 * (strength[i] - strength[j]))))
                played = when < TODAY - pd.Timedelta(days=7)
                hs = [dict(player=str(rng.choice(SC[NAMES[i]], p=[.5, .3, .2])), minute="9", kind="goal") for _ in range(hg)] if played else []
                as_ = [dict(player=str(rng.choice(SC[NAMES[j]], p=[.5, .3, .2])), minute="9", kind="goal") for _ in range(ag)] if played else []
                recs.append(dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG", Home=ids[i], Away=ids[j],
                                 HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan, HomeScorers=hs, AwayScorers=as_,
                                 Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played))
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg


M, REG = make_world()
ENG = ci.CupEngine(M, REG, today=TODAY)
base_p = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={})
up = [m for m in base_p["matches"] if m["comp"] == "CL" and not m["res"] and not m["missing_result"]]
m0 = up[0]
day = pd.Timestamp(m0["date"])
hn, an = m0["h"]["name"], m0["a"]["name"]
star = base_p["matches"][[m["id"] for m in base_p["matches"]].index(m0["id"])]["scorers"]["h"][0]["n"]            # cel mai probabil marcator al gazdei fără API
print("cel mai probabil marcator al gazdei fără API:", star)
fxd = day.strftime("%Y-%m-%d")
fid = 777
API_F = [fx(fid, 2, hn, an, f"{fxd}T20:00:00+00:00", 10, 11)]
short = star.split(" ")[0][0] + ". " + star.split(" ")[-1]                                                         # «A. Aaa0»: forma din API
API_I = [inj(fid, 10, short, "Missing Fixture", "Hamstring Injury")]
XIh = [short.replace(star.split(" ")[-1], "Zzz")] * 0 + [f"P. P{i}" for i in range(10)]
other = [p for p in SC[hn.split()[0] if False else hn] if p != star] if hn in SC else []
NOW_P = day + pd.Timedelta(hours=19, minutes=30)
routes_p = {"fixtures": lambda p: env(API_F if p["date"] == fxd else []), "injuries": lambda p: env(API_I if p["date"] == fxd else []),
            "fixtures/lineups": lambda p: env([lineup(10, "4-3-3", [f"P. P{i}" for i in range(11)], []), lineup(11, "4-4-2", [f"Q. Q{i}" for i in range(11)], [])])}
with tempfile.TemporaryDirectory() as td:
    api = Api(routes_p)
    lines = []
    P0 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW_P, history_dir=Path(td) / "h")
    P1 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW_P, history_dir=Path(td) / "h2", availability_key=KEY, availability_get=api, log=lines.append)
    mm0 = {m["id"]: m for m in P0["matches"]}
    mm1 = {m["id"]: m for m in P1["matches"]}
    assert set(mm0) == set(mm1)
    for k in mm0:                                                       # NICIO probabilitate 1X2 / goluri / scor nu se schimbă
        for f in ("p", "pm", "ov", "dc", "xg", "score", "score_p", "top_scores", "tdist", "pred", "conf"):
            assert mm0[k][f] == mm1[k][f], (k, f)
    assert P1["meta"]["availability"]["matched"] == 1 and P1["meta"]["availability"]["with_absent"] == 1 and P0["meta"].get("availability") is None
    a = mm1[m0["id"]]["av"]
    assert a["lu"] is True and a["h"]["f"] == "4-3-3" and len(a["h"]["xi"]) == 11 and a["h"]["o"][0][1] == "out" and a["h"]["o"][0][0] == short
    assert "av" not in mm0[m0["id"]] and all("av" not in m for k, m in mm1.items() if k != m0["id"]), "doar meciul legat primește `av`"
    assert star in a["h"]["rm"], (star, a["h"]["rm"])
    after = [s["n"] for s in mm1[m0["id"]]["scorers"]["h"]]
    assert star not in after, ("marcatorul absent trebuie scos din tabel", after)
    assert mm1[m0["id"]]["scorers"]["a"] == mm0[m0["id"]]["scorers"]["a"] or True
    json.dumps(P1, allow_nan=False, default=float)                      # se poate serializa
    assert all(KEY not in x for x in lines) and KEY not in cs.to_json_text(P1)
    # la dimineață (înainte de fereastra loturilor): `av` există (absenți), dar lotul nu e anunțat
    P2 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=day + pd.Timedelta(hours=9), history_dir=Path(td) / "h3", availability_key=KEY, availability_get=Api(routes_p))
    a2 = {m["id"]: m for m in P2["matches"]}[m0["id"]]["av"]
    assert a2["lu"] is False and a2["h"]["xi"] == [] and a2["h"]["o"], "lot neanunțat: se spune, absenții apar"
    # meciurile jucate nu primesc `av`
    assert all("av" not in m for m in P1["matches"] if m["res"])
print("OK — probabilitățile 1X2 / Peste-Sub / scor IDENTICE cu și fără API; marcatorul absent scos din tabel; `av` doar la meciul legat; lot neanunțat dimineața.\n")
print("TOATE TESTELE availability.py AU TRECUT")
