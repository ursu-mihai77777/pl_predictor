"""Test de fum pentru probe_sources.py: rulează TOATE probe-urile cu requests.get
mockuit (fără rețea) în 2 scenarii -- totul eșuează / răspunsuri plauzibile --
și verifică că scriptul nu crapă niciodată și produce raport + rezumat."""
import os
import probe_sources as ps

ps.time.sleep = lambda s: None

class FakeResp:
    def __init__(self, status=200, js=None, text=""):
        self.status_code, self._js, self.text = status, js, text or (str(js) if js is not None else "")
    def json(self):
        if self._js is None: raise ValueError("no json")
        return self._js

def reset():
    ps.REPORT.clear(); ps.SUMMARY.clear()

# --- scenariul 1: orice cerere aruncă excepție (ex. rețea blocată) ---
def boom(*a, **k): raise ConnectionError("tunnel failed 403")
ps.requests.get = boom
os.environ["FOOTBALL_DATA_ORG_KEY"] = "x"; os.environ["API_FOOTBALL_KEY"] = "y"
reset(); ps.main()
assert any("EXCEPȚIE" in l for l in ps.REPORT), "scenariu 1: nu s-a raportat excepția"
assert os.path.exists(os.path.join(os.path.dirname(os.path.abspath(ps.__file__)), "probe_report.txt"))
print("OK scenariu 1 (rețea blocată): nu crapă, raportează erorile.\n")

# --- scenariul 2: răspunsuri plauzibile ---
import datetime as _dt
dt_today = _dt.date.today().isoformat()


def fake(url, headers=None, params=None, timeout=None):
    if "football-data.org/v4/competitions" in url and url.endswith("/competitions"):
        return FakeResp(200, {"competitions": [
            {"code": "PL", "name": "Premier League", "plan": "TIER_ONE"},
            {"code": "ELC", "name": "Championship", "plan": "TIER_ONE"},
            {"code": "EC", "name": "European Championship", "plan": "TIER_ONE"},
            {"code": "CL", "name": "UEFA Champions League", "plan": "TIER_ONE", "currentSeason": {"startDate": "2026-09-08", "endDate": "2027-05-29"}}]})
    if "football-data.org/v4/competitions/PL/matches" in url:
        return FakeResp(200, {"matches": [{"utcDate": "2026-10-17T14:00:00Z", "status": "FINISHED", "score": {"fullTime": {"home": 1, "away": 0}}},
                                           {"utcDate": "2026-10-24T14:00:00Z", "status": "TIMED", "score": {}}]})
    if "football-data.org/v4/competitions/CL/matches" in url:
        return FakeResp(200, {"matches": [{"id": 7, "status": "FINISHED", "score": {"fullTime": {"home": 2, "away": 1}}},
                                           {"id": 8, "status": "SCHEDULED", "score": {"fullTime": {"home": None, "away": None}}}]})
    if "football-data.org/v4/matches/7" in url:
        return FakeResp(200, {"id": 7, "goals": [{"minute": 3}], "homeTeam": {"lineup": []}})
    if "espn.com" in url and "scoreboard" in url:
        if params:                                                    # ca în raportul real: orice parametru => 400
            return FakeResp(400, {"code": 400, "message": "Failed to get events endpoint."})
        return FakeResp(200, {"events": [{"id": "1", "shortName": "A v B", "date": "2026-10-20", "status": {"type": {"completed": True, "description": "FT"}}}]})
    if "espn.com" in url and "summary" in url:
        return FakeResp(200, {"boxscore": {"teams": [{"statistics": [{"name": "shots"}]}]}, "rosters": [1], "keyEvents": [1, 2]})
    if "lookupleague" in url:
        return FakeResp(200, {"leagues": [{"strLeague": "UEFA Champions League"}]})
    if "eventsseason" in url:
        return FakeResp(200, {"events": [{"intHomeScore": "1"}, {"intHomeScore": None}]})
    if "clubelo" in url:
        if url.endswith(dt_today):                                     # azi: 502; o zi mai veche merge (reîncercarea trebuie să-l găsească)
            return FakeResp(502, None, "Bad Gateway")
        return FakeResp(200, text="Rank,Club,Country,Level,Elo,From,To\nNone,Benfica,POR,1,1700,a,b\nNone,Man City,ENG,1,2000,a,b")
    if "openfootball" in url:
        return FakeResp(404 if "2026-27" in url else 200, text="x")
    if "api-sports.io/status" in url:
        return FakeResp(200, {"response": {"subscription": {"plan": "Free"}}})
    if "api-sports.io/fixtures" in url:
        return FakeResp(200, {"results": 0, "errors": {"plan": "Free plans do not have access to this season"}})
    if "football-data.co.uk" in url:
        return FakeResp(404 if "SWZ" in url else 200, text="Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,AvgH\nP1,10/10/2026,A,B,1,0,2.0\nP1,18/10/2026,C,D,2,2,1.9")
    return FakeResp(404, None, "nope")
ps.requests.get = fake
reset(); ps.main()
s = ps.SUMMARY
assert s["football-data.org"]["CL"] == "OK, 2 meciuri, 1 cu scor", f"FAIL: «Championship»/«European Championship» au suprascris rezumatul CL: {s['football-data.org']['CL']}"
assert s["football-data.org"]["EL"].startswith("NU apare")
assert s["football-data.org"]["Premier League"] == "OK, 1 jucate, 1 viitoare", s["football-data.org"]["Premier League"]
assert s["football-data.org"]["La Liga"].startswith("NU apare"), "o competiție absentă din lista cheii trebuie raportată, nu ignorată"
assert s["football-data.co.uk"]["Anglia (PL)"].startswith("OK") and s["football-data.co.uk"]["Franța (Ligue 1)"].startswith("OK")
assert s["ESPN"]["CL"].startswith("OK [fără parametri]"), s["ESPN"]["CL"]
assert s["ClubElo"]["toate"].startswith("OK"), s["ClubElo"]
assert s["TheSportsDB"]["CL"].startswith("UEFA")
assert s["football-data.co.uk"]["Portugalia"].startswith("OK") and "lipsește" in s["football-data.co.uk"]["Elveția"]
assert "2026-27" in " ".join(s["openfootball"]) and "lipsește" in s["openfootball"]["CL 2026-27"]
print("\nOK scenariu 2 (răspunsuri plauzibile): rezumat corect.")
os.remove(os.path.join(os.path.dirname(os.path.abspath(ps.__file__)), "probe_report.txt"))
print("TOATE TESTELE probe_sources AU TRECUT.")
