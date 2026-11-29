"""
Test (fără rețea: răspunsuri HTTP false) pentru telegram_alerts.py:
  1. mesajul de dimineață: cele 3 niveluri cu ora, meciul, selecția, șansa și cota corectă; HTML scăpat corect (nume cu «&», «<»); fraza de onestitate; zi fără propuneri / retro -> None;
  2. mesajul de seară: ieșit / ratat / în așteptare, scorul fiecărei selecții, bilanțul «forward» cu avertisment când sunt sub 30 de pariuri; fără propuneri -> None;
  3. avertismentul de date vechi: doar competiții care joacă azi / mâine; euro_fetch eșuat; meciuri fără rezultat; nimic de spus -> None; conținut stabil (aceeași stare -> același mesaj);
  4. trimiterea: corpul cererii (chat_id, text, parse_mode HTML, link_preview_options), mesaje lungi împărțite sub 4096, eroare Telegram / rețea / non-JSON -> TelegramError FĂRĂ token,
     429 cu retry_after -> o singură reîncercare;
  5. `run`: o singură trimitere pe zi pe fel (starea în fișier), zi nouă retrimite, trimitere eșuată NU se marchează, alegerea după ora UTC (06 -> dimineață, 12 -> doar avertisment,
     22 -> seară), fără secrete -> nimic și fără eroare, --dry-run nu trimite și nu scrie starea;
  6. tokenul nu apare nicăieri: jurnal, raport, fișier de stare, mesaje de eroare; CLI (`main`) cu payload în fișier, --only off, payload lipsă -> cod 1, --notify-failure.
"""
import json
import tempfile
from pathlib import Path

import telegram_alerts as ta

TOKEN = "123456789:AAFakeTokenForTestsOnly_abcdefghijklmnop"
CHAT = "-1001234567890"

COMPS = [dict(key=k, label=l, short=s) for k, l, s in (("CL", "Champions League", "CL"), ("EL", "Europa League", "EL"), ("LEAGUE_ENG", "Premier League", "PL"))]


def leg(mid, comp, home, away, t, text, p, hit=None, code="1"):
    return dict(mid=mid, date="2026-11-28", t=t, comp=comp, home=home, away=away, kind="tip", code=code, text=text, p=p, fair=round(1 / p, 2), min_odds=round(1.03 / p, 2), hit=hit)


def tier(name, legs, hit=None, mode="forward"):
    p = 1.0
    for l in legs:
        p *= l["p"]
    return dict(tier=name, legs=legs, p=round(p, 4), fair=round(1 / p, 2), min_odds=round(1.03 / p, 2), hit=hit, mode=mode)


def payload(tiers, today="2026-11-28", gen="2026-11-28T06:20Z", matches=None, hist=None, fresh=None, euro=None, missing=0, mode="forward", n_matches=6):
    return dict(meta=dict(today=today, generated_utc=gen, competitions=COMPS, freshness=fresh or [], euro_fetch=euro, n_missing_result=missing),
                bets={today: dict(mode=mode, n_matches=n_matches, tiers=tiers)}, matches=matches or [], history=hist)


safe = tier("safe", [leg("m1", "EL", "Ajax", "Thun & Co", "18:45", "Ajax câștigă", 0.78)])
med = tier("medium", [leg("m2", "LEAGUE_ENG", "Arsenal", "Leeds", "17:30", "1X", 0.88, code="1X"), leg("m3", "CL", "Inter", "<Kairat>", "21:00", "Peste 1.5", 0.82, code="Peste 1.5")])
risky = tier("risky", [leg("m4", "EL", "Celta", "Lillestrøm", "21:00", "Ambele marchează și peste 3.5", 0.17, code="x")])
T3 = dict(safe=safe, medium=med, risky=risky)

assert ta.pct(0) == "0%" and ta.pct(0.05) == "5,0%" and ta.pct(0.5) == "50%" and ta.pct(1.0) == "100%" and ta.pct(0.0049) == "0,5%"
print("1. mesajul de dimineață")
m = ta.morning_message(payload(T3), "https://exemplu.github.io/tabloul/")
assert "<b>Tabloul zilei — 28 nov 2026</b>" in m and "SAFE" in m and "MEDIUM" in m and "RISCANT" in m
assert "18:45 Ajax – Thun &amp; Co (EL): <b>Ajax câștigă</b> · 78%" in m, m
assert "&lt;Kairat&gt;" in m and "<Kairat>" not in m, "HTML scăpat"
assert "trebuie să iasă toate 2" in m and "cota corectă 1,28" in m and "17%" in m
assert "nu garanții" in m and "piața" in m and "Deschide pagina" in m and 'href="https://exemplu.github.io/tabloul/"' in m
assert "ora Europei Centrale" in m
m2 = ta.morning_message(payload(dict(safe=safe, medium=None, risky=None)))
assert "<b>MEDIUM</b>: nicio selecție" in m2 and "<b>RISCANT</b>: nicio selecție" in m2 and "Deschide pagina" not in m2
assert ta.morning_message(payload(T3, mode="retro")) is None and ta.morning_message(payload(T3, n_matches=0)) is None
assert ta.morning_message(dict(payload(T3), bets={})) is None
assert ta.morning_message(payload(dict(safe=tier("safe", safe["legs"], mode="retro"), medium=None, risky=None))).count("SAFE") == 1 and "<b>SAFE</b>: nicio selecție" in ta.morning_message(payload(dict(safe=tier("safe", safe["legs"], mode="retro"), medium=None, risky=None)))
print("   ok")

print("2. mesajul de seară")
done = dict(safe=tier("safe", [leg("m1", "EL", "Ajax", "Thun", "18:45", "Ajax câștigă", 0.78, hit=True)], hit=True),
            medium=tier("medium", [leg("m2", "LEAGUE_ENG", "Arsenal", "Leeds", "17:30", "1X", 0.88, hit=True, code="1X"), leg("m3", "CL", "Inter", "Kairat", "21:00", "Peste 1.5", 0.82, hit=False, code="Peste 1.5")], hit=False),
            risky=tier("risky", [leg("m4", "EL", "Celta", "Lillestrøm", "21:00", "Ambele marchează", 0.17, hit=None, code="x")], hit=None))
matches = [dict(id="m1", res=dict(hg=4, ag=0)), dict(id="m2", res=dict(hg=2, ag=1)), dict(id="m3", res=dict(hg=1, ag=0)), dict(id="m4", res=None)]
hist = dict(bets=dict(forward=dict(tiers=dict(safe=dict(n=12, hit=0.75, avg_p=0.78, ci=[0.47, 0.91]), medium=dict(n=10, hit=0.4, avg_p=0.45, ci=[0.17, 0.69]), risky=None))))
ev = ta.evening_message(payload(done, gen="2026-11-28T22:50Z", matches=matches, hist=hist), "https://x.y/")
assert "Rezultate — 28 nov 2026" in ev and "ieșit ✔" in ev and "ratat ✘" in ev and "în așteptare" in ev
assert "Ajax – Thun (EL): <b>Ajax câștigă</b> · 78% — 4-0 ✔" in ev and "Inter – Kairat (CL): <b>Peste 1.5</b> · 82% — 1-0 ✘" in ev, ev
assert "Celta – Lillestrøm (EL): <b>Ambele marchează</b> · 17% — încă nejucat" in ev
assert "safe 9/12 (75%; modelul spunea în medie 78%)" in ev and "medium 4/10 (40%" in ev and "prea puține pariuri" in ev, ev
big = dict(bets=dict(forward=dict(tiers=dict(safe=dict(n=40, hit=0.725, avg_p=0.78, ci=[0.6, 0.83]), medium=None, risky=None))))
assert "prea puține" not in ta.evening_message(payload(done, matches=matches, hist=big)) and "safe 29/40" in ta.evening_message(payload(done, matches=matches, hist=big))
assert "Bilanț" not in ta.evening_message(payload(done, matches=matches, hist=None))
assert ta.evening_message(payload(dict(safe=None, medium=None, risky=None))) is None and ta.evening_message(dict(payload(done), bets={})) is None
assert ta.evening_message(payload(dict(safe=tier("safe", safe["legs"], mode="retro"), medium=None, risky=None))) is None, "propuneri reconstituite nu se trimit ca ale zilei"
print("   ok")

print("3. avertismentul de date vechi")
fresh = [dict(comp="LEAGUE_ENG", label="Premier League", last="2026-09-20", days=69, level="stale"), dict(comp="CL", label="Champions League", last="2026-11-26", days=2, level="ok"),
         dict(comp="EL", label="Europa League", last=None, days=None, level="none")]
mt = [dict(id="a", comp="LEAGUE_ENG", date="2026-11-29", res=None), dict(id="b", comp="CL", date="2026-11-28", res=None), dict(id="c", comp="EL", date="2026-12-10", res=None)]
st = ta.stale_message(payload(T3, matches=mt, fresh=fresh))
assert st and "Premier League: ultimul rezultat din date e de pe 20 sep 2026 (69 zile în urmă)" in st and "Champions" not in st and "Europa League" not in st, st
st2 = ta.stale_message(payload(T3, matches=mt, fresh=fresh, euro=dict(ok=False), missing=4))
assert "europa.csv" in st2 and "4 meciuri din ultimele zile" in st2
assert ta.stale_message(payload(T3, matches=mt, fresh=[dict(comp="LEAGUE_ENG", label="Premier League", last="2026-11-25", days=3, level="ok")])) is None
assert ta.stale_message(payload(T3, matches=[dict(id="c", comp="EL", date="2026-12-10", res=None)], fresh=fresh)) is None, "EL nu joacă azi/mâine: nu deranjez"
assert ta.stale_message(payload(T3, matches=mt, fresh=fresh)) == st, "același conținut"
print("   ok")


class Resp:
    def __init__(self, js, status=200):
        self.js, self.status_code = js, status

    def json(self):
        if isinstance(self.js, Exception):
            raise self.js
        return self.js


class Net:
    """Telegram fals: păstrează cererile; răspunsurile sunt o listă (sau o funcție)."""
    def __init__(self, answers=None):
        self.calls, self.answers, self.i = [], answers, 0

    def __call__(self, url, json=None, timeout=None):
        self.calls.append((url, json, timeout))
        if self.answers is None:
            return Resp(dict(ok=True, result=dict(message_id=len(self.calls))))
        a = self.answers[min(self.i, len(self.answers) - 1)]
        self.i += 1
        if isinstance(a, Exception):
            raise a
        return a


print("4. trimiterea")
net = Net()
ids = ta.send(TOKEN, CHAT, "salut <b>x</b>", post=net)
url, body, to = net.calls[0]
assert ids == [1] and url == f"https://api.telegram.org/bot{TOKEN}/sendMessage" and body == dict(chat_id=CHAT, text="salut <b>x</b>", parse_mode="HTML", link_preview_options=dict(is_disabled=True)) and to
long_text = "\n".join(f"linia {i} " + "x" * 90 for i in range(100))
net = Net()
ids = ta.send(TOKEN, CHAT, long_text, post=net)
assert len(net.calls) == len(ids) >= 3 and all(len(c[1]["text"]) <= 4096 for c in net.calls) and "\n".join(c[1]["text"] for c in net.calls) == long_text
for answers, what in ((([Resp(dict(ok=False, error_code=400, description=f"Bad Request: chat not found {TOKEN}"))]), "refuz"),
                      ([ConnectionError(f"HTTPSConnectionPool: Max retries exceeded with url: /bot{TOKEN}/sendMessage")], "rețea"),
                      ([Resp(ValueError(f"nu e JSON {TOKEN}"))], "non-JSON")):
    try:
        ta.send(TOKEN, CHAT, "x", post=Net(answers))
        raise SystemExit(f"{what}: trebuia să ridice TelegramError")
    except ta.TelegramError as ex:
        assert TOKEN not in str(ex) and "***" in str(ex) or what == "refuz" and TOKEN not in str(ex), (what, str(ex))
        assert TOKEN not in repr(ex) and TOKEN not in (repr(ex.__cause__) if ex.__cause__ else ""), what
slept = []
net = Net([Resp(dict(ok=False, error_code=429, description="Too Many Requests", parameters=dict(retry_after=2))), Resp(dict(ok=True, result=dict(message_id=7)))])
assert ta.send(TOKEN, CHAT, "x", post=net, sleep=slept.append) == [7] and slept == [2.0] and len(net.calls) == 2
net = Net([Resp(dict(ok=False, error_code=429, description="Too Many Requests", parameters=dict(retry_after=60)))])
try:
    ta.send(TOKEN, CHAT, "x", post=net, sleep=slept.append)
    raise SystemExit("429 cu așteptare lungă nu se reîncearcă")
except ta.TelegramError:
    assert len(net.calls) == 1
print("   ok")

print("5. run: o dată pe zi, ora rulării, eșecuri, fără secrete, dry-run")
with tempfile.TemporaryDirectory() as td:
    sp = Path(td) / "state" / "telegram_state.json"
    logs = []
    log = logs.append
    pm = payload(T3, gen="2026-11-28T06:20Z", matches=mt, fresh=fresh)
    net = Net()
    r = ta.run(pm, sp, TOKEN, CHAT, post=net, log=log)
    assert r["kinds"] == ["stale", "morning"] and r["sent"] == ["stale", "morning"] and not r["errors"], r
    assert len(net.calls) == 2 and json.loads(sp.read_text())["morning"] == "2026-11-28"
    r = ta.run(pm, sp, TOKEN, CHAT, post=net, log=log)
    assert r["sent"] == [] and r["skipped"] == {"stale": "deja trimis azi", "morning": "deja trimis azi"} and len(net.calls) == 2, r
    # alt conținut de avertisment în aceeași zi -> se trimite din nou; aceeași zi + același conținut nu
    r = ta.run(payload(T3, gen="2026-11-28T12:20Z", matches=mt, fresh=fresh, missing=3), sp, TOKEN, CHAT, post=net, log=log)
    assert r["kinds"] == ["stale"] and r["sent"] == ["stale"] and len(net.calls) == 3, r
    # zi nouă
    r = ta.run(payload(T3, today="2026-11-29", gen="2026-11-29T06:20Z", matches=[dict(m, date="2026-11-29") for m in mt], fresh=fresh), sp, TOKEN, CHAT, post=net, log=log)
    assert "morning" in r["sent"] and len(net.calls) == 5, r
    # seara
    ev_p = payload(done, gen="2026-11-28T22:50Z", matches=matches, hist=hist)
    r = ta.run(ev_p, sp, TOKEN, CHAT, post=net, log=log)
    assert r["kinds"] == ["stale", "evening"] and "evening" in r["sent"], r
    # la prânz: doar avertisment (nimic de spus aici -> nimic trimis)
    n0 = len(net.calls)
    r = ta.run(payload(T3, gen="2026-11-28T12:20Z"), sp, TOKEN, CHAT, post=net, log=log)
    assert r["kinds"] == ["stale"] and r["sent"] == [] and r["skipped"]["stale"] == "nimic de trimis" and len(net.calls) == n0
    # trimitere eșuată: nemarcată, următoarea rulare reîncearcă
    sp2 = Path(td) / "s2.json"
    bad = Net([Resp(dict(ok=False, error_code=401, description="Unauthorized"))])
    r = ta.run(pm, sp2, TOKEN, CHAT, post=bad, log=log)
    assert set(r["errors"]) == {"stale", "morning"} and not r["sent"] and not sp2.exists(), r
    good = Net()
    r = ta.run(pm, sp2, TOKEN, CHAT, post=good, log=log)
    assert r["sent"] == ["stale", "morning"], r
    # fără secrete
    net = Net()
    r = ta.run(pm, Path(td) / "s3.json", None, CHAT, post=net, log=log)
    assert not r["sent"] and not net.calls and not r["errors"] and not (Path(td) / "s3.json").exists() and set(r["skipped"]) == {"stale", "morning"}
    # dry-run: arată, nu trimite, nu scrie starea
    net = Net()
    out = []
    r = ta.run(pm, Path(td) / "s4.json", None, None, dry_run=True, post=net, log=out.append)
    assert r["sent"] == ["stale", "morning"] and not net.calls and not (Path(td) / "s4.json").exists() and any("Cele 3 pariuri" in x for x in out)
    # --only forțat
    assert ta.kinds_for("2026-11-28T12:20Z", "morning") == ["morning"] and ta.kinds_for("2026-11-28T12:20Z", "all") == ["stale", "morning", "evening"]
    assert ta.kinds_for("2026-11-28T09:59Z") == ["stale", "morning"] and ta.kinds_for("2026-11-28T10:00Z") == ["stale"] and ta.kinds_for("2026-11-28T21:00Z") == ["stale", "evening"]
    print("   ok")

    print("6. tokenul nu apare nicăieri; CLI")
    blob = "\n".join(logs) + json.dumps(r) + sp.read_text() + sp2.read_text()
    assert TOKEN not in blob and "AAFake" not in blob
    # eșec cu token în excepție: raportul și jurnalul rămân curate
    leak = Net([ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendMessage")])
    logs2 = []
    r = ta.run(pm, Path(td) / "s5.json", TOKEN, CHAT, post=leak, log=logs2.append)
    assert r["errors"] and TOKEN not in json.dumps(r) and TOKEN not in "\n".join(logs2), (r, logs2)
    # CLI
    pj = Path(td) / "payload.json"
    pj.write_text(json.dumps(pm, ensure_ascii=False), encoding="utf-8")
    env = dict(TELEGRAM_BOT_TOKEN=TOKEN, TELEGRAM_CHAT_ID=CHAT, SITE_URL="https://exemplu.ro/")
    net = Net()
    out = []
    rc = ta.main(["--payload", str(pj), "--state", str(Path(td) / "cli.json")], env=env, post=net, log=out.append)
    assert rc == 0 and len(net.calls) == 2 and 'href="https://exemplu.ro/"' in net.calls[1][1]["text"] and TOKEN not in "\n".join(out)
    rc = ta.main(["--payload", str(pj), "--only", "off"], env=env, post=Net(), log=out.append)
    assert rc == 0
    rc = ta.main(["--payload", str(Path(td) / "nu_exista.json")], env=env, post=Net(), log=out.append)
    assert rc == 1
    net = Net()
    rc = ta.main(["--notify-failure", "Rularea a eșuat: https://github.com/x/y/actions/runs/1 <test>"], env=env, post=net, log=out.append)
    assert rc == 0 and len(net.calls) == 1 and "&lt;test&gt;" in net.calls[0][1]["text"]
    rc = ta.main(["--notify-failure", "x"], env={}, post=net, log=out.append)
    assert rc == 0 and len(net.calls) == 1, "fără secrete nu trimite"
    rc = ta.main(["--payload", str(pj), "--state", str(Path(td) / "cli2.json")], env=env, post=Net([Resp(dict(ok=False, error_code=400, description="chat not found"))]), log=out.append)
    assert rc == 1, "trimitere eșuată = cod 1 (pasul din workflow devine roșu, dar nu oprește publicarea)"
    assert TOKEN not in "\n".join(out)
    print("   ok")

print("7. pasul de salvare din workflow vs .gitignore (starea Telegram trebuie să poată fi adăugată în depozit)")
import shutil
import subprocess

try:
    import yaml
except ImportError:
    yaml = None

HERE = Path(__file__).resolve().parent
if yaml is not None:
    wf = yaml.safe_load((HERE / ".github" / "workflows" / "tabloul-zilei.yml").read_text(encoding="utf-8"))
    step = next(st for st in wf["jobs"]["build"]["steps"] if "istoricul" in st.get("name", ""))
    add_lines = [ln for ln in step["run"].splitlines() if "git add" in ln or ln.strip().startswith("if [ -f state/telegram_state.json")]
    assert any("telegram_state.json" in ln for ln in add_lines), "pasul de salvare nu adaugă starea Telegram"
if yaml is not None and shutil.which("git"):
    with tempfile.TemporaryDirectory() as td2:
        repo = Path(td2)
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        shutil.copy(HERE / ".gitignore", repo / ".gitignore")
        (repo / "state" / "history").mkdir(parents=True)
        for f in ("history/h.csv", "europa.csv", "telegram_state.json", "payload.json"):
            (repo / "state" / f).write_text("x", encoding="utf-8")
        r = subprocess.run(["bash", "-e", "-c", "\n".join(add_lines)], cwd=repo, capture_output=True, text=True)
        assert r.returncode == 0, "git add refuză un fișier ignorat de .gitignore: " + r.stderr
        staged = subprocess.run(["git", "diff", "--cached", "--name-only"], cwd=repo, capture_output=True, text=True).stdout.split()
        assert "state/telegram_state.json" in staged and "state/history/h.csv" in staged and "state/europa.csv" in staged, staged
        assert "state/payload.json" not in staged, "payload.json (datele paginii) nu trebuie salvat în depozit"
    print("   ok — git add trece, starea Telegram e salvată, payload.json rămâne în afara depozitului")
else:
    print("   (PyYAML sau git lipsește: secțiunea sărită)")
print("\nTOATE TESTELE telegram_alerts AU TRECUT")
