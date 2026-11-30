"""
Test (fără rețea externă) pentru email_alerts.py:
  1. setări: adrese separate prin virgulă / punct și virgulă / spațiu, invalide respinse, duplicate scoase, port implicit, fără secrete -> None; `scrub` fără deosebire de litere;
  2. e-mailul de dimineață: pariurile zilei, clasamentul (ordonat după șansă, sub 60% nu intră, baza «cote casă» / «model»), statisticile propuse (nota, cât a ieșit în test, bilanț forward),
     toate meciurile, avertisment de date vechi, text scăpat în HTML, link doar http(s), zi fără meciuri -> None, text simplu fără etichete HTML;
  3. «înainte de meci»: ce meci intră (în 90 de minute / loturi abia confirmate / deja trimis / început / prea departe), conținutul (1X2, ponturi, formații, absenți, marcatori, statistici), None când nu e nimic nou;
  4. seara: ieșit / ratat / în așteptare cu scorul, statistici cu rezultat, bilanț; fără propuneri -> None;
  5. mesajul MIME: text + HTML, subiect cu diacritice, antete, fără parola în mesaj; eșecuri (autentificare, rețea, destinatar refuzat) -> EmailError FĂRĂ parolă / adrese;
  6. `run`: o trimitere pe zi (dimineață / seară), «înainte de meci» reține meciurile trimise și le retrimite doar cu loturi noi, trimitere eșuată NU se marchează, alegerea după ora UTC,
     fără secrete -> nimic și fără eroare, --dry-run nu trimite și nu scrie starea, parola / adresele nu apar în jurnal, raport, stare;
  7. server SMTP local adevărat (socket-uri): SSL implicit pe «portul 465», STARTTLS pe alt port cu certificat de test, MIME primit corect, autentificare reușită / respinsă,
     server fără STARTTLS -> parola NU se trimite (nicio comandă AUTH), destinatar refuzat de server;
  8. CLI (`main`): --dry-run, --only off, payload lipsă -> 1, --test, --notify-failure.
"""
import base64
import email as email_pkg
import json
import re
import shutil
import smtplib
import socket
import ssl
import subprocess
import tempfile
import threading
from email import policy
from pathlib import Path

import email_alerts as ea
import telegram_alerts as ta

PW = "abcd efgh ijkl mnop"
USER = "mihai.test@example.com"
TO1, TO2 = "dest.unu@example.org", "Dest.Doi@example.net"
ENV = dict(EMAIL_TO=f"{TO1}, {TO2}", EMAIL_USER=USER, EMAIL_PASSWORD=PW)
DAY = "2026-11-30"
COMPS = [dict(key=k, label=l, short=s) for k, l, s in (("CL", "Champions League", "CL"), ("EL", "Europa League", "EL"), ("LEAGUE_ENG", "Premier League", "PL"), ("LEAGUE_ESP", "La Liga", "LL"))]


def match(mid, comp, hn, an, t, p, base="market", score="2-0", av=None, date=DAY, res=None, asof=False, missing=False):
    return dict(id=mid, date=date, t=t, comp=comp, h=dict(name=hn), a=dict(name=an), p=p, base=base, score=score, ov=dict(o15=0.8, o25=0.55, o35=0.3, btts=0.48),
                pick=dict(main=dict(code="1", text=f"{hn} câștigă", p=p[0]), safer=dict(code="1X", text=f"{hn} nu pierde", p=round(p[0] + p[1], 4)), goals=None),
                scorers=dict(h=[dict(n="Haaland", p=0.41, pen=True), dict(n="Foden", p=0.22, pen=False), dict(n="Doku", p=0.1, pen=False)], a=[dict(n="Gyökeres", p=0.3, pen=False)]),
                res=res, asof=asof, missing_result=missing, **({"av": av} if av else {}))


def leg(mid, comp, home, away, t, text, p, hit=None):
    return dict(mid=mid, date=DAY, t=t, comp=comp, home=home, away=away, kind="tip", code="1", text=text, p=p, fair=round(1 / p, 2), min_odds=round(1.03 / p, 2), hit=hit)


def tier(name, legs, hit=None, mode="forward"):
    p = 1.0
    for l in legs:
        p *= l["p"]
    return dict(tier=name, legs=legs, p=round(p, 4), fair=round(1 / p, 2), min_odds=round(1.03 / p, 2), hit=hit, mode=mode)


def spick(mid, t, comp, home, away, stat, line, side, p, grade, hit=None, void=False, text=None):
    return dict(mid=mid, t=t, comp=comp, home=home, away=away, stat=stat, line=line, side=side, p=p, freq=0.5, grade=grade, hit=hit, void=void,
                text=text or (f"Cornere: Peste {line}" if line is not None else "Cornere: mai multe la gazde decât la adversar"))


M = [match("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", [0.72, 0.17, 0.11]),
     match("m2", "CL", "Inter", "<Kairat>", "21:00", [0.55, 0.25, 0.20], base="model", score="1-0"),
     match("m3", "LEAGUE_ESP", "Betis", "Sevilla", "18:30", [0.40, 0.30, 0.30], score="1-1"),
     match("m4", "EL", "Celta", "Lillestrøm", "18:45", [0.62, 0.22, 0.16], base="model")]
safe = tier("safe", [leg("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", "Man City nu pierde", 0.88)])
med = tier("medium", [leg("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", "Man City câștigă", 0.72), leg("m4", "EL", "Celta", "Lillestrøm", "18:45", "Peste 1.5", 0.8)])
risky = tier("risky", [leg("m2", "CL", "Inter", "<Kairat>", "21:00", "Inter câștigă și peste 2.5", 0.3)])
SREF = dict(stats=dict(corners=dict(label="Cornere", lines={"9.5": dict(hit70=dict(n=871, hit=0.714, avg_p=0.732))}, more=dict(hit70=dict(n=500, hit=0.70, avg_p=0.72))),
                       fouls=dict(label="Faulturi", lines={}, more=None)))
SP = [spick("m1", "15:00", "LEAGUE_ENG", "Man City", "Leeds & Co", "corners", 9.5, "over", 0.79, "bun"),
      spick("m3", "18:30", "LEAGUE_ESP", "Betis", "Sevilla", "corners", None, "home", 0.74, "moderat"),
      spick("m3", "18:30", "LEAGUE_ESP", "Betis", "Sevilla", "fouls", 22.5, "under", 0.75, "bun", void=True, text="Faulturi: Sub 22.5")]
LEDGER = dict(n=40, n_done=35, n_void=1, hit=0.69, avg_p=0.75, by_stat={})


def payload(matches=None, tiers=None, today=DAY, gen=None, stats="default", fresh=None, euro=None, missing=0, hist=None, mode="forward"):
    gen = gen or f"{today}T06:20Z"
    st = dict(ref=SREF, picks={DAY: SP}, ledger=LEDGER) if stats == "default" else stats
    return dict(meta=dict(today=today, generated_utc=gen, competitions=COMPS, freshness=fresh or [], euro_fetch=euro, n_missing_result=missing),
                matches=M if matches is None else matches, bets={today: dict(mode=mode, n_matches=len(M), tiers=tiers if tiers is not None else dict(safe=safe, medium=med, risky=risky))},
                history=hist, stats=st)


class FakeSMTP:
    """Obiect injectat în locul serverului SMTP; ține minte ce i s-a cerut."""
    sent = []
    fail_login = None
    fail_connect = None
    refuse = None
    logins = []

    def __init__(self, host, port, timeout):
        if FakeSMTP.fail_connect:
            raise FakeSMTP.fail_connect
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def login(self, user, pw):
        FakeSMTP.logins.append((user, pw))
        if FakeSMTP.fail_login:
            raise FakeSMTP.fail_login

    def send_message(self, msg, from_addr=None, to_addrs=None):
        FakeSMTP.sent.append((msg, from_addr, list(to_addrs)))
        return FakeSMTP.refuse or {}


def reset():
    FakeSMTP.sent, FakeSMTP.logins = [], []
    FakeSMTP.fail_login = FakeSMTP.fail_connect = FakeSMTP.refuse = None


def secrets_absent(*texts):
    for t in texts:
        t = str(t)
        for s in (PW, USER, TO1, TO2, TO2.lower()):
            assert s.lower() not in t.lower(), f"secret în text: {s!r}"


# ---------------------------------------------------------------------------
print("1. setări")
assert ea.parse_recipients("a@b.ro, c@d.com;e@f.org  g@h.net") == (["a@b.ro", "c@d.com", "e@f.org", "g@h.net"], 0)
assert ea.parse_recipients("a@b.ro, A@B.ro, nu-e-adresa, x@y") == (["a@b.ro"], 2)
assert ea.parse_recipients("") == ([], 0) and ea.parse_recipients(None) == ([], 0)
inj = ea.parse_recipients("a@b.ro\r\nBcc:x@y.com")
assert all("\n" not in x and "\r" not in x for x in inj[0])
st = ea.settings_from_env(ENV)
assert st["to"] == [TO1, TO2] and st["host"] == "smtp.gmail.com" and st["port"] == 465 and st["sender"] == USER and st["n_bad"] == 0
st2 = ea.settings_from_env(dict(ENV, EMAIL_HOST="mail.exemplu.ro", EMAIL_PORT="587", EMAIL_FROM="Tabloul <x@y.ro>"))
assert st2["host"] == "mail.exemplu.ro" and st2["port"] == 587 and st2["sender"] == "Tabloul <x@y.ro>"
assert ea.settings_from_env(dict(ENV, EMAIL_PORT="abc"))["port"] == 465
assert ea.settings_from_env(dict(ENV, EMAIL_PASSWORD="abcd\u00a0efgh\u200b ijkl \n"))["password"] == "abcd efgh ijkl", "spații tari / invizibile din copiere"
for k in ("EMAIL_TO", "EMAIL_USER", "EMAIL_PASSWORD"):
    assert ea.settings_from_env({a: b for a, b in ENV.items() if a != k}) is None, k
assert ea.settings_from_env(dict(ENV, EMAIL_TO="nu-e-adresa")) is None
assert ea.scrub(f"eroare pentru {TO2.lower()} cu {PW} și {USER.upper()}", ea.secrets_of(st)) == "eroare pentru *** cu *** și ***"
assert ea.scrub("fără secrete", ea.secrets_of(st)) == "fără secrete" and ea.scrub("x", None) == "x"
print("   ok")

# ---------------------------------------------------------------------------
print("2. e-mailul de dimineață")
mm = ea.morning_email(payload(), "https://exemplu.github.io/tabloul/")
t, h = mm["text"], mm["html"]
assert mm["subject"] == "Tabloul zilei · 30 nov 2026: 4 meciuri, 3 pariuri propuse", mm["subject"]
assert "4 meciuri azi: PL 1, LL 1, EL 1, CL 1." in t, t
assert "SAFE · șansa după model 88%" in t and "cota corectă 1,14" in t and "MEDIUM" in t and "trebuie să iasă toate 2" in t and "RISCANT" in t
assert "15:00 Man City – Leeds & Co (PL): Man City nu pierde · 88%" in t, t
# clasament: un rând pe meci, ordonat descrescător după cea mai mare șansă, doar >= 60%, cu baza
i_rank = t.index("CLASAMENTUL MECIURILOR")
rank_txt = t[i_rank:t.index("STATISTICI DE MECI")]
rows = [l for l in rank_txt.split("\n") if re.match(r"\s+\d+\. ", l)]
best = [max(int(x) for x in re.findall(r"(\d+)%", l)) for l in rows]
assert best == sorted(best, reverse=True) and len(rows) == 4 and min(best) >= 60, (best, rank_txt)
assert "1. 15:00 · Man City – Leeds & Co (PL) · Man City câștigă 72% · Man City nu pierde 89% · cote casă" in rank_txt, rank_txt
assert "Celta câștigă 62% · Celta nu pierde 84% · model" in rank_txt and "Betis câștigă 40%" in rank_txt, "meciul intră cu ambele ponturi dacă unul trece de 60%"
print("   (clasament)", best)
assert "STATISTICI DE MECI PROPUSE" in t and "Cornere: Peste 9.5 · 79% · bun (test: 71% din 871)" in t, t
assert "Cornere: mai multe la gazde decât la adversar · 74% · moderat (test: 70% din 500)" in t
assert "Faulturi: Sub 22.5" not in t, "propunerea anulată (void) nu se trimite"
assert "NU știu dacă bat casa" in t and "35 cu rezultat, ieșit 69% față de 75%" in t and "prea puține" not in t.split("Bilanț forward")[1].split("\n")[0]
assert "TOATE MECIURILE DE AZI" in t and "1X2 72/17/11% · scor probabil 2-0 · cote casă" in t
assert "nu garanții" in t and "piața" in t and "Deschide pagina" in t and "https://exemplu.github.io/tabloul/" in t
assert "<" not in re.sub(r"<Kairat>", "", t), "text simplu fără etichete"
assert "&lt;Kairat&gt;" in h and "<Kairat>" not in h and "Leeds &amp; Co" in h, "HTML scăpat"
assert '<a href="https://exemplu.github.io/tabloul/"' in h and 'lang="ro"' in h and "prefers-color-scheme: dark" in h and "viewport" in h
assert "<script" not in h.lower()
# fără link / link periculos
for bad in (None, "", "javascript:alert(1)", "ftp://x.y/", "https://x.y/\"><script>"):
    x = ea.morning_email(payload(), bad)
    assert "Deschide pagina" not in x["text"] and "Deschide pagina" not in x["html"] and "<script" not in x["html"].lower(), bad
# date vechi
fresh = [dict(comp="LEAGUE_ENG", label="Premier League", last="2026-09-20", days=71, level="stale")]
w = ea.morning_email(payload(fresh=fresh, euro=dict(ok=False), missing=3))
assert "ATENȚIE: datele de sub predicții sunt incomplete" in w["text"] and "Premier League: ultimul rezultat din date e de pe 20 sep 2026 (71 zile în urmă)" in w["text"]
assert "europa.csv" in w["text"] and "3 meciuri din ultimele zile n-au rezultat" in w["text"] and "&amp;" not in w["text"]
assert "ATENȚIE" not in mm["text"]
# date de statistici vechi: avertisment în e-mail (dimineața și înainte de meci)
old = dict(ref=SREF, picks={DAY: SP}, ledger=LEDGER, report=dict(notes=["ultimul meci cu statistici din date e din 2026-09-03: sezonul curent nu s-a putut citi, deci echipele sunt la nivelul acelei date"]))
ow = ea.morning_email(payload(stats=old))
assert "ATENȚIE: ultimul meci cu statistici din date e din 2026-09-03" in ow["text"] and ow["text"].index("ATENȚIE: ultimul meci") < ow["text"].index("Cornere: Peste 9.5")
assert "ATENȚIE: ultimul meci cu statistici" not in mm["text"]
# fără statistici / statistici eșuate / fără pariuri
ns = ea.morning_email(payload(stats=None))
assert "STATISTICI DE MECI" not in ns["text"] and ns["subject"] == mm["subject"]
er = ea.morning_email(payload(stats=dict(error="Matches.csv n-a putut fi descărcat: 404")))
assert "indisponibile azi" in er["text"] and "404" not in er["text"], "motivul tehnic nu se trimite"
nb = ea.morning_email(payload(tiers=dict(safe=None, medium=None, risky=None)))
assert "nu există propuneri de pariuri dinainte de meci" in nb["text"] and "pariuri propuse" not in nb["subject"]
part = ea.morning_email(payload(tiers=dict(safe=safe, medium=None, risky=None)))
assert "MEDIUM: nicio selecție care să respecte regula azi." in part["text"] and "RISCANT: nicio selecție" in part["text"]
assert part["subject"].endswith(", 1 pariu propus"), part["subject"]
assert mm["subject"].endswith(", 3 pariuri propuse")
rt = ea.morning_email(payload(mode="retro"))
assert "nu există propuneri de pariuri dinainte de meci" in rt["text"]
# zi fără meciuri / toate cu rezultat
assert ea.morning_email(payload(matches=[])) is None
done = [dict(m, res=dict(hg=1, ag=0, r="H")) for m in M]
assert ea.morning_email(payload(matches=done)) is None
assert ea.morning_email(payload(matches=[dict(m, date="2026-11-29") for m in M])) is None
# mult peste limită
many = [match(f"x{i}", "LEAGUE_ENG", f"Echipa{i}", f"Rivală{i}", f"{10 + i % 10}:00", [0.4, 0.3, 0.3]) for i in range(30)]
bm = ea.morning_email(payload(matches=many, tiers=dict(safe=None, medium=None, risky=None), stats=None))
assert "… și încă 6 meciuri" in bm["text"]
# HTML: structurat
assert h.count("<table") >= 4 and "<h2" in h and "<li>" in h
print("   ok")

# ---------------------------------------------------------------------------
print("3. «înainte de meci»")
av_lu = dict(lu=True, kick="2026-11-30T15:00", asof="2026-11-30T14:15Z",
             h=dict(f="4-3-3", xi=["a"] * 11, b=[], o=[["Rodri", "injury", "Knee Injury"], ["De Bruyne", "doubt", ""]], rm=["Rodri"]),
             a=dict(f="4-4-2", xi=["b"] * 11, b=[], o=[]))
av_no = dict(lu=False, kick=None, asof="2026-11-30T12:15Z", h=dict(f=None, xi=[], b=[], o=[["Rodri", "injury", "Knee Injury"]], rm=[]), a=dict(f=None, xi=[], b=[], o=[]))
PM = [match("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", [0.72, 0.17, 0.11], av=av_lu),
      match("m2", "CL", "Inter", "<Kairat>", "21:00", [0.55, 0.25, 0.20], base="model"),
      match("m3", "LEAGUE_ESP", "Betis", "Sevilla", "18:30", [0.40, 0.30, 0.30]),
      match("m4", "EL", "Celta", "Lillestrøm", "14:00", [0.62, 0.22, 0.16])]


def pm_payload(gen, matches=PM):
    return payload(matches=matches, gen=f"{DAY}T{gen}Z")


ids = lambda gen, seen=None, matches=PM: [m["id"] for m in ea.prematch_due(pm_payload(gen, matches), seen)]
assert ids("14:30") == ["m1"], ids("14:30")                          # 15:00 în 30 min; 14:00 a început; 18:30 e la 4 h fără loturi; 21:00 prea departe
assert ids("14:30", {"m1": True}) == [], "deja trimis cu loturi"
assert ids("14:30", {"m1": False}) == ["m1"], "trimis fără loturi, acum cu loturi"
PM2 = [dict(PM[0], av=av_no)] + PM[1:]
assert ids("12:20", matches=PM2) == [], "15:00 e la 160 min și fără loturi: nu încă"
assert ids("14:30", matches=PM2) == ["m1"], "fără loturi, dar în 90 min"
assert ids("14:30", {"m1": False}, matches=PM2) == [], "trimis și nimic nou"
assert ids("12:20", matches=[dict(PM[0], av=av_lu)] + PM[1:]) == ["m1"], "loturi confirmate în 5 h -> se trimite"
assert ids("14:57") == ["m1"] and ids("15:04") == ["m1"] and ids("15:06") == [], "toleranță de 5 minute după ora de start"
assert ids("19:30") == ["m2"], ids("19:30")                          # 21:00 la exact 90 min
assert ids("17:20") == ["m3"], ids("17:20")                          # 18:30 la 70 min
assert ids("20:00") == ["m2"], ids("20:00")
nt = [dict(PM[1], t=None)]
assert ids("20:00", matches=nt) == [], "fără oră nu se poate decide"
assert ea.prematch_due(dict(pm_payload("14:30"), meta=dict(pm_payload("14:30")["meta"], generated_utc=None))) == []
assert ids("14:30", matches=[dict(PM[0], res=dict(hg=1, ag=0, r="H"))]) == [], "cu rezultat -> nu"
pe = ea.prematch_email(pm_payload("14:30"), "https://x.y/", {})
tx, hx = pe["text"], pe["html"]
assert pe["subject"] == "Înainte de meci · 15:00 Man City – Leeds & Co" and pe["ids"] == {"m1": True}, (pe["subject"], pe["ids"])
assert "Cifre actualizate la 14:30 UTC" in tx and "15:00 MAN CITY – LEEDS & CO (PL)" in tx
assert "1 72% · X 17% · 2 11% · peste 2,5 goluri 55% · ambele marchează 48% · scor probabil 2-0 · bază: cote casă" in tx, tx
assert "Pont principal: Man City câștigă (72%)" in tx and "Pont mai sigur: Man City nu pierde (89%)" in tx
assert "Loturi de start CONFIRMATE: Man City 4-3-3, Leeds & Co 4-4-2" in tx and "Absenți Man City: Rodri (Knee Injury), De Bruyne (doubt)" in tx
assert "Marcatori probabili — Man City: Haaland 41%, Foden 22% · Leeds & Co: Gyökeres 30%" in tx and "Doku" not in tx
assert "Cornere: Peste 9.5" in tx and "Cornere: mai multe la gazde" not in tx, "doar statisticile acestui meci"
assert "NU schimbă procentele 1X2" in tx and "Statisticile propuse n-au cote" in tx and "Despre loturi / absenți n-am date" not in tx
assert "Leeds &amp; Co" in hx and "<Kairat>" not in hx
multi = ea.prematch_email(pm_payload("17:20", PM + [dict(PM[1], id="m5", t="18:00", av=av_no)]), None, {})
assert multi["subject"] == "Înainte de meci · 2 meciuri, de la 18:00" and multi["ids"] == {"m5": False, "m3": False}, (multi["subject"], multi["ids"])
assert "Loturile de start nu sunt încă anunțate." in multi["text"] and "Despre loturi / absenți n-am date" not in multi["text"]
po = ea.prematch_email(payload(matches=PM, gen=f"{DAY}T14:30Z", stats=old), None, {})
assert "ATENȚIE: ultimul meci cu statistici din date e din 2026-09-03" in po["text"]
assert "ATENȚIE: ultimul meci cu statistici" not in pe["text"]
nolu = ea.prematch_email(pm_payload("17:20"), None, {})
assert "Despre loturi / absenți n-am date" in nolu["text"] and "Deschide pagina" not in nolu["text"]
assert ea.prematch_email(pm_payload("14:30"), None, {"m1": True}) is None
print("   ok")

# ---------------------------------------------------------------------------
print("4. seara")
scores = [dict(m, res=dict(hg=a, ag=b, r="H")) for m, (a, b) in zip(M[:3], ((3, 0), (1, 1), (0, 2)))] + [dict(M[3], res=None)]
done_t = dict(safe=tier("safe", [leg("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", "Man City nu pierde", 0.88, hit=True)], hit=True),
              medium=tier("medium", [leg("m1", "LEAGUE_ENG", "Man City", "Leeds & Co", "15:00", "Man City câștigă", 0.72, hit=True), leg("m4", "EL", "Celta", "Lillestrøm", "18:45", "Peste 1.5", 0.8, hit=None)], hit=None),
              risky=tier("risky", [leg("m2", "CL", "Inter", "<Kairat>", "21:00", "Inter câștigă și peste 2.5", 0.3, hit=False)], hit=False))
hist = dict(bets=dict(forward=dict(tiers=dict(safe=dict(n=12, hit=0.75, avg_p=0.78, ci=[0.4, 0.9]), medium=None, risky=None))))
SPD = [spick("m1", "15:00", "LEAGUE_ENG", "Man City", "Leeds & Co", "corners", 9.5, "over", 0.79, "bun", hit=True),
       spick("m3", "18:30", "LEAGUE_ESP", "Betis", "Sevilla", "corners", None, "home", 0.74, "moderat", hit=None),
       spick("m5", "20:00", "LEAGUE_ESP", "A", "B", "corners", 10.5, "over", 0.74, "moderat", hit=False)]
ev = ea.evening_email(payload(matches=scores, tiers=done_t, gen=f"{DAY}T22:50Z", hist=hist, stats=dict(ref=SREF, picks={DAY: SPD}, ledger=LEDGER)), "https://x.y/")
te = ev["text"]
assert ev["subject"] == "Rezultatele zilei · 30 nov 2026: 1/2 pariuri ieșite", ev["subject"]
assert "ieșit ✔" in te and "ratat ✘" in te and "în așteptare" in te
assert "15:00 Man City – Leeds & Co (PL): Man City nu pierde · 88% — 3-0 ✔" in te and "21:00 Inter – <Kairat> (CL): Inter câștigă și peste 2.5 · 30% — 1-1 ✘" in te, te
assert "18:45 Celta – Lillestrøm (EL): Peste 1.5 · 80% — încă nejucat" in te
assert "safe 9/12 (75%; modelul spunea în medie 78%)" in te and "prea puține pariuri" in te
assert "ieșit ✔" in te and "încă nu are statistici" in te and "ratat ✘" in te and "Bilanț forward al statisticilor propuse: 35 cu rezultat" in te
assert "contează bilanțul pe sute de pariuri" in te and "&lt;Kairat&gt;" in ev["html"]
only_stats = ea.evening_email(payload(matches=scores, tiers=dict(safe=None, medium=None, risky=None), stats=dict(ref=SREF, picks={DAY: SPD}, ledger=LEDGER)))
assert only_stats is not None and "PARIURILE ZILEI" not in only_stats["text"] and "ieșit ✔" in only_stats["text"]
assert ea.evening_email(payload(matches=scores, tiers=dict(safe=None, medium=None, risky=None), stats=None)) is None
assert ea.evening_email(payload(matches=scores, tiers=done_t, mode="retro", stats=None)) is None, "propuneri reconstituite nu se trimit ca ale zilei"
retro_t = {k: dict(v, mode="retro") for k, v in done_t.items()}
assert ea.evening_email(payload(matches=scores, tiers=retro_t, stats=None)) is None, "niveluri reconstituite nu se trimit ca ale zilei"
print("   ok")

# ---------------------------------------------------------------------------
print("5. mesajul MIME și erorile de trimitere")
reset()
msg = ea.morning_email(payload(), "https://x.y/")
ea.send_email(st, msg, smtp_factory=FakeSMTP)
em, frm, to = FakeSMTP.sent[0]
assert FakeSMTP.logins == [(USER, PW)] and frm == USER and to == [TO1, TO2]
assert em["Subject"] == msg["subject"] and em["From"] == USER and em["To"] == f"{TO1}, {TO2}" and em["Date"] and em["Message-ID"].endswith("@example.com>")
assert em.is_multipart() and em.get_content_type() == "multipart/alternative"
raw = em.as_bytes()
back = email_pkg.message_from_bytes(raw, policy=policy.default)
assert back["Subject"] == msg["subject"], back["Subject"]
assert back.get_body(("plain",)).get_content().strip() == msg["text"].strip() and back.get_body(("html",)).get_content().strip() == msg["html"].strip()
assert PW not in raw.decode("utf-8", "replace"), "parola nu intră în mesaj"
for ex, label in ((smtplib.SMTPAuthenticationError(535, f"5.7.8 Username and Password not accepted for {USER} ({PW})".encode()), "auth"),
                  (OSError(f"[Errno 111] Connection refused to smtp for {TO1}"), "net"), (ssl.SSLError(f"certificat respins pentru {USER}"), "tls"),
                  (smtplib.SMTPRecipientsRefused({TO2: (550, b"5.1.1 user unknown")}), "rcpt")):
    reset()
    FakeSMTP.fail_login = ex
    try:
        ea.send_email(st, msg, smtp_factory=FakeSMTP)
        raise AssertionError("trebuia EmailError")
    except ea.EmailError as e:
        secrets_absent(e, repr(e))
reset()
FakeSMTP.fail_connect = OSError(f"nu pot ajunge la {USER}")
try:
    ea.send_email(st, msg, smtp_factory=FakeSMTP)
    raise AssertionError
except ea.EmailError as e:
    assert "OSError" in str(e) and "***" in str(e)
    secrets_absent(e)
reset()
FakeSMTP.refuse = {TO2: (550, b"x")}
try:
    ea.send_email(st, msg, smtp_factory=FakeSMTP)
    raise AssertionError
except ea.EmailError as e:
    assert "a refuzat 1 din 2 destinatari" in str(e)
    secrets_absent(e)
print("   ok")

# ---------------------------------------------------------------------------
print("6. run: o trimitere pe zi, stare, secrete")
tmp = Path(tempfile.mkdtemp())
sp = tmp / "email_state.json"
logs = []
log = logs.append
reset()
rep = ea.run(payload(), sp, st, smtp_factory=FakeSMTP, log=log)
assert rep["kinds"] == ["morning"] and rep["sent"] == ["morning"] and not rep["errors"] and len(FakeSMTP.sent) == 1
assert json.loads(sp.read_text()) == {"morning": DAY}
rep = ea.run(payload(), sp, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == [] and rep["skipped"] == {"morning": "deja trimis azi"} and len(FakeSMTP.sent) == 1
rep = ea.run(payload(today="2026-12-01", gen="2026-12-01T06:20Z", matches=[dict(m, date="2026-12-01") for m in M]), sp, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == ["morning"] and len(FakeSMTP.sent) == 2, "zi nouă retrimite"
# eșec: nu se marchează, următoarea rulare reîncearcă
sp2 = tmp / "s2.json"
reset()
FakeSMTP.fail_login = smtplib.SMTPAuthenticationError(535, f"refuz pentru {USER} / {PW}".encode())
rep = ea.run(payload(), sp2, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == [] and "morning" in rep["errors"] and not sp2.exists()
secrets_absent(json.dumps(rep, ensure_ascii=False), *logs)
FakeSMTP.fail_login = None
rep = ea.run(payload(), sp2, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == ["morning"] and json.loads(sp2.read_text()) == {"morning": DAY}
# alegerea după ora UTC
assert ea.kinds_for("2026-11-30T06:20Z") == ["morning"] and ea.kinds_for("2026-11-30T09:59Z") == ["morning"]
assert ea.kinds_for("2026-11-30T10:00Z") == ["prematch"] and ea.kinds_for("2026-11-30T14:30Z") == ["prematch"] and ea.kinds_for("2026-11-30T20:59Z") == ["prematch"]
assert ea.kinds_for("2026-11-30T21:00Z") == ["evening"] and ea.kinds_for("2026-11-30T22:50Z") == ["evening"]
assert ea.kinds_for("2026-11-30T06:20Z", "all") == ["morning", "prematch", "evening"] and ea.kinds_for("2026-11-30T06:20Z", "evening") == ["evening"] and ea.kinds_for("2026-11-30T06:20Z", "auto") == ["morning"]
# «înainte de meci» cu stare
sp3 = tmp / "s3.json"
reset()
rep = ea.run(pm_payload("14:30"), sp3, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == ["prematch"] and json.loads(sp3.read_text()) == {"prematch": {"day": DAY, "seen": {"m1": True}}}
rep = ea.run(pm_payload("14:30"), sp3, st, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == [] and rep["skipped"] == {"prematch": "nimic de trimis"} and len(FakeSMTP.sent) == 1
rep = ea.run(pm_payload("17:20"), sp3, st, smtp_factory=FakeSMTP, log=log)                      # m3 la 70 min: nou
assert rep["sent"] == ["prematch"] and json.loads(sp3.read_text())["prematch"]["seen"] == {"m1": True, "m3": False}
rep = ea.run(pm_payload("17:25", [dict(m, av=av_lu) if m["id"] == "m3" else m for m in PM]), sp3, st, smtp_factory=FakeSMTP, log=log)   # m3 primește loturile
assert rep["sent"] == ["prematch"] and json.loads(sp3.read_text())["prematch"]["seen"] == {"m1": True, "m3": True}
nd = dict(pm_payload("14:30"), meta=dict(pm_payload("14:30")["meta"], today="2026-12-01", generated_utc="2026-12-01T14:30Z"))
assert ea.prematch_due(nd, {}) == [], "alt calendar: meciurile de ieri nu mai sunt «azi»"
# fără secrete
sp4 = tmp / "s4.json"
reset()
logs.clear()
rep = ea.run(payload(), sp4, None, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == [] and not rep["errors"] and rep["skipped"] == {"morning": "fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD"} and not sp4.exists() and not FakeSMTP.sent
assert any("fără EMAIL_TO" in x for x in logs)
# dry-run
sp5 = tmp / "s5.json"
logs.clear()
rep = ea.run(payload(), sp5, st, dry_run=True, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == ["morning"] and not sp5.exists() and not FakeSMTP.sent and any("nu se trimite" in x and "Subiect: Tabloul zilei" in x for x in logs)
rep = ea.run(payload(), sp5, None, dry_run=True, smtp_factory=FakeSMTP, log=log)
assert rep["sent"] == ["morning"], "dry-run merge și fără secrete"
secrets_absent(*logs)
# adrese invalide: se spune câte, nu care
logs.clear()
stb = ea.settings_from_env(dict(ENV, EMAIL_TO=f"{TO1}, nu-e-adresa"))
ea.run(payload(), tmp / "s6.json", stb, smtp_factory=FakeSMTP, log=log)
assert any("1 adrese din EMAIL_TO au format invalid" in x for x in logs)
secrets_absent(*logs, (tmp / "s6.json").read_text())
# starea nu conține nimic personal
for f in tmp.glob("*.json"):
    secrets_absent(f.read_text())
print("   ok")

# ---------------------------------------------------------------------------
print("7. server SMTP local adevărat (socket-uri, TLS cu certificat de test)")
CERT_DIR = Path(tempfile.mkdtemp())
CERT, KEY = CERT_DIR / "c.pem", CERT_DIR / "k.pem"
if shutil.which("openssl"):
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", str(KEY), "-out", str(CERT), "-days", "2", "-subj", "/CN=127.0.0.1",
                    "-addext", "subjectAltName=IP:127.0.0.1,DNS:localhost"], check=True, capture_output=True)
    HAVE_TLS = True
else:
    HAVE_TLS = False
    print("   (openssl lipsește: sar peste testele cu TLS)")


class MiniSMTP(threading.Thread):
    """Server SMTP minimal: EHLO, STARTTLS, AUTH PLAIN, MAIL, RCPT, DATA, QUIT. `mode`: plain | ssl | starttls | nostarttls."""
    def __init__(self, mode, refuse_rcpt=None, good=(USER, PW)):
        super().__init__(daemon=True)
        self.mode, self.refuse_rcpt, self.good = mode, refuse_rcpt, good
        self.s = socket.socket()
        self.s.bind(("127.0.0.1", 0))
        self.s.listen(5)
        self.s.settimeout(15)
        self.port = self.s.getsockname()[1]
        self.cmds, self.messages, self.auth_clear, self.auth_ok, self.rcpts, self.mail_from = [], [], 0, 0, [], []
        self.ctx = None
        if mode in ("ssl", "starttls"):
            self.ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            self.ctx.load_cert_chain(str(CERT), str(KEY))

    def run(self):
        while True:
            try:
                c, _ = self.s.accept()
            except OSError:
                return
            try:
                self.handle(c)
            except Exception as ex:
                self.cmds.append(f"EROARE SERVER {type(ex).__name__}: {ex}")
            finally:
                try:
                    c.close()
                except OSError:
                    pass

    def handle(self, c):
        c.settimeout(10)
        tls = False
        if self.mode == "ssl":
            c = self.ctx.wrap_socket(c, server_side=True)
            tls = True
        buf = bytearray()

        def line():
            nonlocal buf
            while b"\r\n" not in buf:
                d = c.recv(4096)
                if not d:
                    return None
                buf += d
            i = buf.index(b"\r\n")
            ln = bytes(buf[:i]).decode("utf-8", "replace")
            del buf[:i + 2]
            return ln

        def say(x):
            c.sendall((x + "\r\n").encode())
        say("220 mini ESMTP")
        while True:
            ln = line()
            if ln is None:
                return
            verb = ln.split(" ")[0].upper()
            self.cmds.append("AUTH ***" if verb == "AUTH" else ln)
            if verb == "EHLO":
                ext = ["250-mini", "250-AUTH PLAIN"]
                if self.mode == "starttls" and not tls:
                    ext.append("250-STARTTLS")
                ext.append("250 8BITMIME")
                c.sendall(("\r\n".join(ext) + "\r\n").encode())
            elif verb == "STARTTLS":
                say("220 ready")
                c = self.ctx.wrap_socket(c, server_side=True)
                tls, buf = True, bytearray()
            elif verb == "AUTH":
                if not tls:
                    self.auth_clear += 1
                parts = ln.split(" ")
                try:
                    _, user, pw = base64.b64decode(parts[2]).decode().split("\0")
                except Exception:
                    say("501 bad")
                    continue
                if (user, pw) == tuple(self.good):
                    self.auth_ok += 1
                    say("235 2.7.0 ok")
                else:
                    say("535 5.7.8 credențiale respinse")
            elif verb == "MAIL":
                self.mail_from.append(ln)
                say("250 ok")
            elif verb == "RCPT":
                self.rcpts.append(ln)
                if self.refuse_rcpt and self.refuse_rcpt.lower() in ln.lower():
                    say("550 5.1.1 user unknown")
                else:
                    say("250 ok")
            elif verb == "DATA":
                say("354 go")
                data = bytearray()
                while b"\r\n.\r\n" not in (bytes(data[-5:]) if len(data) >= 5 else b"") and not data.endswith(b"\r\n.\r\n"):
                    d = c.recv(65536)
                    if not d:
                        return
                    data += d
                body = bytes(data[:-5]) if data.endswith(b"\r\n.\r\n") else bytes(data)
                self.messages.append(body.replace(b"\r\n..", b"\r\n."))
                say("250 queued")
            elif verb == "QUIT":
                say("221 bye")
                return
            else:
                say("250 ok")

    def stop(self):
        try:
            self.s.close()
        except OSError:
            pass


REAL_CTX = ssl.create_default_context


def trusting_ctx(*a, **k):
    ctx = REAL_CTX()
    ctx.load_verify_locations(str(CERT))
    return ctx


# 7a. MIME prin server plin (fără TLS), cu fabrica injectată
srv = MiniSMTP("plain")
srv.start()
st_local = dict(st, host="127.0.0.1", port=srv.port)
ea.send_email(st_local, msg, smtp_factory=lambda h, p, t: smtplib.SMTP(h, p, timeout=t))
assert srv.auth_ok == 1 and len(srv.messages) == 1 and len(srv.rcpts) == 2 and USER in srv.mail_from[0]
got = email_pkg.message_from_bytes(srv.messages[0], policy=policy.default)
assert got["Subject"] == msg["subject"] and got["From"] == USER and TO1 in got["To"] and TO2 in got["To"]
norm = lambda x: x.replace("\r\n", "\n").strip()                      # pe fir liniile se termină cu CRLF
assert norm(got.get_body(("plain",)).get_content()) == norm(msg["text"]) and norm(got.get_body(("html",)).get_content()) == norm(msg["html"])
assert "Lillestrøm" in got.get_body(("plain",)).get_content() and "§" not in got["Subject"]
# autentificare respinsă
st_bad = dict(st_local, password="wrong pass word")
try:
    ea.send_email(st_bad, msg, smtp_factory=lambda h, p, t: smtplib.SMTP(h, p, timeout=t))
    raise AssertionError
except ea.EmailError as e:
    assert "SMTPAuthenticationError" in str(e) and "535" in str(e)
    assert "altă parolă" not in str(e)
n_conn = len(srv.cmds)
# parolă cu diacritice: eroare clară, fără conectare
try:
    ea.send_email(dict(st_local, password="parolă"), msg, smtp_factory=lambda h, p, t: smtplib.SMTP(h, p, timeout=t))
    raise AssertionError
except ea.EmailError as e:
    assert "non-ASCII" in str(e) and "parolă" not in str(e)
assert len(srv.cmds) == n_conn, "nu s-a conectat"
srv.stop()
# 7b. destinatar refuzat de server
srv = MiniSMTP("plain", refuse_rcpt=TO2)
srv.start()
try:
    ea.send_email(dict(st, host="127.0.0.1", port=srv.port), msg, smtp_factory=lambda h, p, t: smtplib.SMTP(h, p, timeout=t))
    raise AssertionError
except ea.EmailError as e:
    assert "refuzat 1 din 2" in str(e), e
    secrets_absent(e)
assert len(srv.messages) == 1, "ceilalți destinatari primesc mesajul"
srv.stop()
if HAVE_TLS:
    real_ctx = REAL_CTX
    ea.ssl.create_default_context = trusting_ctx
    try:
        # 7c. SSL de la început (portul 465 al fabricii implicite)
        srv = MiniSMTP("ssl")
        srv.start()
        old_port = ea.SSL_PORT
        ea.SSL_PORT = srv.port
        ea.send_email(dict(st, host="127.0.0.1", port=srv.port), msg)
        ea.SSL_PORT = old_port
        assert srv.auth_ok == 1 and srv.auth_clear == 0 and len(srv.messages) == 1, srv.cmds
        assert email_pkg.message_from_bytes(srv.messages[0], policy=policy.default)["Subject"] == msg["subject"]
        # certificat necunoscut -> eșec (nu se dezactivează verificarea)
        ea.ssl.create_default_context = real_ctx
        try:
            ea.SSL_PORT = srv.port
            ea.send_email(dict(st, host="127.0.0.1", port=srv.port), msg)
            raise AssertionError("trebuia să refuze certificatul necunoscut")
        except ea.EmailError as e:
            assert "SSLCertVerificationError" in str(e) or "SSLError" in str(e) or "certificate" in str(e).lower(), e
            secrets_absent(e)
        finally:
            ea.SSL_PORT = old_port
        assert srv.auth_ok == 1, "parola n-a ajuns la un server cu certificat nesigur"
        srv.stop()
        ea.ssl.create_default_context = trusting_ctx
        # 7d. STARTTLS pe alt port
        srv = MiniSMTP("starttls")
        srv.start()
        ea.send_email(dict(st, host="127.0.0.1", port=srv.port), msg)
        assert srv.auth_ok == 1 and srv.auth_clear == 0 and len(srv.messages) == 1 and "STARTTLS" in srv.cmds, srv.cmds
        srv.stop()
        # 7e. server fără STARTTLS: parola NU se trimite
        srv = MiniSMTP("nostarttls")
        srv.start()
        try:
            ea.send_email(dict(st, host="127.0.0.1", port=srv.port), msg)
            raise AssertionError("trebuia să refuze trimiterea necriptată")
        except ea.EmailError as e:
            assert "STARTTLS" in str(e), e
            secrets_absent(e)
        assert not any(c.startswith("AUTH") for c in srv.cmds) and srv.auth_clear == 0 and not srv.messages, srv.cmds
        srv.stop()
    finally:
        ea.ssl.create_default_context = real_ctx
print("   ok")

# ---------------------------------------------------------------------------
print("8. CLI")
pp = tmp / "payload.json"
pp.write_text(json.dumps(payload()), encoding="utf-8")
logs.clear()
reset()
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c1.json")], env=ENV, smtp_factory=FakeSMTP, log=log) == 0 and len(FakeSMTP.sent) == 1
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c1.json")], env=ENV, smtp_factory=FakeSMTP, log=log) == 0 and len(FakeSMTP.sent) == 1, "a doua oară nu retrimite"
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c2.json"), "--only", "off"], env=ENV, smtp_factory=FakeSMTP, log=log) == 0 and len(FakeSMTP.sent) == 1
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c2.json")], env=dict(ENV, EMAIL_ONLY="off"), smtp_factory=FakeSMTP, log=log) == 0 and len(FakeSMTP.sent) == 1
assert ea.main(["--payload", str(tmp / "lipsa.json")], env=ENV, smtp_factory=FakeSMTP, log=log) == 1
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c3.json"), "--dry-run"], env={}, smtp_factory=FakeSMTP, log=log) == 0 and not (tmp / "c3.json").exists()
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c4.json")], env={}, smtp_factory=FakeSMTP, log=log) == 0 and not (tmp / "c4.json").exists(), "fără secrete: nu e eroare"
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c5.json"), "--only", "evening"], env=ENV, smtp_factory=FakeSMTP, log=log) == 0, "seara fără propuneri cu rezultat: nimic de trimis"
FakeSMTP.fail_login = smtplib.SMTPAuthenticationError(535, PW.encode())
assert ea.main(["--payload", str(pp), "--state", str(tmp / "c6.json")], env=ENV, smtp_factory=FakeSMTP, log=log) == 1, "trimitere eșuată -> cod 1"
FakeSMTP.fail_login = None
n0 = len(FakeSMTP.sent)
assert ea.main(["--test"], env=ENV, smtp_factory=FakeSMTP, log=log) == 0 and len(FakeSMTP.sent) == n0 + 1 and FakeSMTP.sent[-1][0]["Subject"] == "Tabloul zilei · e-mail de probă"
assert ea.main(["--test"], env={}, smtp_factory=FakeSMTP, log=log) == 1, "proba fără secrete: cod 1 (altfel ai crede că merge)"
assert ea.main(["--notify-failure", "Rularea a eșuat <b>x</b>"], env=ENV, smtp_factory=FakeSMTP, log=log) == 0 and FakeSMTP.sent[-1][0]["Subject"] == "Tabloul zilei: rularea a eșuat"
assert "&lt;b&gt;x&lt;/b&gt;" in FakeSMTP.sent[-1][0].get_body(("html",)).get_content()
assert ea.main(["--notify-failure", "x"], env={}, smtp_factory=FakeSMTP, log=log) == 0
secrets_absent(*logs)
shutil.rmtree(tmp, ignore_errors=True)
print("   ok")
print("TOATE TESTELE DE E-MAIL AU TRECUT")
