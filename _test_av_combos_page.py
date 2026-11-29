"""
Test în browser (400 px, deschis din fișier) pentru pagina cu loturi / absenți (README 8.21) și combinații:
  * fila «Pariuri propuse» arată secțiunea «Combinații» cu cardurile, cota minimă, nota despre marjă; câmpul «Cota la casa ta» merge și apare în jurnal
  * fișa unui meci cu loturi: «Loturi de start și absenți», formația, absenții ca insigne, marcatorii scoși; insigna «titular» în tabelul de marcatori; nota «nu schimbă 1X2»
  * fără API: nicio secțiune de loturi; nicio eroare JS, fără scroll orizontal la 400 px, în ambele teme
Date sintetice; răspunsurile API sunt făcute de mână.
"""
import logging
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_inference as ci
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
try:
    from playwright.sync_api import sync_playwright
except Exception:
    print("SKIP browser — playwright indisponibil")
    raise SystemExit(0)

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


class Resp:
    def __init__(self, body):
        self.status_code, self._b, self.text, self.headers = 200, body, "", {"x-ratelimit-requests-remaining": "80"}

    def json(self):
        return self._b


M, REG = make_world()
ENG = ci.CupEngine(M, REG, today=TODAY)
base = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={})
m0 = [m for m in base["matches"] if m["comp"] == "CL" and not m["res"] and not m["missing_result"]][0]
day = pd.Timestamp(m0["date"]).strftime("%Y-%m-%d")
hn, an = m0["h"]["name"], m0["a"]["name"]
star = m0["scorers"]["h"][0]["n"]
second = m0["scorers"]["h"][1]["n"]
fid = 4242


def short(n):
    p = n.split(" ")
    return p[0][0] + ". " + p[-1]


def api(url, params=None, headers=None, timeout=None):
    path = url.split(".io/")[1]
    if path == "fixtures":
        body = [{"fixture": {"id": fid, "date": f"{day}T20:00:00+00:00", "status": {"short": "NS"}}, "league": {"id": 2}, "teams": {"home": {"id": 1, "name": hn}, "away": {"id": 2, "name": an}}}] if params["date"] == day else []
    elif path == "injuries":
        body = [{"player": {"name": short(star), "type": "Missing Fixture", "reason": "Hamstring Injury"}, "team": {"id": 1}, "fixture": {"id": fid}},
                {"player": {"name": "Z. Doubt", "type": "Questionable", "reason": "Knock"}, "team": {"id": 2}, "fixture": {"id": fid}}] if params["date"] == day else []
    else:
        xi = [short(second)] + [f"P. P{i}" for i in range(10)]
        body = [{"team": {"id": 1}, "formation": "4-3-3", "startXI": [{"player": {"name": n, "number": i, "pos": "M"}} for i, n in enumerate(xi)], "substitutes": [{"player": {"name": "B. Bench"}}]},
                {"team": {"id": 2}, "formation": "4-4-2", "startXI": [{"player": {"name": f"Q. Q{i}", "number": i, "pos": "M"}} for i in range(11)], "substitutes": []}]
    return Resp({"get": path, "parameters": params, "errors": [], "results": len(body), "paging": {}, "response": body})


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    NOW = pd.Timestamp(day) + pd.Timedelta(hours=19, minutes=30)
    P1 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW, history_dir=td / "h", availability_key="K", availability_get=api)
    P0 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW, history_dir=td / "h0")
    f1, f0 = td / "av.html", td / "noav.html"
    f1.write_text(cs.render_html(P1, standalone=True), encoding="utf-8")
    f0.write_text(cs.render_html(P0, standalone=True), encoding="utf-8")
    assert "av" in {m["id"]: m for m in P1["matches"]}[m0["id"]]
    cdays = [d for d, bb in sorted(P1["bets"].items()) if any(c["hit"] is None for c in bb["combos"])]
    assert cdays, "în lumea sintetică trebuie să existe măcar o zi cu combinații de jucat"
    cday = cdays[0]
    ncomb_day = len(P1["bets"][cday]["combos"])
    print("zi cu combinații:", cday, [c["kind"] for c in P1["bets"][cday]["combos"]])
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        for scheme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": 400, "height": 900}, color_scheme=scheme)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f1.as_uri())
            page.evaluate("localStorage.clear()")
            page.reload()
            page.wait_for_selector(".tabs button", timeout=10000)
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", day)
            # --- meciuri: fișa meciului cu loturi ---
            page.click('.tabs button[data-tab="match"]') if page.query_selector('.tabs button[data-tab="match"]') else None
            page.evaluate("(id) => { const b = document.querySelector('[data-more=\"' + id + '\"]'); if (b) b.click(); }", m0["id"])
            page.wait_for_selector(".detail", timeout=5000)
            det = page.inner_text(f'[data-id="{m0["id"]}"] .detail')
            assert "loturi de start și absenți" in det.lower() and "4-3-3" in det and "4-4-2" in det, det[:600]
            assert "Hamstring Injury" in det and "accidentat" in det and "incert" in det, "absenții apar ca insigne, cu motivul"
            assert f"Scoși din tabelul de marcatori: {star}" in det, det
            assert "nu schimbă probabilitățile 1X2" in det
            assert page.query_selector(f'[data-id="{m0["id"]}"] .detail .badge.good') is not None, "insigna «titular»"
            if os.environ.get("SHOTS") and scheme == "light":
                page.query_selector(f'[data-id="{m0["id"]}"] .detail section:has(h4:text("Loturi"))').screenshot(path=os.environ["SHOTS"] + "/av_section.png")
                page.query_selector(f'[data-id="{m0["id"]}"] .detail section:has(h4:text("Cine ar putea marca"))').screenshot(path=os.environ["SHOTS"] + "/av_scorers.png")
            tabel = page.inner_text(f'[data-id="{m0["id"]}"] .detail section:has(h4:text("Cine ar putea marca"))')
            assert star not in tabel and "titular" in tabel, tabel
            # --- pariuri: combinații ---
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", cday)
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector("#betsv .bsec", timeout=5000)
            bt = page.inner_text("#betsv")
            if True:
                assert "combinații" in bt.lower() and "cotă minimă" in bt and "marja casei" in bt, bt[:800]
                inp = page.query_selector('#betsv .tier .bo input')
                assert inp is not None
                inp.fill("2.10")
                inp.dispatch_event("input")
                page.wait_for_timeout(200)
                assert page.query_selector('#betsv .tier .bo .vdw .vd') is not None, "verdictul apare lângă combinație"
            if os.environ.get("SHOTS") and scheme == "light":
                page.query_selector("#betsv .bsec:has(h3:text('Combinații'))").screenshot(path=os.environ["SHOTS"] + "/combos.png")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"scroll orizontal la 400px ({scheme})"
            # --- istoric: rândurile pe combinații + panoul API-Football ---
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#dash .panel", timeout=5000)
            ht = page.inner_text("#dash")
            assert "În același meci" in ht and "Dublă de duble șanse" in ht, "rândurile combinațiilor în «Pariurile propuse: cât au ieșit»"
            assert "loturi și absenți (api-football)" in ht.lower()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"scroll orizontal la 400px, istoric ({scheme})"
            assert not errors, errors
            if scheme == "light":
                page.screenshot(path=str(td / "shot_light.png"), full_page=False)
            ctx.close()
        # --- fără API ---
        ctx = browser.new_context(viewport={"width": 400, "height": 900})
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f0.as_uri())
        page.wait_for_selector(".tabs button", timeout=10000)
        page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", day)
        page.evaluate("(id) => { const b = document.querySelector('[data-more=\"' + id + '\"]'); if (b) b.click(); }", m0["id"])
        page.wait_for_selector(".detail", timeout=5000)
        det0 = page.inner_text(f'[data-id="{m0["id"]}"] .detail')
        assert "loturi de start și absenți" not in det0.lower() and "nu știu titularii și accidentările" in det0
        assert not errors, errors
        browser.close()
print("OK — fișa meciului cu loturi / absenți / insigne, secțiunea Combinații cu câmp de cotă, rânduri în Istoric, 400 px fără scroll orizontal, light + dark, fără erori JS, fără API nu apare nimic nou.")
