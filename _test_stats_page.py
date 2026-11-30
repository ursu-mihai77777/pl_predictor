"""
Test în browser (400 px) pentru statisticile de meci în pagină (README 8.22):
  * fișa unui meci de campionat de jucat: panoul «Statistici de meci (model)» cu piețele și nota «n-am cote»; meciurile din cupe nu-l au
  * fila «Pariuri propuse»: secțiunea «Statistici propuse» cu propunerile zilei (probabilitate, frecvență obișnuită, cât a ieșit în test); eroare afișată clar când statisticile n-au mers
  * fila «Istoric»: panoul «Statistici de meci: ce s-a dovedit în test» cu tabelul pe piețe și rândul «Nu bat casa»
  * fără statistici: nicio secțiune; nicio eroare JS; fără scroll orizontal la 400 px, în ambele teme
Date sintetice (`_stats_fixture.py`), referința reală `stats_experiment.json`.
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
import stats_site as ss
from _stats_fixture import make_history

logging.disable(logging.CRITICAL)
try:
    from playwright.sync_api import sync_playwright
except Exception:
    print("SKIP browser — playwright indisponibil")
    raise SystemExit(0)

TODAY = pd.Timestamp("2026-10-21")
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta FC", "Epsilon", "Zeta", "Eta", "Theta"]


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
                recs.append(dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG", Home=ids[i], Away=ids[j],
                                 HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan, HomeScorers=[], AwayScorers=[],
                                 Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played))
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg, ids


M, REG, IDS = make_world()
ENG = ci.CupEngine(M, REG, today=TODAY)
REF = ss.load_reference()
HIST, _ = make_history(IDS, team_sd=0.35, seed=9)           # efecte mari de echipă: ca să existe propuneri în datele sintetice

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    NOW = pd.Timestamp("2026-10-20 08:00")
    P1 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW, history_dir=td / "h", stats_cache_dir=td, stats_ref=REF, stats_history=HIST)
    P0 = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW, history_dir=td / "h0")
    PE = cs.build_payload(ENG, today=TODAY, days_back=30, days_ahead=14, benchmark={}, now=NOW, history_dir=td / "he", stats_cache_dir=td, stats_ref=REF, stats_history=HIST.iloc[:40])
    assert not P1["stats"].get("error"), P1["stats"]
    NOTE = "ultimul meci cu statistici din date e din 2026-09-03: sezonul curent nu s-a putut citi, deci echipele sunt la nivelul acelei date"
    P1["stats"]["report"]["notes"] = [NOTE]
    assert P0["stats"] is None and PE["stats"].get("error")
    st_m = [m for m in P1["matches"] if m.get("st")]
    cup_m = [m for m in P1["matches"] if m["comp"] == "CL" and not m["res"] and not m["missing_result"]]
    assert st_m and cup_m and all(m["comp"] == "LEAGUE_ENG" and not m["res"] for m in st_m)
    assert not any("st" in m for m in cup_m)
    pick_days = sorted(d for d, v in P1["stats"]["picks"].items() if v)
    assert pick_days, "în lumea sintetică trebuie să existe măcar o zi cu statistici propuse"
    day = pick_days[0]
    mm = [m for m in st_m if m["date"] == day] or st_m
    m0 = mm[0]
    print("zi cu propuneri:", day, [p["text"] for p in P1["stats"]["picks"][day]], "| meci cu panou:", m0["id"])
    f1, f0, fe = td / "st.html", td / "nost.html", td / "err.html"
    f1.write_text(cs.render_html(P1, standalone=True), encoding="utf-8")
    f0.write_text(cs.render_html(P0, standalone=True), encoding="utf-8")
    fe.write_text(cs.render_html(PE, standalone=True), encoding="utf-8")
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
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", m0["date"])
            page.evaluate("(id) => { const b = document.querySelector('[data-more=\"' + id + '\"]'); if (b) b.click(); }", m0["id"])
            page.wait_for_selector(".detail", timeout=5000)
            det = page.inner_text(f'[data-id="{m0["id"]}"] .detail')
            assert "statistici de meci (model)" in det.lower(), det[:500]
            assert "Faulturi" in det or "Suturi" in det or "Cornere" in det
            assert "n-am cote" in det and "șansa de «peste»" in det.lower(), det
            assert NOTE in det, "avertismentul de date vechi apare în panoul meciului"
            sect = page.query_selector(f'[data-id="{m0["id"]}"] .detail section:has(h4:text("Statistici de meci"))')
            assert sect is not None and page.evaluate("(e) => e.scrollWidth <= e.parentElement.clientWidth + 1", sect), "panoul nu iese din ecran"
            if os.environ.get("SHOTS") and scheme == "light":
                sect.screenshot(path=os.environ["SHOTS"] + "/stats_panel.png")
            # meci din cupă: fără panou
            cm = cup_m[0]
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", cm["date"])
            page.evaluate("(id) => { const b = document.querySelector('[data-more=\"' + id + '\"]'); if (b) b.click(); }", cm["id"])
            page.wait_for_selector(f'[data-id="{cm["id"]}"] .detail', timeout=5000)
            assert "statistici de meci (model)" not in page.inner_text(f'[data-id="{cm["id"]}"] .detail').lower(), "cupele n-au statistici"
            # pariuri
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", day)
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector("#betsv .bsec", timeout=5000)
            sec = page.query_selector("#betsv .bsec:has(h3:text('Statistici propuse'))")
            assert sec is not None, page.inner_text("#betsv")[:600]
            st_txt = sec.inner_text()
            assert "în general" in st_txt and "nu știu ce cotă" in st_txt
            assert NOTE in st_txt and st_txt.index(NOTE) < st_txt.index("în general"), "avertismentul stă deasupra propunerilor"
            if os.environ.get("SHOTS") and scheme == "light":
                sec.screenshot(path=os.environ["SHOTS"] + "/stats_picks.png")
            n_art = len(P1["stats"]["picks"][day])
            assert len(sec.query_selector_all("article.bet")) == n_art, (n_art, st_txt[:300])
            assert "o singură alegere pe meci" in st_txt.lower() and "nu sunt comparate cu cote" in st_txt.lower()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"scroll orizontal la 400px ({scheme})"
            # istoric
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#dash .panel", timeout=5000)
            ht = page.inner_text("#dash")
            assert "statistici de meci: ce s-a dovedit în test" in ht.lower() and "nu bat casa" in ht.lower(), ht[:300]
            page.evaluate("[...document.querySelectorAll('#dash .panel')].find(p => p.querySelector('h2').textContent.includes('Statistici de meci')).querySelector('details').open = true")
            tb = page.inner_text("#dash .panel:has(h2:text('Statistici de meci')) details")
            assert "faulturi" in tb.lower() and "cornere" in tb.lower() and "bun" in tb.lower() and "slab" in tb.lower(), tb[:400]
            if os.environ.get("SHOTS") and scheme == "light":
                page.query_selector("#dash .panel:has(h2:text('Statistici de meci'))").screenshot(path=os.environ["SHOTS"] + "/stats_hist.png")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), f"scroll orizontal la 400px, istoric ({scheme})"
            assert not errors, errors
            ctx.close()
        # fără statistici
        ctx = browser.new_context(viewport={"width": 400, "height": 900})
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f0.as_uri())
        page.wait_for_selector(".tabs button", timeout=10000)
        page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", m0["date"])
        page.evaluate("(id) => { const b = document.querySelector('[data-more=\"' + id + '\"]'); if (b) b.click(); }", m0["id"])
        page.wait_for_selector(".detail", timeout=5000)
        assert "statistici de meci" not in page.inner_text(f'[data-id="{m0["id"]}"] .detail').lower()
        page.click('.tabs button[data-tab="bets"]')
        assert "statistici propuse" not in page.inner_text("#betsv").lower()
        page.click('.tabs button[data-tab="hist"]')
        page.wait_for_selector("#dash .panel", timeout=5000)
        assert "ce s-a dovedit în test" not in page.inner_text("#dash").lower()
        assert not errors, errors
        ctx.close()
        # statistici cu eroare
        ctx = browser.new_context(viewport={"width": 400, "height": 900})
        page = ctx.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(fe.as_uri())
        page.wait_for_selector(".tabs button", timeout=10000)
        page.click('.tabs button[data-tab="bets"]')
        page.wait_for_selector("#betsv .bsec", timeout=5000)
        assert "nu s-au calculat" in page.inner_text("#betsv").lower()
        assert not errors, errors
        ctx.close()
        browser.close()
print("\nTOATE TESTELE pagină statistici AU TRECUT")
