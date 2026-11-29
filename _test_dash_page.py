"""Test cap-coadă (date sintetice, fără rețea): panourile noi din «Istoric» și cele 3 propuneri ale zilei, în browser la 400 px.
Cinci «rulări» (13.10 .. 10.11) cu același folder de istoric -> 4 săptămâni cu predicții «forward» evaluate, 2 competiții.
  * payload: săptămânile (luni–duminică) însumează exact meciurile «forward»; ligile la fel; fiecare rând = recalculat de mână din registru;
  * pagină: implicit se arată «Real (ante-meci)»; tabelul pe ligă are câte un rând pe competiție + Total, cu aceleași cifre ca payload-ul;
    graficul pe săptămâni are câte o bară pe săptămână; tabelul de niveluri (Sigur/Mediu/Riscant) are n-urile din payload;
    comutatorul «Reconstituit» schimbă toate cele trei panouri și rămâne după reîncărcare; tooltip-ul barei spune săptămâna și numărul de meciuri;
  * cardurile «Sigur / Mediu / Riscant» din tab-ul de pariuri; fără erori JS; fără scroll orizontal la 400 px;
  * banner «Pagina nu e proaspătă» doar dacă pagina are peste 12 ore (ceas simulat).
"""
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_history as ch
import cups_inference as ci
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta", "Epsilon", "Zeta", "Eta", "Theta"]


def world(known_until, seed=11):
    rng = np.random.default_rng(seed)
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
                hg = int(rng.poisson(np.exp(0.4 + 0.5 * (strength[i] - strength[j]))))
                ag = int(rng.poisson(np.exp(0.2 - 0.5 * (strength[i] - strength[j]))))
                played = when < pd.Timestamp(known_until)
                recs.append(dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG",
                                 Home=ids[i], Away=ids[j], HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan,
                                 Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played))
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg


def run(hd, today, known_until, now):
    M, reg = world(known_until)
    eng = ci.CupEngine(M, reg, today=pd.Timestamp(today))
    return cs.build_payload(eng, today=today, days_back=14, days_ahead=15, summary={}, history_dir=hd, now=now), M


RUNS = [("2026-10-13", "2026-10-14", "2026-10-13 09:00"), ("2026-10-20", "2026-10-15", "2026-10-20 10:00"), ("2026-10-27", "2026-10-22", "2026-10-27 10:00"),
        ("2026-11-03", "2026-10-29", "2026-11-03 10:00"), ("2026-11-10", "2026-11-05", "2026-11-10 10:00")]

print("=" * 70)
print("Istoric: acuratețe pe ligă / pe săptămână / cele 3 niveluri — payload + browser 400px")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    hd = td / "history"
    for t, k, n in RUNS:
        P, M = run(hd, t, k, n)
    H = P["history"]
    led = ch.load_ledger(hd / "ledger.csv")
    fw = led[led["kind"] == "forward"]

    # --- payload: săptămâni și ligi recalculate de mână din rândurile evaluate
    wk, lg = H["weekly"]["forward"], H["leagues"]["forward"]
    assert sum(r["n"] for r in wk) == H["forward"]["n"] == sum(g["n"] for g in lg.values()), (H["forward"]["n"], [r["n"] for r in wk])
    assert len(wk) >= 3 and all(pd.Timestamp(r["w"]).dayofweek == 0 for r in wk), [r["w"] for r in wk]              # săptămâna începe luni
    assert [r["w"] for r in wk] == sorted(r["w"] for r in wk)
    assert set(lg) == {"CL", "LEAGUE_ENG"}, set(lg)
    for r in wk:
        assert sum(c[1] for c in r["comps"].values()) == r["n"], r
        assert all(0 <= c[0] <= c[1] for c in r["comps"].values())
    tiers = H["bets"]["forward"]["tiers"]
    assert tiers["safe"] and tiers["safe"]["n"] >= 3
    assert sum(r["tiers"]["safe"]["n"] for r in H["bets"]["forward"]["weekly"] if "safe" in r["tiers"]) == tiers["safe"]["n"]

    html = cs.render_html(P, standalone=True)
    out = td / "index.html"
    out.write_text(html, encoding="utf-8")
    print(f"payload ok: {len(wk)} săptămâni, {len(lg)} competiții, {H['forward']['n']} meciuri «forward», {tiers['safe']['n']} zile «sigur»")

    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("SKIP browser — playwright indisponibil")
        raise SystemExit(0)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 400, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(out.as_uri())
            page.wait_for_selector(".tabs button", timeout=10000)
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#dash .panel", timeout=5000)
            panel = lambda title: page.locator("#dash .panel", has=page.locator("h2", has_text=title)).first      # noqa: E731
            pl, pw_, pt = panel("Acuratețe pe ligă"), panel("Acuratețe pe săptămână"), panel("Cele 3 pariuri")

            def pressed(p):
                return p.locator("[data-hk][aria-pressed=true]").get_attribute("data-hk")
            assert pressed(pl) == pressed(pw_) == pressed(pt) == "forward", "implicit trebuie să fie «Real (ante-meci)»"
            # tabelul pe ligă: câte un rând pe competiție + Total, cu n-urile din payload
            rows = pl.locator("table.cmp").first.locator("tr").all()
            texts = [[c.inner_text().strip() for c in r.locator("td").all()] for r in rows[1:]]
            names = {t[0].replace("\n", " "): int(t[1]) for t in texts}
            assert names == {"Champions League": lg["CL"]["n"], "Premier League": lg["LEAGUE_ENG"]["n"], "Total": H["forward"]["n"]}, names
            assert all(t[4] == "puține meciuri" for t in texts), ("sub 30 de meciuri: nicio concluzie «peste/sub baza gazdei»", texts)
            # graficul pe săptămâni: o bară pe săptămână; tabelul: un rând pe săptămână, cele mai noi primele
            assert pw_.locator("path.wbar").count() == len(wk)
            wrows = pw_.locator("table.cmp").first.locator("tr").all()[1:]
            assert len(wrows) == len(wk) and [int(r.locator("td").nth(1).inner_text()) for r in wrows] == [r["n"] for r in reversed(wk)]
            # tooltip la hover: săptămâna + meciuri + «mereu gazda»
            bar = pw_.locator("path.wbar").first
            bar.scroll_into_view_if_needed()
            page.wait_for_timeout(400)                                       # derularea (posibil lină) trebuie să se termine: un «scroll» ascunde tooltip-ul
            bb = bar.bounding_box()
            page.mouse.move(bb["x"] + bb["width"] / 2 - 3, bb["y"] + bb["height"] - 2)
            page.mouse.move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] - 2)
            page.wait_for_selector(".tip:not([hidden])", timeout=2000)
            tip = page.inner_text(".tip")
            assert "real (ante-meci)" in tip and "4 meciuri" in tip and "mereu gazda" in tip, tip
            # niveluri: n-urile din payload
            trs = pt.locator("table.cmp").first.locator("tr").all()[1:]
            got = {r.locator("td").nth(0).inner_text().split("\n")[0].strip(): r.locator("td").nth(1).inner_text().strip() for r in trs}
            assert got == {"Sigur": str(tiers["safe"]["n"]), "Mediu": str((tiers["medium"] or {"n": 0})["n"]), "Riscant": str((tiers["risky"] or {"n": 0})["n"])}, got
            assert pt.locator("table.cmp").nth(1).locator("tr").count() - 1 == len(H["bets"]["forward"]["weekly"])
            # comutatorul: «Reconstituit» schimbă cele trei panouri și rămâne după reîncărcare
            pl.locator('[data-hk="retro"]').click()
            assert pressed(panel("Acuratețe pe ligă")) == pressed(panel("Acuratețe pe săptămână")) == pressed(panel("Cele 3 pariuri")) == "retro"
            wr = H["weekly"]["retro"]
            assert panel("Acuratețe pe săptămână").locator("path.wbar").count() == len(wr)
            page.reload()
            page.wait_for_selector(".tabs button", timeout=10000)
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#dash .panel", timeout=5000)
            assert pressed(panel("Acuratețe pe ligă")) == "retro", "alegerea trebuie să rămână după reîncărcare"
            panel("Acuratețe pe ligă").locator('[data-hk="forward"]').click()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (Istoric)"
            # tab-ul de pariuri: cele trei carduri pentru o zi cu propuneri «forward»
            day = max(d for d, b in P["bets"].items() if b.get("mode") == "forward" and (b.get("tiers") or {}).get("safe"))             # ultima zi cu propunere «sigur» (11-04)
            page.click('.tabs button[data-tab="match"]')
            page.click(f'[data-d="{day}"]')
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector("#betsv .tier", timeout=5000)
            cards = page.locator("#betsv .tiers").first.locator("article.tier")
            assert cards.count() == 3
            heads = [cards.nth(i).locator(".th b").inner_text() for i in range(3)]
            assert [h.lower() for h in heads] == ["sigur", "mediu", "riscant"], heads                      # CSS le scrie cu majuscule
            assert (cards.nth(0).get_attribute("class") or "").find("none") < 0, "în ziua aleasă «sigur» are propunere"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (Pariuri)"
            assert not errors, errors
            # ceas simulat: pagina generată acum 16 zile -> banner; pagina «de acum 2 ore» -> fără banner
            for iso, expect in (("2026-11-26T12:00:00Z", True), ("2026-11-10T12:00:00Z", False)):
                pg2 = browser.new_page(viewport={"width": 400, "height": 900})
                pg2.clock.install(time=iso)
                pg2.goto(out.as_uri())
                pg2.wait_for_selector(".tabs button", timeout=10000)
                has = pg2.locator("details.banner", has_text="Pagina nu e proaspătă").count() > 0
                assert has == expect, (iso, has)
                pg2.close()
            browser.close()
        print("browser ok: implicit «Real», tabele = payload, bară/săptămână, tooltip, comutator (persistent), 3 carduri, banner doar peste 12 h, fără scroll orizontal, fără erori JS")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
            print("SKIP browser — Chromium indisponibil:", str(exc).splitlines()[0])
        else:
            raise
print("\nTOATE TESTELE panourilor din Istoric AU TRECUT.")
