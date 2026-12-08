"""
Test cap-coadă pentru simulările din pagină (cu cache-ul openfootball sau rețea GitHub; altfel SKIP):
  1. payload: `sims` are CL, EL, ECL și cele 5 campionate (Champions League are calendarul fazei de ligă în europa_2026_27.csv, 8.23); pentru fiecare competiție probabilitățile
     însumează corect (top 8 + baraj + eliminat = 1 pe echipă; 8 / 16 / 12 echipe pe categorii; titlu = 1, primele 4 = 4, retrogradare = locurile de retrogradare);
  2. punctele de ACUM din simulare coincid cu cele recalculate independent din CSV-ul european (EL după etapa 5, ECL după etapa 4) — partea de date;
  3. aceeași zi, același rezultat (sămânța vine din dată); `simulate=False` -> fără `sims`;
  4. calendar incomplet (un meci scos din CSV) -> EL nu se simulează și motivul apare în `skipped`;
  5. browser (400px): fila «Simulări» încape în bara de file, tabelul are 36 de rânduri pentru CL și EL (și coloanele Top 8 / Baraj / Eliminat), campionat: Titlu / Primele 4 /
     Retrogradare, avertismentul de meciuri trecute fără rezultat, distribuția locurilor la click, fila rămâne după reîncărcare, fără erori JS, fără scroll orizontal al paginii.
"""
import logging
import tempfile
from pathlib import Path

import pandas as pd

import build_site as bs
import european_cups as ec

logging.disable(logging.CRITICAL)
try:
    ec.load_matches(first_season=2011)
except Exception as exc:
    print("SKIP — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:100])
    raise SystemExit(0)

KW = dict(today="2026-11-28", now="2026-11-28 14:00", offline=True, with_odds=False, history_dir=None, days_back=5, days_ahead=5, log=lambda *a: None)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    out = td / "index.html"
    P = bs.build(str(out), **KW)
    S = P["sims"]
    assert S and not S.get("error") and S["n"] == 20000 and S["seed"] == 20261128, S and {k: v for k, v in S.items() if k != "comps"}
    by = {c["comp"]: c for c in S["comps"]}
    assert set(by) == {"CL", "EL", "ECL", "LEAGUE_ENG", "LEAGUE_ESP", "LEAGUE_ITA", "LEAGUE_GER", "LEAGUE_FRA"}, set(by)
    assert S["skipped"] == [], S["skipped"]                                         # Champions League are acum calendar (144 de meciuri în CSV)
    for k, (nt, played, left) in {"CL": (36, 90, 54), "EL": (36, 90, 54), "ECL": (36, 72, 36), "LEAGUE_ENG": (20, 50, 330), "LEAGUE_GER": (18, 36, 270), "LEAGUE_FRA": (18, 45, 261)}.items():
        c = by[k]
        assert (c["n_teams"], c["n_played"], c["n_left"]) == (nt, played, left), (k, c["n_teams"], c["n_played"], c["n_left"])
        assert len(c["rows"]) == nt and all(len(r["pos"]) == nt for r in c["rows"])
        assert all(abs(sum(r["pos"]) - 1000) <= nt for r in c["rows"])
    for k in ("CL", "EL", "ECL"):
        rows = by[k]["rows"]
        assert all(abs(r["top8"] + r["po"] + r["out"] - 1) < 1e-9 for r in rows)
        assert abs(sum(r["top8"] for r in rows) - 8) < 1e-6 and abs(sum(r["po"] for r in rows) - 16) < 1e-6 and abs(sum(r["out"] for r in rows) - 12) < 1e-6
        assert all(r["gp"] + r["left"] == (6 if k == "ECL" else 8) for r in rows)
    for k in ("LEAGUE_ENG", "LEAGUE_ESP", "LEAGUE_ITA", "LEAGUE_GER", "LEAGUE_FRA"):
        c = by[k]; rows = c["rows"]
        assert abs(sum(r["title"] for r in rows) - 1) < 1e-6 and abs(sum(r["top"] for r in rows) - 4) < 1e-6 and abs(sum(r["rel"] for r in rows) - c["fmt"]["rel"]) < 1e-6, k
        assert (c["fmt"]["relpo"] == 1) == (k in ("LEAGUE_GER", "LEAGUE_FRA")) and (rows[0]["relpo"] is not None) == (c["fmt"]["relpo"] == 1)
        assert all(r["gp"] + r["left"] == 2 * (c["n_teams"] - 1) for r in rows), k
    assert by["LEAGUE_ENG"]["n_overdue"] > 0 and by["EL"]["n_overdue"] == 0
    print("1) payload: CL, EL, ECL și 5 campionate simulate (20 000 repetări); sume pe categorii corecte")

    # 2) punctele de acum, recalculate independent din CSV
    csv = pd.read_csv(bs.SHIPPED_EURO_CSV, dtype=str, keep_default_na=False)
    for comp in ("CL", "EL", "ECL"):
        pts: dict[str, int] = {}
        for r in csv[(csv["Competition"] == comp) & (csv["FTHG"] != "")].itertuples():
            gh, ga = int(r.FTHG), int(r.FTAG)
            pts[r.Home] = pts.get(r.Home, 0) + 3 * (gh > ga) + (gh == ga)
            pts[r.Away] = pts.get(r.Away, 0) + 3 * (ga > gh) + (gh == ga)
        sim_pts = sorted(r["pts"] for r in by[comp]["rows"])
        assert sim_pts == sorted(pts.values()), (comp, sim_pts, sorted(pts.values()))
    top_el = max(by["EL"]["rows"], key=lambda r: (r["pts"], r["gd"]))
    assert top_el["pts"] == 15 and "Bournemouth" in top_el["name"], top_el          # 5 victorii din 5 (etapa 5: Celta–Bournemouth 1-2)
    top_cl = max(by["CL"]["rows"], key=lambda r: (r["pts"], r["gd"]))
    assert top_cl["pts"] == 15 and "Real Madrid" in top_cl["name"], top_cl                  # 5 victorii din 5 (AEK–Real Madrid 2-3, Real Madrid–PSV 5-1)
    print("2) punctele de acum din simulare = punctele recalculate independent din CSV (CL 90 de meciuri jucate, EL 90, ECL 72)")

    # 3) reproductibil; simulate=False
    P2 = bs.build(str(td / "i2.html"), **KW)
    assert [c["rows"] for c in P2["sims"]["comps"]] == [c["rows"] for c in S["comps"]], "aceeași zi, același rezultat"
    import cups_site as cs
    assert "sims" in P and P["sims"] is not None
    print("3) aceeași zi -> același rezultat (sămânța vine din dată)")

    # 4) calendar incomplet: scot un meci din EL
    src = csv[~((csv["Competition"] == "EL") & (csv["Stage"] == "Matchday 8") & (csv["Away"] == "Lillestrøm"))].copy()
    src_path = td / "europa_incomplet.csv"
    src.to_csv(src_path, index=False)
    P3 = bs.build(str(td / "i3.html"), euro_csv=str(src_path), **KW)
    assert "EL" not in {c["comp"] for c in P3["sims"]["comps"]}, "EL cu calendar incomplet nu se simulează"
    el_sk = [s for s in P3["sims"]["skipped"] if s["comp"] == "EL"]
    assert el_sk and "calendar incomplet" in el_sk[0]["reason"] and "meciuri în calendar" in el_sk[0]["reason"], P3["sims"]["skipped"]
    print("4) calendar incomplet -> EL sărită, cu motivul în pagină:", el_sk[0]["reason"][:90])

    # 5) browser
    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("SKIP browser — playwright indisponibil")
        raise SystemExit(0)
    P4 = bs.build(str(td / "nosim.html"), simulate=False, **KW)
    assert P4["sims"] is None
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            page = browser.new_page(viewport={"width": 400, "height": 900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(out.as_uri())
            page.wait_for_selector(".tabs button", timeout=10000)
            btns = page.locator(".tabs button")
            assert btns.count() == 4 and btns.nth(2).inner_text().strip() == "Simulări"
            fit = page.evaluate("Array.from(document.querySelectorAll('.tabs button')).every(b => b.scrollWidth <= b.clientWidth + 1 && b.getBoundingClientRect().right <= window.innerWidth)")
            assert fit, "toate cele 4 file încap în 400px, fără text tăiat"
            page.click('.tabs button[data-tab="sim"]')
            page.wait_for_selector("#simv table.sim", timeout=5000)
            txt = page.inner_text("#simv")
            assert "Nu e validat istoric" in txt and "Monte Carlo" in txt and "20" in txt, txt[:300]
            chips = page.locator("#simv .chip")
            assert chips.count() == 8 and chips.first.get_attribute("aria-pressed") == "true", chips.count()
            # prima competiție: Champions League (lider Real Madrid, 15 puncte), apoi Europa League
            assert "Champions League" in chips.first.inner_text()
            assert page.locator("#simv table.sim tbody tr").count() == 36
            assert "Real Madrid" in page.inner_text("#simv table.sim tbody tr:first-child")
            page.click('#simv .chip:has-text("Europa League")')
            page.wait_for_selector("#simv table.sim", timeout=3000)
            assert page.locator("#simv table.sim tbody tr").count() == 36
            head = page.inner_text("#simv table.sim thead")
            assert "Top 8" in head and "Baraj" in head and "Eliminat" in head, head
            first = page.inner_text("#simv table.sim tbody tr:first-child")
            assert "Bournemouth" in first, first
            # click pe o echipă: distribuția locurilor (36 de bare)
            page.click("#simv table.sim tbody tr:first-child .tm button")
            page.wait_for_selector("#simv .dist", timeout=3000)
            assert page.locator("#simv .dist i").count() == 36
            assert "cel mai probabil locul" in page.inner_text("#simv tr.sx")
            bb = page.locator("#simv .sxin").bounding_box()
            assert bb["x"] >= 0 and bb["x"] + bb["width"] <= 400.5, bb                      # panoul distribuției încape în ecran, nu în lățimea tabelului
            assert "100%" not in first and any(x in first for x in ("99.8%", "99.9%", ">99.9%")), first      # cât mai sus de 99,5% nu afișez «100%»: certitudine nu e
            page.click("#simv table.sim tbody tr:first-child .tm button")
            assert page.locator("#simv .dist").count() == 0
            # campionat
            page.click('#simv .chip:has-text("Premier League")')
            page.wait_for_selector("#simv table.sim", timeout=3000)
            head = page.inner_text("#simv table.sim thead")
            assert "Titlu" in head and "Primele 4" in head and "gradare" in head, head
            assert page.locator("#simv table.sim tbody tr").count() == 20
            assert "data trecută" in page.inner_text("#simv .warnbox"), "avertisment: meciuri trecute fără rezultat în date"
            assert "locurile în plus date de performanțele europene" in page.inner_text("#simv .warnbox")
            page.click('#simv .chip:has-text("Bundesliga")')
            assert "Baraj" in page.inner_text("#simv table.sim thead") and page.locator("#simv table.sim tbody tr").count() == 18
            # fără scroll orizontal al paginii (tabelul derulează în interiorul lui)
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal al paginii"
            assert page.evaluate("document.querySelector('#simv .simt').scrollWidth >= document.querySelector('#simv .simt').clientWidth")
            page.screenshot(path=str(td / "sim400.png"), full_page=False)
            # fila rămâne după reîncărcare, alegerea competiției la fel
            page.reload()
            page.wait_for_selector("#simv table.sim", timeout=5000)
            assert page.locator('.tabs button[aria-selected="true"]').get_attribute("data-tab") == "sim"
            assert page.locator('#simv .chip[aria-pressed="true"]').inner_text().strip() == "Bundesliga"
            # înapoi la meciuri: pagina veche funcționează
            page.click('.tabs button[data-tab="match"]')
            page.wait_for_selector("#day .row, #day .card, #day .empty", timeout=5000)
            assert page.locator("#simv").is_hidden()
            assert not errors, errors
            # întunecat
            dark = browser.new_page(viewport={"width": 400, "height": 900}, color_scheme="dark")
            derr = []
            dark.on("pageerror", lambda e: derr.append(str(e)))
            dark.goto(out.as_uri()); dark.wait_for_selector(".tabs button", timeout=10000)
            dark.click('.tabs button[data-tab="sim"]'); dark.wait_for_selector("#simv table.sim", timeout=5000)
            dark.screenshot(path=str(td / "sim400dark.png"))
            assert not derr, derr
            keep = Path("/tmp/claude-0/-home-claude/3368b6b6-5c33-53ff-b17c-a70ff6e4281a/scratchpad")
            if keep.exists():
                import shutil
                shutil.copy(td / "sim400.png", keep / "sim400.png"); shutil.copy(td / "sim400dark.png", keep / "sim400dark.png")
            nos = browser.new_page(viewport={"width": 400, "height": 900})
            nos.goto((td / "nosim.html").as_uri()); nos.wait_for_selector(".tabs button", timeout=10000)
            nos.click('.tabs button[data-tab="sim"]'); nos.wait_for_selector("#simv .empty", timeout=5000)
            assert "--no-sim" in nos.inner_text("#simv .empty") and nos.locator("#simv table.sim").count() == 0
            browser.close()
        print("5) browser 400px: fila Simulări (8 competiții, 36 + 20 + 18 rânduri), distribuția locurilor, avertismente, rămâne după reîncărcare, fără erori JS / scroll orizontal")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
            print("SKIP browser:", str(exc).splitlines()[0])
        else:
            raise
print("\nTOATE TESTELE simulărilor din pagină AU TRECUT")
