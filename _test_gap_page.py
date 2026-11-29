"""
Test «Compară cu Betano» + panoul «Când modelul și casa nu sunt de acord» (cu cache-ul openfootball sau rețea GitHub; altfel SKIP):
  * payload: meta.market.benchmark.gap există și are 7 intervale în ambele perioade;
  * browser (400px): în detaliul unui meci de campionat, cotele 2.10 / 3.40 / 3.50 -> marja, piața fără marjă (metoda din etalon), diferența model − piață
    și intervalul istoric corespund cu calculul din Python (odds_data.devig + odds_gap.bucket_index);
  * cotele supraviețuiesc reîncărcării (localStorage); cote invalide -> mesaj; Peste/Sub 2.5 -> rând propriu;
  * la un meci de cupă apare nota că nu există cote istorice pentru cupele europene;
  * Istoric -> Față de piață arată tabelul de diferențe (7 rânduri) și regresia; fără erori JS și fără scroll orizontal.
"""
import logging
import tempfile
from pathlib import Path

import numpy as np

import build_site as bs
import european_cups as ec
import odds_data as od
import odds_gap as og

logging.disable(logging.CRITICAL)
try:
    ec.load_matches(first_season=2011)
except Exception as exc:
    print("SKIP — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:100])
    raise SystemExit(0)


def fmt_pp(x):
    return ("+" if x > 0 else ("−" if x < 0 else "")) + f"{abs(x * 100):.1f}".replace(".", ",") + " p.p."


def vintage_csv(td, cutoff="2026-11-05", unscored_from="2026-11-04"):
    """CSV european «așa cum era pe 4 nov.»: rândurile până la `cutoff`, fără scorurile de la `unscored_from` încolo (se joacă abia atunci)."""
    import pandas as pd
    src = pd.read_csv(bs.SHIPPED_EURO_CSV, dtype=str, keep_default_na=False)
    src = src[src["Date"] <= cutoff].copy()
    src.loc[src["Date"] >= unscored_from, ["FTHG", "FTAG"]] = ""
    p = Path(td) / "europa_4nov.csv"
    src.to_csv(p, index=False)
    return str(p)



with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    out = td / "index.html"
    P = bs.build(str(out), today="2026-11-04", now="2026-11-04 17:30", offline=True, with_odds=False, history_dir=td / "hist", days_back=14, days_ahead=3, log=lambda *a: None, euro_csv=vintage_csv(td))
    G = P["meta"]["market"]["benchmark"]["gap"]
    assert G and len(G["x12"]["verdict"]) == 7 and len(G["x12"]["select"]) == 7 and G["method"] in ("power", "proportional")
    ms = {m["id"]: m for m in P["matches"]}
    league = next(m for m in P["matches"] if m["comp"].startswith("LEAGUE") and m["res"] is None)
    cup = next(m for m in P["matches"] if m["comp"] == "ECL" and m["res"] is None)
    print("payload ok: gap în benchmark;", league["id"], "/", cup["id"])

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

            def open_match(m):
                page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", m["date"])
                page.wait_for_selector("[data-more]", timeout=5000)
                sel = '[data-more="' + m["id"] + '"]'
                page.wait_for_selector(sel, timeout=5000)
                page.click(sel)
                page.wait_for_selector('.cmpbox[data-mid="' + m["id"] + '"]', timeout=5000)

            def fill(m, vals):
                box = '.cmpbox[data-mid="' + m["id"] + '"]'
                for i, v in enumerate(vals):
                    page.fill(box + ' input[data-i="' + str(i) + '"]', v)

            open_match(league)
            box = '.cmpbox[data-mid="' + league["id"] + '"]'
            assert page.inner_text(box + " .cmpout").strip() == "", "fără cote: niciun rezultat"
            fill(league, ["2.10", "3.40", "3.50"])
            txt = page.inner_text(box + " .cmpout")
            o = np.array([[2.10, 3.40, 3.50]])
            mg = (1 / o).sum() - 1
            q = od.devig(o, G["method"])[0]
            assert f"{mg * 100:.1f}".replace(".", ",") + "%" in txt, (mg, txt[:300])
            gaps = np.array(league["p"]) - q
            for i in range(3):
                assert fmt_pp(gaps[i]) in txt, (i, fmt_pp(gaps[i]), txt[:600])
            best = int(gaps.argmax())
            ix = og.bucket_index(float(gaps[best]))
            assert f"«{G['labels'][ix]}»" in txt, (G["labels"][ix], txt[-900:])
            assert "Cea mai mare diferență în favoarea cotei tale: " + "1X2"[best] in txt
            cv = G["x12"]["verdict"][ix]
            if cv:
                assert f"{abs(cv['roi']) * 100:.1f}".replace(".", ",") + "%" in txt
            assert "cupele europene" not in txt, "nota de cupe nu are ce căuta la un meci de campionat"
            # Peste/Sub 2.5
            fill(league, ["2.10", "3.40", "3.50", "1.85", "1.95"])
            txt = page.inner_text(box + " .cmpout")
            assert "Peste 2.5: cotă 1.85 (Sub 1.95)" in txt, txt[-500:]
            # cote invalide
            page.fill(box + ' input[data-i="1"]', "abc")
            assert "Scrie cele trei cote" in page.inner_text(box + " .cmpout")
            page.fill(box + ' input[data-i="1"]', "3,40")                      # virgulă zecimală
            assert "Marja casei" in page.inner_text(box + " .cmpout")
            # persistă la reîncărcare
            page.reload()
            page.wait_for_selector(".tabs button", timeout=10000)
            open_match(league)
            assert page.input_value(box + ' input[data-i="2"]') == "3.50"
            assert "Marja casei" in page.inner_text(box + " .cmpout")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (detaliu meci)"
            # meci de cupă: nota despre lipsa istoricului
            open_match(cup)
            fill(cup, ["2.40", "3.30", "2.90"])
            ctxt = page.inner_text('.cmpbox[data-mid="' + cup["id"] + '"] .cmpout')
            assert "cupele europene" in ctxt and "Marja casei" in ctxt, ctxt[-400:]
            # Istoric -> Față de piață
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector(".mktp", timeout=5000)
            m_txt = page.inner_text(".mktp")
            assert "când modelul și casa nu sunt de acord" in m_txt.lower() and "Regresie" in m_txt
            assert len(page.query_selector_all(".mktp h3")) >= 4
            rows = page.evaluate("Array.from(document.querySelectorAll('.mktp table.cmp')).map(t => t.rows.length)")
            assert 8 in rows, rows                                               # antet + 7 intervale
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (istoric)"
            assert not errors, errors
            browser.close()
        print("browser ok: comparator (marjă, piață, dif., interval istoric), persistență, cote invalide, Peste/Sub 2.5, nota de cupe, panoul din Istoric, fără scroll orizontal")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
            print("SKIP browser — Chromium indisponibil:", str(exc).splitlines()[0])
        else:
            raise
print("TOATE TESTELE comparatorului AU TRECUT")
