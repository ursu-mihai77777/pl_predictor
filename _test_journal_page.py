"""
Test jurnalul CLV + exportul din pagină (cu cache-ul openfootball sau rețea GitHub; altfel SKIP):
  * build_site scrie istoric_predictii.csv lângă pagină, identic cu export_csv_text din payload;
  * browser (400px): cotele scrise în «Pariuri propuse» apar în Istoric → Jurnalul meu; cota de la start se completează în jurnal;
    rezumatul (n, CLV mediu + interval, profit realizat, așteptat, verdictul) = cups_bets.clv_stats pe aceleași numere, în trei situații: CLV pozitiv / negativ / zero;
  * golul (fără intrări) arată instrucțiunea; stergerea cotei scoate pariul din calcul; cotele supraviețuiesc reîncărcării;
  * «Copiază» trimite în clipboard exact CSV-ul (jurnal și istoric); fără clipboard: textul apare selectat într-o casetă;
  * fără erori JS și fără scroll orizontal la 400px.
"""
import json
import logging
import tempfile
from pathlib import Path

import numpy as np

import build_site as bs
import cups_bets as cb
import cups_history as ch
import european_cups as ec

logging.disable(logging.CRITICAL)
cb.CLV_MIN_N = 10            # fereastra de test are ~26 pariuri: pragul de 30 e verificat în _test_journal.py; aici verific că pagina aplică pragul din META
try:
    ec.load_matches(first_season=2011)
except Exception as exc:
    print("SKIP — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:100])
    raise SystemExit(0)


def pc(x):
    return ("+" if x >= 0 else "−") + f"{abs(x * 100):.1f}".replace(".", ",") + "%"


def bet_keys(P):
    """Toate pariurile din payload: (cheie, p, hit) în aceeași ordine ca în pagină (zile crescător; simple+neobișnuite, apoi bilet)."""
    out = []
    for d in sorted(P["bets"]):
        b = P["bets"][d]
        for t in list(b["singles"]) + list(b["odd"]):
            out.append((t["mid"] + "|" + t["code"], t["p"], t["hit"]))
        if b["ticket"]:
            tk = b["ticket"]
            out.append(("T|" + "+".join(l["mid"] for l in tk["legs"]), tk["p"], tk["hit"]))
    seen, uniq = set(), []
    for k, p, h in out:
        if k not in seen:
            seen.add(k)
            uniq.append((k, p, h))
    return uniq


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
    exp = P["history"]["export"]
    assert len(exp["rows"]) > 20 and exp["cols"] == ch.EXPORT_COLUMNS, len(exp["rows"])
    csv_file = td / bs.EXPORT_CSV_NAME
    assert csv_file.exists() and csv_file.read_bytes().startswith(b"\xef\xbb\xbf"), "CSV-ul public lipsește sau n-are BOM"
    assert csv_file.read_text(encoding="utf-8-sig") == ch.export_csv_text(exp)
    assert all(r[exp["cols"].index("home_goals")] is None for r in exp["rows"]), "toate cele de la 5 nov. sunt de jucat: fără rezultat"
    keys = bet_keys(P)
    assert len(keys) >= 20, len(keys)
    resolved = [k for k in keys if k[2] is not None]
    assert len(resolved) >= 5, "ar trebui să am și pariuri reconstituite cu rezultat"
    print(f"payload ok: {len(exp['rows'])} predicții forward exportate, {len(keys)} pariuri în ferestră ({len(resolved)} cu rezultat)")

    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("SKIP browser — playwright indisponibil")
        raise SystemExit(0)

    def entries_for(clv_fn):
        ents, odds, clos = [], {}, {}
        for i, (k, p, hit) in enumerate(keys):
            taken = round(1.6 + (i % 7) * 0.25, 2)
            c = clv_fn(i)
            closing = round(taken / (1 + c), 2)
            odds[k], clos[k] = str(taken), str(closing)
            ents.append(dict(p=p, taken=taken, closing=closing, hit=hit))
        return ents, odds, clos

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch()
            ctx = browser.new_context(viewport={"width": 400, "height": 900})
            ctx.add_init_script("window.__copied = null; try { Object.defineProperty(navigator, 'clipboard', { value: { writeText: (t) => { window.__copied = t; return Promise.resolve(); } }, configurable: true }); } catch (e) {}")
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            def load(odds=None, clos=None):
                page.goto(out.as_uri())
                page.evaluate("localStorage.clear()")
                if odds:
                    page.evaluate("([o, c]) => { localStorage.setItem('tz_odds', JSON.stringify(o)); localStorage.setItem('tz_clv', JSON.stringify(c)); }", [odds, clos or {}])
                page.reload()
                page.wait_for_selector(".tabs button", timeout=10000)

            def hist_text():
                page.click('.tabs button[data-tab="hist"]')
                page.wait_for_selector("#jpanel", timeout=5000)
                return page.inner_text("#jsum")

            # --- gol ---
            load()
            t = hist_text()
            assert "Niciun pariu în jurnal" in t, t
            assert page.query_selector("#jpanel .jrow") is None

            # --- trei situații cu cote puse direct în localStorage, verdictele din clv_stats ---
            cases = [("pos", lambda i: 0.03 + ((i * 37) % 5 - 2) / 200), ("neg", lambda i: -0.03 + ((i * 37) % 5 - 2) / 200), ("unclear", lambda i: ((i * 37) % 11 - 5) / 40)]
            for want, fn in cases:
                ents, odds, clos = entries_for(fn)
                st = cb.clv_stats(ents)
                assert st["verdict"] == want, (want, st["verdict"], st["clv"])
                load(odds, clos)
                t = hist_text()
                assert f"Pariuri în jurnal: {st['n_taken']}" in t.replace("\n", " ") or str(st["n_taken"]) in t, t[:200]
                assert f"CLV mediu: {pc(st['clv']['mean'])} [{pc(st['clv']['ci'][0])}; {pc(st['clv']['ci'][1])}]" in t, (pc(st["clv"]["mean"]), t[:400])
                assert f"Profit realizat la miză fixă: {pc(st['roi']['mean'])} [{pc(st['roi']['ci'][0])}; {pc(st['roi']['ci'][1])}] pe {st['n_resolved']} pariuri" in t, t
                assert f"după model te așteptai la {pc(st['exp_roi'])}" in t, t
                key = {"pos": "CLV pozitiv demonstrat", "neg": "CLV negativ", "unclear": "nu se poate distinge de zero"}[want]
                assert key in t, (want, t)
                rows = page.query_selector_all("#jpanel .jrow")
                assert len(rows) == st["n_taken"], (len(rows), st["n_taken"])
            print("jurnal: pos / neg / unclear = clv_stats")

            # --- intrare prin interfață: «Pariuri propuse» -> jurnal, cu cota de la start completată în jurnal ---
            load()
            day = "2026-11-05"
            page.evaluate("(d) => { const b = document.querySelector('#strip [data-d=\"' + d + '\"]'); if (b) b.click(); }", day)
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector(".bo input", timeout=5000)
            inputs = page.query_selector_all(".bo input")
            assert len(inputs) >= 3
            vals = ["1.50", "1.85", "2,10"]
            for el, v in zip(inputs[:3], vals):
                el.fill(v)
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#jpanel .jrow", timeout=5000)
            rows = page.query_selector_all("#jpanel .jrow")
            assert len(rows) == 3, len(rows)
            assert "Prea puține pariuri cu ambele cote" in page.inner_text("#jsum")
            tk = [page.input_value(f'#jpanel .jrow >> nth={i} >> input[data-f="taken"]') for i in range(3)]
            assert sorted(tk) == sorted(["1.50", "1.85", "2,10"]), tk
            page.fill('#jpanel .jrow >> nth=0 >> input[data-f="closing"]', "1.40")
            row0 = page.inner_text('#jpanel .jrow >> nth=0')
            k0 = float(page.input_value('#jpanel .jrow >> nth=0 >> input[data-f="taken"]').replace(",", "."))
            assert pc(k0 / 1.40 - 1) in row0, (k0, row0)
            t = page.inner_text("#jsum")
            assert "cu cota de la start: 1" in t.replace("\n", " ") and "CLV: o singură valoare" in t, t
            # șterge cota luată -> pariul iese din calcul
            page.fill('#jpanel .jrow >> nth=1 >> input[data-f="taken"]', "")
            assert "Pariuri în jurnal: 2" in page.inner_text("#jsum").replace("\n", " ")
            # supraviețuiește reîncărcării
            page.reload()
            page.wait_for_selector(".tabs button", timeout=10000)
            page.click('.tabs button[data-tab="hist"]')
            page.wait_for_selector("#jpanel .jrow", timeout=5000)
            assert len(page.query_selector_all("#jpanel .jrow")) == 2
            assert page.input_value('#jpanel .jrow >> nth=0 >> input[data-f="closing"]') == "1.40"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (jurnal)"
            print("jurnal: intrare din Pariuri propuse, cota de la start, ștergere, persistență")

            # --- copiere: jurnal + istoric ---
            page.click('#jpanel [data-copy="journal"]')
            got = page.evaluate("window.__copied")
            lines = got.strip().split("\n")
            assert lines[0] == "date,time,type,match,selection,p_model,odds_taken,odds_closing,clv,result,profit_1u" and len(lines) == 3, got
            page.click('.panel [data-copy="history"]')
            got = page.evaluate("window.__copied")
            assert got == ch.export_csv_text(P["history"]["export"]), "CSV-ul copiat din pagină diferă de cel din Python"
            assert "Copiat" in page.inner_text(".panel:has([data-copy=history]) .cpst")
            # fără clipboard -> casetă selectată
            page2 = browser.new_page(viewport={"width": 400, "height": 900})
            page2.add_init_script("try { Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true }); } catch (e) {}")
            page2.goto(out.as_uri())
            page2.wait_for_selector(".tabs button", timeout=10000)
            page2.click('.tabs button[data-tab="hist"]')
            page2.wait_for_selector('[data-copy="history"]', timeout=5000)
            page2.click('[data-copy="history"]')
            ta = page2.query_selector(".panel:has([data-copy=history]) .cpta")
            assert ta and ta.is_visible() and ta.input_value() == ch.export_csv_text(P["history"]["export"])
            assert "selectat" in page2.inner_text(".panel:has([data-copy=history]) .cpst")
            assert not errors, errors
            browser.close()
        print("browser ok: jurnal CLV (trei verdicte), intrare/ștergere/persistență, copiere cu și fără clipboard, fără erori JS, fără scroll orizontal")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
            print("SKIP browser — Chromium indisponibil:", str(exc).splitlines()[0])
        else:
            raise
print("TOATE TESTELE jurnalului din pagină AU TRECUT")
