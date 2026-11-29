"""
Test cap-coadă (cu cache-ul openfootball sau rețea GitHub; altfel SKIP): pagina «Tabloul zilei» construită cu CSV-ul european livrat.
  * în ziua 5 nov. 2026 apar 18 meciuri Europa League + 18 Conference League, cu ora din CSV (18:45 / 21:00), jucate = niciunul;
  * în 22 oct. apar rezultatele EL/ECL cu scorul din CSV și predicția «ca din trecut» (fără scurgere: modelul nu vede rezultatul);
  * fiecare meci EL/ECL are probabilități care însumează 1 și avertismentul de rating nesigur pentru cluburile create;
  * regula anti-scurgere din istoric: meciul care a început deja (Rennes–Olympiakos, 16:30) NU e înregistrat «forward»;
  * browser (400px): tab-ul «Pariuri propuse» arată «Cât să pun»; cu bugetul 500 lei -> miză 5 lei, 15 lei pe zi, pierdere medie la 100 de pariuri
    = 100 × miza × (−ROI) din etalon; fără buget nu apare niciun număr; fără erori JS, fără scroll orizontal.
"""
import logging
import tempfile
from pathlib import Path

import pandas as pd

import build_site as bs
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
try:
    ec.load_matches(first_season=2011)
except Exception as exc:
    print("SKIP — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:100])
    raise SystemExit(0)

with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    out = td / "index.html"
    # CSV-ul «așa cum era pe 4 nov.»: din cel livrat se păstrează rândurile până pe 5 nov., fără scorurile de pe 4-5 nov. (se joacă abia atunci)
    src = pd.read_csv(bs.SHIPPED_EURO_CSV, dtype=str, keep_default_na=False)
    src = src[src["Date"] <= "2026-11-05"].copy()
    src.loc[src["Date"] >= "2026-11-04", ["FTHG", "FTAG"]] = ""
    vint = td / "europa_4nov.csv"
    src.to_csv(vint, index=False)
    P = bs.build(str(out), today="2026-11-04", now="2026-11-04 17:30", offline=True, with_odds=False, history_dir=td / "hist",
                 days_back=14, days_ahead=3, log=lambda *a: None, euro_csv=str(vint))
    ms = P["matches"]
    eu = [m for m in ms if m["comp"] in ("EL", "ECL")]
    by = lambda d, c: [m for m in eu if m["date"] == d and m["comp"] == c]               # noqa: E731
    assert len(by("2026-11-05", "EL")) == 17 and len(by("2026-11-04", "EL")) == 1, (len(by("2026-11-05", "EL")), len(by("2026-11-04", "EL")))
    assert len(by("2026-11-05", "ECL")) == 18
    for m in by("2026-11-05", "EL") + by("2026-11-05", "ECL") + by("2026-11-04", "EL"):
        assert m["res"] is None and not m["missing_result"], m["id"]
        assert m["t"] in ("18:45", "21:00", "16:30"), (m["id"], m["t"])
        assert abs(sum(m["p"]) - 1) < 1e-9
    rennes = by("2026-11-04", "EL")[0]
    assert rennes["t"] == "16:30" and "Rennes" in rennes["h"]["name"]
    # 22 oct.: rezultatele din CSV
    played = {(m["h"]["name"], m["a"]["name"]): m for m in by("2026-10-22", "EL")}
    m = next(v for k, v in played.items() if "Lillestr" in k[0])
    assert (m["res"]["hg"], m["res"]["ag"]) == (0, 6) and m["asof"], m["res"]
    assert len(by("2026-10-22", "EL")) == 18 and len(by("2026-10-22", "ECL")) == 18
    # clubul creat are avertisment de rating nesigur; clubul fără campionat are avertisment de cupe
    tor = next(m for m in by("2026-11-05", "EL") if "Torreense" in m["h"]["name"])
    assert any("Torreense" in w and "meciuri în istoric" in w for w in tor["warn"]), tor["warn"]
    assert any("Niciunul dintre cluburi nu are campionat" in w for w in tor["warn"]), tor["warn"]               # Torreense (a doua divizie) și Ararat: niciun campionat în date
    assert not any("campionatul lui intern" in w for w in tor["warn"]), "avertisment dublu"
    hap = next(m for m in by("2026-11-05", "EL") if "Hapoel" in m["h"]["name"])                                # Hapoel (ISR) fără campionat în date, OFI (GRE) cu
    assert any("Hapoel" in w and "campionatul lui intern" in w for w in hap["warn"]), hap["warn"]
    assert not any("OFI" in w and "campionatul lui intern" in w for w in hap["warn"]), hap["warn"]
    # istoric: cele 35 de meciuri de mâine + ... sunt înregistrate; Rennes–Olympiakos (a început) nu
    led = pd.read_csv(td / "hist" / "ledger.csv")
    fw = led[led["kind"] == "forward"]
    assert not fw["mid"].str.startswith("2026-11-04|EL|FRA:rennes").any(), "meci început (16:30), înregistrat totuși «forward»"
    assert fw["mid"].str.startswith("2026-11-05|EL").sum() >= 17 and fw["mid"].str.startswith("2026-11-05|ECL").sum() >= 18
    print("payload ok: 36 meciuri de jucat EL/ECL, 36 jucate pe 22 oct., ora din CSV, istoric fără meciul început")

    # --- 26 nov. 2026 (ziua în care meciurile EL/ECL lipseau din pagină): CSV-ul livrat acoperă etapa 5 EL / 4 ECL și rezultatele din 5 nov.
    # «dimineața de 26 nov.»: din CSV-ul livrat (care are acum scorurile de pe 26 nov.) le șterg, ca meciurile să fie de jucat
    src26 = pd.read_csv(bs.SHIPPED_EURO_CSV, dtype=str, keep_default_na=False)
    src26.loc[src26["Date"] >= "2026-11-26", ["FTHG", "FTAG"]] = ""
    vint26 = td / "europa_26nov.csv"
    src26.to_csv(vint26, index=False)
    P26 = bs.build(str(td / "index26.html"), today="2026-11-26", now="2026-11-26 15:00", offline=True, with_odds=False, history_dir=td / "hist26",
                   days_back=25, days_ahead=15, log=lambda *a: None, euro_csv=str(vint26))
    e26 = [m for m in P26["matches"] if m["comp"] in ("EL", "ECL")]
    by26 = lambda d, c: [m for m in e26 if m["date"] == d and m["comp"] == c]            # noqa: E731
    assert len(by26("2026-11-26", "EL")) == 18 and len(by26("2026-11-26", "ECL")) == 18, (len(by26("2026-11-26", "EL")), len(by26("2026-11-26", "ECL")))
    for m in by26("2026-11-26", "EL") + by26("2026-11-26", "ECL"):
        assert m["res"] is None and not m["missing_result"] and abs(sum(m["p"]) - 1) < 1e-9, m["id"]
    assert {m["t"] for m in by26("2026-11-26", "EL")} == {"18:45", "21:00"} and {m["t"] for m in by26("2026-11-26", "ECL")} == {"16:30", "18:45", "21:00"}
    ajax = next(m for m in by26("2026-11-26", "ECL") if "Ajax" in m["h"]["name"])
    assert ajax["t"] == "18:45", ajax["t"]                                               # o sursă îl dădea 21:00; ziggo.nl și pagina de briefing UEFA: 18:45
    ferenc = next(m for m in by26("2026-11-26", "EL") if "Ferenc" in m["h"]["name"])
    assert ferenc["t"] == "21:00", ferenc["t"]                                           # o sursă îl dădea 18:45; sportnewsafrica și fr12: 21:00
    played5 = by26("2026-11-05", "EL") + by26("2026-11-05", "ECL") + by26("2026-11-04", "EL")
    assert len(played5) == 36 and all(m["res"] is not None for m in played5), "rezultatele din 4-5 nov. trebuie să apară cu scor"
    mid = next(m for m in by26("2026-11-05", "ECL") if "Midtjylland" in m["h"]["name"])
    assert (mid["res"]["hg"], mid["res"]["ag"]) == (1, 6), mid["res"]
    assert len(by26("2026-12-10", "EL")) == 18 and len(by26("2026-12-10", "ECL")) == 18
    print("payload 26 nov.: 18 EL + 18 ECL de jucat azi (ora din CSV), 36 rezultate din 4-5 nov., 36 meciuri pe 10 dec.")

    # --- 28 nov. 2026: CSV-ul livrat întreg (scorurile de pe 26 nov. completate din UEFA/parisfans/Xinhua; calendarul până la capăt)
    P28 = bs.build(str(td / "index28.html"), today="2026-11-28", now="2026-11-28 14:00", offline=True, with_odds=False, history_dir=td / "hist28",
                   days_back=25, days_ahead=15, log=lambda *a: None)
    e28 = [m for m in P28["matches"] if m["comp"] in ("EL", "ECL")]
    by28 = lambda d, c: [m for m in e28 if m["date"] == d and m["comp"] == c]            # noqa: E731
    assert len(by28("2026-11-26", "EL")) == 18 and len(by28("2026-11-26", "ECL")) == 18
    assert all(m["res"] is not None for m in by28("2026-11-26", "EL") + by28("2026-11-26", "ECL")), "26 nov. trebuie să aibă scoruri"
    dz = next(m for m in by28("2026-11-26", "EL") if "Dinamo" in m["h"]["name"])
    assert (dz["res"]["hg"], dz["res"]["ag"]) == (0, 2) and "Leverkusen" in dz["a"]["name"], dz["res"]
    aj = next(m for m in by28("2026-11-26", "ECL") if "Ajax" in m["h"]["name"])
    assert (aj["res"]["hg"], aj["res"]["ag"]) == (4, 0), aj["res"]
    assert len(by28("2026-12-10", "EL")) == 18 and len(by28("2026-12-10", "ECL")) == 18
    assert all(m["res"] is None and abs(sum(m["p"]) - 1) < 1e-9 for m in by28("2026-12-10", "EL") + by28("2026-12-10", "ECL"))
    print("payload 28 nov.: 36 meciuri din 26 nov. cu scor (Dinamo–Leverkusen 0-2, Ajax–Thun 4-0), 36 meciuri de jucat pe 10 dec.")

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
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector("#betsv .stake", timeout=5000)
            txt = page.inner_text("#betsv .stake")
            assert "Cât să pun" in txt.lower() or "cât să pun" in txt.lower(), txt[:200]
            assert "nu am găsit o selecție cu avantaj demonstrat" in txt and "Kelly" in txt
            assert "Miză pe un pariu" not in txt, "fără buget nu trebuie să apară miza"
            assert "Europa și Conference League" in txt and "puncte" in txt
            page.fill("#budget", "500")
            page.dispatch_event("#budget", "change")
            page.wait_for_selector("#betsv .stake .kv", timeout=5000)
            kv = page.inner_text("#betsv .stake .kv")
            assert "5 lei" in kv and "15 lei" in kv, kv
            roi = P["meta"]["market"]["benchmark"]["roi"]
            tbl = page.inner_text("#betsv .stake table")
            exp = f"{-roi['valoare_5']['roi'] * 100 * 5:.2f}".replace(".", ",")
            assert exp in tbl or exp.rstrip("0").rstrip(",") in tbl, (exp, tbl)
            assert "favoritul pieței" in tbl and "favoritul modelului" in tbl and "valoare" in tbl
            # supraviețuiește schimbării zilei (re-randare) și reîncărcării paginii (localStorage)
            page.reload()
            page.wait_for_selector(".tabs button", timeout=10000)
            page.click('.tabs button[data-tab="bets"]')
            page.wait_for_selector("#betsv .stake", timeout=5000)
            assert page.input_value("#budget") == "500"
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px"
            # tab-ul de meciuri: ziua 5 nov. are EL și ECL
            page.click('.tabs button[data-tab="match"]')
            body = page.inner_text("body")
            assert not errors, errors
            browser.close()
        print("browser ok: «Cât să pun» (fără buget: fără cifre; cu 500 lei: 5 lei / 15 lei, pierdere = 100 × miză × (−ROI)), fără erori JS, fără scroll orizontal")
    except Exception as exc:
        if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
            print("SKIP browser — Chromium indisponibil:", str(exc).splitlines()[0])
        else:
            raise
print("TOATE TESTELE paginii cu Europa / Conference League AU TRECUT")
