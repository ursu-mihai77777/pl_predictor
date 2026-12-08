"""
Test: avertismentul football-data.org din pagină (cu cache-ul openfootball sau rețea GitHub; altfel SKIP).
Champions League 2026-27 nu are altă sursă gratuită decât football-data.org, deci când cheia lipsește sau cererea eșuează pagina trebuie să SPUNĂ asta
(înainte: «Sursa gratuită de programe nu le are», fără motiv).
  * fără cheie -> banner cu numele secretului FOOTBALL_DATA_ORG_KEY (fără CSV: «CL nu are meciuri»; cu CSV: «doar din fișierul livrat, până pe 27 ian.»);
  * cerere eșuată pe CL -> banner cu motivul (HTTP 403) și numele competiției;
  * cluburi nerecunoscute -> numărul și primele nume, cu «…» dacă sunt mai multe;
  * totul bine sau motor offline (fdorg = None) -> niciun banner;
  * browser (400 px): fără erori JS, fără scroll orizontal, textul banner-ului vizibil după deschidere.
"""
import logging
import tempfile
from pathlib import Path

import build_site as bs
import cups_inference as ci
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
    P = bs.build(str(out), today="2026-11-04", now="2026-11-04 17:30", offline=True, with_odds=False, history_dir=None, days_back=7, days_ahead=3,
                 log=lambda *a: None, euro_csv=str(bs.SHIPPED_EURO_CSV))
    assert "fdorg" in P["meta"] and P["meta"]["fdorg"] is None, "motor offline: nu s-a încercat football-data.org, deci niciun banner"

    ok_comp = dict(ok=True, played=5, upcoming=18, unresolved=[], n_unresolved=0)
    scen = {
        "none": None,
        "nokey": dict(key=False, comps={}, cl_until=None),
        "nokey_csv": dict(key=False, comps={}, cl_until="2027-01-27"),
        "err403": dict(key=True, comps={"CL": dict(ok=False, msg=ci._fdorg_reason("HTTPError: 403 Client Error: Forbidden for url: https://api.football-data.org/v4/competitions/CL/matches?season=2026")),
                                        "LEAGUE_ENG": ok_comp}),
        "names": dict(key=True, comps={"CL": dict(ok=True, played=5, upcoming=18, unresolved=[f"Club {i}" for i in range(8)], n_unresolved=10)}),
        "fine": dict(key=True, comps={"CL": ok_comp, "LEAGUE_ENG": ok_comp}),
    }
    pages = {}
    for k, v in scen.items():
        P2 = dict(P, meta=dict(P["meta"], fdorg=v))
        f = td / f"{k}.html"
        f.write_text(cs.render_html(P2, standalone=True), encoding="utf-8")
        pages[k] = f

    try:
        from playwright.sync_api import sync_playwright
    except Exception:
        print("SKIP browser — playwright indisponibil")
        raise SystemExit(0)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 400, "height": 900})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def load(k):
            page.goto(pages[k].as_uri())
            page.wait_for_selector(".tabs button", timeout=10000)

        def banner():
            if page.query_selector("#fdbanner") is None:
                return None
            page.evaluate("document.querySelector('#fdbanner').open = true")
            return dict(summary=page.inner_text("#fdbanner summary"), body=page.inner_text("#fdbanner .bd"))

        for k in ("none", "fine"):
            load(k)
            assert banner() is None, f"{k}: nu trebuie banner"
        load("nokey")
        b = banner()
        assert b and "FOOTBALL_DATA_ORG_KEY" in b["body"] and "Champions League" in b["body"] and "football-data.org/client/register" in b["body"], b
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (fără cheie)"
        load("nokey_csv")
        b = banner()
        assert b and "27 ian" in b["summary"] and "europa_2026_27.csv" in b["body"] and "eliminatoriile" in b["body"] and "nu are meciuri" not in b["body"], b
        assert "FOOTBALL_DATA_ORG_KEY" in b["body"] and page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (fără cheie, cu CSV)"
        load("err403")
        b = banner()
        assert b and "Champions League: cererea către football-data.org a eșuat" in b["body"] and "HTTP 403" in b["body"], b
        assert "Premier League" not in b["body"], "competiția care a mers nu e menționată"
        load("names")
        b = banner()
        assert b and "10 cluburi nerecunoscute" in b["body"] and "Club 7" in b["body"] and "Club 8" not in b["body"] and "…" in b["body"], b
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la 400px (nume)"
        assert not errors, errors
        browser.close()
print("OK — banner football-data.org: fără cheie, eșec cu motiv, nume nerecunoscute, nimic când e bine / offline; fără erori JS și fără scroll orizontal la 400 px.")
