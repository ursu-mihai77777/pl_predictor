"""Test (fără rețea) pentru euro_fetch.py: îmbinarea cu fișierul livrat, potrivirea răspunsurilor ESPN-model cu rândurile CSV, regulile de siguranță.
Răspunsurile ESPN sunt construite de mine după formatul pe care îl cunosc (NU verificat pe date reale: sandbox-ul nu ajunge la ESPN); testul dovedește
că logica mea e corectă pe acest format, nu că ESPN îl respectă.
  1. fișier lipsă -> creat din cel livrat; fișier vechi (fără ultimele rânduri / scoruri) -> primește ce lipsește, nu suprascrie un scor al tău, raportează conflictul;
  2. ESPN-model: scor completat doar la rândurile fără scor și terminate în 90'; oră completată doar unde lipsește; conflict de scor și diferență de oră = raport, nu schimbare;
     prelungiri/penalty-uri = «de verificat»; meci în desfășurare = nimic scris; meci fără rând în CSV = «de adăugat», nu adăugat; nume diferite (Ajax / AFC Ajax) potrivite;
  3. rețea căzută / format neașteptat / 0 evenimente: CSV neatins, raport clar, fără excepție; după 3 erori la rând nu mai insistă;
  4. CSV-ul după completare e citit corect de `parse_euro_csv` (aceleași coloane, scorurile ajung în meciurile jucate);
  5. un CSV vechi + fetch ESPN-model dă pagina de azi cu meciurile și rezultatele corecte (cap-coadă, offline)."""
import logging
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import euro_fetch as ef

logging.disable(logging.CRITICAL)
SHIPPED = Path(__file__).resolve().parent / "europa_2026_27.csv"
SH = ef.read_rows(SHIPPED)


def ev(comp, home, away, utc, state="pre", completed=False, hg=None, ag=None, name="STATUS_SCHEDULED"):
    """Un eveniment în formatul ESPN pe care îl cunosc."""
    return dict(id="x", date=utc, status=dict(type=dict(state=state, completed=completed, name=name)),
                competitions=[dict(competitors=[dict(homeAway="home", score=None if hg is None else str(hg), team=dict(displayName=home)),
                                                dict(homeAway="away", score=None if ag is None else str(ag), team=dict(displayName=away))])])


def feed(events_by_day):
    """`get` fals: întoarce evenimentele zilei cerute (comp din slug)."""
    def get(url, timeout=15.0):
        slug = url.split("/soccer/")[1].split("/")[0]
        day = url.rsplit("dates=", 1)[1]
        return dict(events=[e for (sl, d), es in events_by_day.items() if sl == slug and d == day for e in es])
    return get


print("=" * 70)
print("euro_fetch: îmbinare + potrivire + siguranță (fără rețea)")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    # ---------- 1. îmbinarea
    w = td / "europa.csv"
    r1 = ef.merge_shipped(w, SHIPPED)
    assert r1["created"] and r1["added"] == len(SH) == 396 and ef.read_rows(w) == SH
    old = [dict(r) for r in SH if r["Date"] <= "2026-11-04"]
    for r in old:
        if r["Date"] == "2026-11-04":
            r["FTHG"] = r["FTAG"] = ""                                     # ca pe 4 nov.: scorurile nu existau încă
    victim = next(r for r in old if r["Date"] == "2026-10-22" and r["Competition"] == "EL")
    shipped_score = (victim["FTHG"], victim["FTAG"])
    victim["FTHG"], victim["FTAG"] = "9", "9"                             # scor «al tău», diferit de cel livrat: nu trebuie suprascris
    ef.write_rows(w, old)
    r2 = ef.merge_shipped(w, SHIPPED)
    assert r2["added"] == len(SH) - len(old) and r2["filled_scores"] >= 1, r2
    assert len(r2["conflicts"]) == 1 and victim["Home"] in r2["conflicts"][0], r2["conflicts"]
    got = {(r["Date"], r["Competition"], r["Home"]): r for r in ef.read_rows(w)}
    assert (got[(victim["Date"], "EL", victim["Home"])]["FTHG"], got[(victim["Date"], "EL", victim["Home"])]["FTAG"]) == ("9", "9")
    assert len(got) == len(SH) == 396 and not r2["duplicates"]
    again = ef.merge_shipped(w, SHIPPED)
    assert again["added"] == 0 and again["filled_scores"] == 0, "a doua îmbinare nu mai are ce adăuga"
    print("1) îmbinare: creat %d rânduri; vechi -> +%d rânduri, +%d scoruri; scorul tău păstrat + conflict raportat; idempotentă" % (len(SH), r2["added"], r2["filled_scores"]))

    # ---------- 2. ESPN-model peste un CSV «de azi dimineață»: meciurile de pe 26 nov. fără scor
    w2 = td / "azi.csv"
    shutil.copyfile(SHIPPED, w2)
    rows = ef.read_rows(w2)
    # pregătesc «dimineața de 26 nov.»: fișierul livrat are acum scorurile din 26 nov. (completate pe 28 nov.), deci le șterg aici; unul are ora ștearsă (se completează),
    # altul are ora greșită (se raportează)
    day26 = [r for r in rows if r["Date"] == "2026-11-26"]
    assert len(day26) == 36 and all(ef._has_score(r) for r in day26), "fișierul livrat are scorurile din 26 nov."
    for r in day26:
        r["FTHG"] = r["FTAG"] = ""
    ajax = next(r for r in day26 if "Ajax" in r["Home"])
    ferenc = next(r for r in day26 if "Ferenc" in r["Home"])
    brann = next(r for r in day26 if r["Home"] == "SK Brann")                 # ECL
    gent = next(r for r in day26 if r["Home"] == "KAA Gent")                  # ECL, cu Steaua Roșie
    nec = next(r for r in day26 if r["Home"] == "NEC Nijmegen")               # EL, cu Rennes
    ajax["Time"] = ""
    juve = next(r for r in day26 if r["Home"] == "Juventus")
    juve["FTHG"], juve["FTAG"] = "2", "0"                                  # scor deja în CSV (pus de mână)
    ef.write_rows(w2, rows)

    def utc(r, hhmm_cet):                                                # ora CET (în noiembrie = UTC+1) -> «2026-11-26T17:45Z»
        h, m = (int(x) for x in hhmm_cet.split(":"))
        return f"{r['Date']}T{h - 1:02d}:{m:02d}Z"
    E = {}
    def add(comp, *evs):
        for e in evs:
            E.setdefault((ef.ESPN_SLUGS[comp], e["date"][:10].replace("-", "")), []).append(e)
    add("ECL", ev("ECL", "Ajax", "Thun", utc(ajax, "18:45"), "post", True, 2, 1, "STATUS_FULL_TIME"),                              # numele ESPN ≠ CSV: «Ajax» / «Thun»
        ev("ECL", "Brann", "AGF Aarhus", utc(brann, "18:45"), "in", False, 0, 0, "STATUS_FIRST_HALF"),                              # în desfășurare: nu scriu nimic
        ev("ECL", "Gent", "Red Star Belgrade", utc(gent, "21:00"), "post", True, 2, 1, "STATUS_FINAL_AET"))                          # prelungiri: de verificat
    add("EL", ev("EL", "Ferencváros", "Celje", utc(ferenc, "19:45"), "post", True, 3, 3, "STATUS_FULL_TIME"),                        # oră ESPN ≠ CSV (21:00): raport
        ev("EL", "NEC", "Rennes", utc(nec, "21:00"), "post", True, 1, 0, "STATUS_FULL_TIME"),                                         # «NEC» ≠ «NEC Nijmegen»
        ev("EL", "Echipa Necunoscuta", "Alta Necunoscuta", "2026-11-26T20:00Z", "pre"))                                             # fără rând în CSV
    add("EL", ev("EL", "Juventus", "Omonia Nicosia", utc(juve, "21:00"), "post", True, 3, 0, "STATUS_FULL_TIME"))                    # ESPN ≠ CSV (2-0): conflict
    rep = ef.update(w2, None, today="2026-11-26", get=feed(E))
    a = rep["apply"]
    assert rep["ok"] and a["matched"] == 6 and a["filled_scores"] == 3 and a["filled_times"] == 1, a             # Ajax, Ferenc, NEC completate; Ajax primește și ora
    rows_after = {(r["Date"], r["Competition"], r["Home"]): r for r in ef.read_rows(w2)}
    g = lambda r: rows_after[(r["Date"], r["Competition"], r["Home"])]       # noqa: E731
    assert (g(ajax)["FTHG"], g(ajax)["FTAG"]) == ("2", "1") and g(ajax)["Time"] == "18:45", g(ajax)              # scor + oră completate
    assert not ef._has_score(g(brann)), "meci în desfășurare: fără scor scris"
    assert a["live"] == 1
    assert (g(ferenc)["FTHG"], g(ferenc)["FTAG"]) == ("3", "3") and g(ferenc)["Time"] == "21:00", g(ferenc)                  # scor completat, ora din CSV păstrată
    assert len(a["time_diffs"]) == 1 and "Ferenc" in a["time_diffs"][0] and "CSV 21:00" in a["time_diffs"][0] and "ESPN 19:45" in a["time_diffs"][0], a["time_diffs"]
    assert not ef._has_score(g(gent)) and any("Gent" in x for x in a["needs_review"]), a["needs_review"]
    assert (g(nec)["FTHG"], g(nec)["FTAG"]) == ("1", "0")
    assert any("Necunoscuta" in x for x in a["to_add"]) and not any("Necunoscuta" in r["Home"] for r in ef.read_rows(w2)), "meciul necunoscut nu se adaugă"
    assert len(a["conflicts"]) == 1 and "Juventus" in a["conflicts"][0]
    assert (g(juve)["FTHG"], g(juve)["FTAG"]) == ("2", "0"), "scorul din CSV nu se suprascrie"
    assert len(a["weak"]) == 2 and any("«NEC –" in x for x in a["weak"]) and any("Nicosia" in x for x in a["weak"]) and not a["ambiguous"], (a["weak"], a["ambiguous"])
    # «NEC» (3 litere) și «Nicosia»/«Nikosia» (ortografie): o singură echipă recunoscută în aceeași zi și orientare = potrivire slabă, raportată (și aplicată)
    assert len(ef.read_rows(w2)) == len(SH)
    txt = "\n".join(ef.summary_lines(rep))
    assert "CONFLICT scor" in txt and "DE VERIFICAT" in txt and "DE ADĂUGAT" in txt and "ORĂ DIFERITĂ" in txt, txt
    print("2) ESPN-model: scor+oră completate, în desfășurare/prelungiri/conflict/oră diferită/meci necunoscut = doar raport")

    # ---------- 3. eșecuri
    w3 = td / "fail.csv"
    shutil.copyfile(SHIPPED, w3)
    before = w3.read_bytes()
    calls = []
    def boom(url, timeout=15.0):
        calls.append(url)
        raise OSError("Network is unreachable")
    rep3 = ef.update(w3, None, today="2026-11-26", get=boom)
    assert not rep3["ok"] and w3.read_bytes() == before and any("niciun meci" in n for n in rep3["notes"]), rep3["notes"]
    assert len(calls) == 9, f"3 erori la rând pe fiecare din cele 3 competiții (CL, EL, ECL), apoi renunț: {len(calls)} cereri"
    assert all(len(r["errors"]) == 4 for r in rep3["fetch"].values())
    rep4 = ef.update(w3, None, today="2026-11-26", get=lambda url, timeout=15.0: {"nimic": 1})
    assert not rep4["ok"] and w3.read_bytes() == before and all(r["problems"] for r in rep4["fetch"].values())
    rep5 = ef.update(w3, None, today="2026-11-26", get=lambda url, timeout=15.0: {"events": [{"id": 1}]})
    assert not rep5["ok"] and w3.read_bytes() == before and all(r["problems"] for r in rep5["fetch"].values())
    rep6 = ef.update(td / "nu_exista.csv", None, today="2026-11-26", get=boom)
    assert not rep6["ok"] and any("nu există" in n for n in rep6["notes"])
    print("3) rețea căzută / format greșit / fără fișier: CSV neatins, raport onest, 9 cereri (nu insistă)")

    # ---------- 4. fișierul rezultat e citit de parser
    import cups_inference as ci
    import european_cups as ec
    try:
        reg = ec.ClubRegistry()
        played, upcoming, prep = ci.parse_euro_csv(w2.read_text(encoding="utf-8"), reg, today="2026-11-26")
        assert prep["n_errors"] == 0, prep["errors"][:3]
        assert ((played["Date"] == "2026-11-26") & (played["Competition"] == "EL")).sum() >= 2, "scorurile completate ajung în meciurile jucate"
        print("4) parse_euro_csv citește fișierul actualizat: %d jucate, %d de jucat, 0 erori" % (len(played), len(upcoming)))
    except Exception as exc:
        raise AssertionError(f"parser: {exc}")

    # ---------- 5. potrivirea numelor pe TOATE rândurile: cu numele din CSV, fiecare rând se potrivește cu el însuși
    n_ok = 0
    for r in SH:
        d = r["Date"]
        e = dict(comp=r["Competition"], home=r["Home"], away=r["Away"], kickoff_utc=datetime.fromisoformat(f"{d}T12:00:00+00:00"), state="pre", completed=False, status_name="", hg=None, ag=None)
        rep_one = ef.apply_events([dict(x) for x in SH], [e])
        n_ok += rep_one["matched"] == 1 and not rep_one["ambiguous"] and not rep_one["to_add"]
    assert n_ok == len(SH), f"{len(SH) - n_ok} rânduri nu se potrivesc nici cu propriul nume"
    print(f"5) {n_ok}/{len(SH)} rânduri se potrivesc cu propriul nume (fără ambiguități)")

    # ---------- 6. cap-coadă prin build_site: exact defectul de la început (europa.csv vechi al utilizatorului acoperă pe cel livrat)
    import pandas as pd
    import build_site as bs
    import config
    import european_cups as ec2
    try:
        ec2.load_matches(first_season=2011)
    except Exception as exc:
        print("6) SKIP — fără cache openfootball și fără rețea:", str(exc).splitlines()[0][:80])
        print("\nTOATE TESTELE euro_fetch AU TRECUT.")
        raise SystemExit(0)
    old_base = config.BASE_DIR
    try:
        config.BASE_DIR = td / "date"
        (td / "date").mkdir()
        src = pd.read_csv(SHIPPED, dtype=str, keep_default_na=False)
        src = src[src["Date"] <= "2026-11-04"].copy()                       # copia ta de acum 3 săptămâni: fără etapa din 26 nov. și fără scorurile din 4-5 nov.
        src.to_csv(td / "date" / "europa.csv", index=False)
        kw = dict(today="2026-11-28", now="2026-11-28 14:00", offline=True, with_odds=False, days_back=25, days_ahead=15, log=lambda *a: None)
        eu = lambda P, d: [m for m in P["matches"] if m["comp"] in ("EL", "ECL") and m["date"] == d]          # noqa: E731
        Pold = bs.build(str(td / "old.html"), history_dir=td / "h1", euro_fetch=False, **kw)
        assert len(eu(Pold, "2026-11-26")) == 0, "defectul: copia veche acoperă fișierul livrat și meciurile de azi lipsesc"
        Pnew = bs.build(str(td / "new.html"), history_dir=td / "h2", euro_fetch=True, **kw)
        assert len(eu(Pnew, "2026-11-26")) == 36 and len(eu(Pnew, "2026-12-10")) == 36
        assert all(m["res"] is not None for m in eu(Pnew, "2026-11-26")) and all(m["res"] is None for m in eu(Pnew, "2026-12-10")), "26 nov. jucat, 10 dec. de jucat"
        assert all(m["res"] is not None for m in eu(Pnew, "2026-11-05")), "scorurile din 5 nov. au venit din fișierul livrat"
        assert len(ef.read_rows(td / "date" / "europa.csv")) == len(SH)
        efm = Pnew["meta"]["euro_fetch"]
        assert efm and efm["ok"] and not efm["fetched"] and efm["added_rows"] >= 100, efm
        # eșec simulat: raportul din pagină + banner (browser)
        real_update = ef.update
        ef.update = lambda *a, **k: dict(path="x", ok=False, notes=["ESPN n-a întors niciun meci (rețea blocată)"], merge=None,
                                         fetch=dict(EL=dict(slug="s", requests=18, errors=["a"] * 4, events=0, problems=[]), ECL=dict(slug="t", requests=18, errors=["a"] * 4, events=0, problems=[])))
        try:
            Pfail = bs.build(str(td / "fail.html"), history_dir=td / "h3", euro_fetch=True, **kw)
        finally:
            ef.update = real_update
        assert Pfail["meta"]["euro_fetch"]["ok"] is False and Pfail["meta"]["euro_fetch"]["errors"] == 8
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                for name, expect in (("new.html", False), ("fail.html", True)):
                    page = browser.new_page(viewport={"width": 400, "height": 900})
                    errs = []
                    page.on("pageerror", lambda e: errs.append(str(e)))
                    page.goto((td / name).as_uri())
                    page.wait_for_selector(".tabs button", timeout=10000)
                    has = page.locator("details.banner", has_text="Europa / Conference League").count()
                    assert (has == 1) == expect, (name, has)
                    if expect:
                        assert "ESPN" in page.locator("details.banner", has_text="Europa / Conference League").first.inner_text()
                    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1") and not errs, (name, errs)
                    page.close()
                browser.close()
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc) or isinstance(exc, ImportError):
                print("   SKIP browser:", str(exc).splitlines()[0])
            else:
                raise
        print("6) cap-coadă: copia veche a utilizatorului (fără 26 nov.) -> fără euro_fetch lipsesc meciurile de azi; cu euro_fetch: 36 jucate pe 26 nov. + 36 de jucat pe 10 dec., %d rânduri; eșec" % len(SH) + " = banner în pagină")
    finally:
        config.BASE_DIR = old_base

print("\nTOATE TESTELE euro_fetch AU TRECUT.")
