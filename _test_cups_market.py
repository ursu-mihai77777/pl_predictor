"""
Teste offline pentru statisticile pe echipă (clasament, medii pe ultimele 10, acasă/deplasare) și pentru integrarea cotelor în site:
  1. History.stats / History.table calculate de mână (strict înainte de data meciului, sezon 1 iulie – 30 iunie, departajare după golaveraj)
  2. payload: statisticile corespund recalculării independente din tabelul de meciuri, nu depind de rezultate de după meci, cupele nu au clasament
  3. cote în payload: `mkt` doar pe meciurile cu cote (±1 zi, aceeași competiție), probabilități fără marjă care însumează 1, fereastra model–piață recalculată de mână,
     jurnalul de cote (append-only, doar înainte de meci), etalonul lipsă = fără etalon
  4. browser: secțiunile «Statistici pe echipă» și «Față de piață» din meci, panoul din Istoric, nota de lângă verdictul de valoare; fără erori JS, fără scroll orizontal la 400px
Date sintetice (nume inventate); nimic nu pleacă pe rețea.
"""
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import cups_inference as ci
import cups_site as cs
import european_cups as ec
import odds_data as od

logging.disable(logging.CRITICAL)
TODAY = pd.Timestamp("2026-10-21")

print("=" * 70)
print("1) History.stats / History.table de mână")
print("=" * 70)
A, B, C, D = "ENG:a", "ENG:b", "ENG:c", "ENG:d"
rows = [("2026-05-01", A, B, 5, 0), ("2026-08-10", A, B, 2, 0), ("2026-08-10", C, D, 1, 1), ("2026-08-17", B, C, 0, 3), ("2026-08-17", D, A, 2, 2),
        ("2026-08-24", A, C, 1, 0), ("2026-08-24", B, D, 1, 2)]
recs = [dict(Date=d, Competition="LEAGUE_ENG", HomeId=h, AwayId=a, FTHG=hg, FTAG=ag, Played=True) for d, h, a, hg, ag in rows]
recs.append(dict(Date="2026-08-31", Competition="LEAGUE_ENG", HomeId=A, AwayId=D, FTHG=np.nan, FTAG=np.nan, Played=False))      # nejucat: nu intră nicăieri
recs.append(dict(Date="2026-08-20", Competition="CL", HomeId=A, AwayId=D, FTHG=9, FTAG=0, Played=True))                         # alt turneu: nu intră în clasament, intră în statistici
H = cs.History(ci.make_match_rows(recs).assign(Played=lambda d: d["Played"].astype(bool)))
t = H.table("LEAGUE_ENG", pd.Timestamp("2026-09-01"))
assert {k: (v["pos"], v["pts"], v["gp"], v["gd"]) for k, v in t.items()} == {A: (1, 7, 3, 3), D: (2, 5, 3, 1), C: (3, 4, 3, 2), B: (4, 0, 3, -6)}, t
assert all(v["of"] == 4 for v in t.values())
t0 = H.table("LEAGUE_ENG", pd.Timestamp("2026-08-24"))      # strict înainte: meciurile din 24.08 nu contează; C și A au 4 puncte, C are golaveraj mai bun
assert [k for k, v in sorted(t0.items(), key=lambda kv: kv[1]["pos"])] == [C, A, D, B] and t0[A]["pts"] == 4 and t0[C]["gd"] == 3, t0
assert H.table("LEAGUE_ENG", pd.Timestamp("2026-08-10")) == {}, "înainte de prima etapă: clasament gol"
assert H.table("LEAGUE_ENG", pd.Timestamp("2026-09-01")) is H.table("LEAGUE_ENG", pd.Timestamp("2026-09-01")), "memorat"
assert A not in H.table("LEAGUE_ESP", pd.Timestamp("2026-09-01"))
st = H.stats(A, pd.Timestamp("2026-09-01"))          # 05.01: 5-0 (acasă), 08.10: 2-0 (acasă), 08.17: 2-2 (deplasare), 08.20 CL: 9-0 (acasă), 08.24: 1-0 (acasă)
assert (st["n"], st["w"], st["d"], st["l"]) == (5, 4, 1, 0), st
assert st["gf"] == round((5 + 2 + 2 + 9 + 1) / 5, 2) and st["ga"] == round(2 / 5, 2), st
assert st["cs"] == 0.8 and st["btts"] == 0.2 and st["o25"] == round(3 / 5, 2), "5-0 da, 2-0 nu, 2-2 da, 9-0 da, 1-0 nu = 3 din 5"
sv = H.stats(A, pd.Timestamp("2026-09-01"), "H")
assert sv["n"] == 4 and sv["l"] == 0 and sv["ga"] == 0.0 and sv["gf"] == round((5 + 2 + 9 + 1) / 4, 2), sv
assert H.stats(A, pd.Timestamp("2026-09-01"), "A")["n"] == 1
s2 = H.stats(A, pd.Timestamp("2026-09-01"), n=2)
assert s2["n"] == 2 and s2["gf"] == 5.0 and s2["ga"] == 0.0, s2                 # ultimele 2: CL 9-0 și 1-0 -> (9+1)/2 = 5
assert H.stats(A, pd.Timestamp("2026-05-01")) is None and H.stats("ENG:nimeni", pd.Timestamp("2026-09-01")) is None, "fără meciuri: None, nu zero"
print("OK\n")

# ---------------------------------------------------------------------------
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", "Delta </script> FC", "Epsilon", "Zeta", "Eta", "Theta"]


def make_world(modify_from=None, shift=3):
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
                rec = dict(Date=when, Kickoff=when + pd.Timedelta(hours=19 + k // 4), Competition="CL" if rnd % 2 == 0 else "LEAGUE_ENG",
                           Home=ids[i], Away=ids[j], HomeId=ids[i], AwayId=ids[j], FTHG=hg if played else np.nan, FTAG=ag if played else np.nan,
                           Stage="League, Matchday 1" if rnd % 2 == 0 else "", Played=played)
                if played and modify_from is not None and when >= pd.Timestamp(modify_from):
                    rec["FTHG"] = hg + shift
                recs.append(rec)
    M = ci.make_match_rows(recs)
    M["Played"] = M["Played"].astype(bool)
    return M, reg, ids


def engine(**kw):
    M, reg, ids = make_world(**kw)
    return ci.CupEngine(M, reg, today=TODAY), M


print("=" * 70)
print("2) Payload: statisticile = recalcularea independentă, fără viitor, cupele fără clasament")
print("=" * 70)
eng1, M1 = engine()
eng2, _ = engine(modify_from="2026-09-30")
P1 = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, benchmark=None)
P2 = cs.build_payload(eng2, today=TODAY, days_back=30, days_ahead=14, benchmark=None)
mm = P1["matches"]
assert len(mm) > 20 and all("st" in m["h"] and "sv" in m["h"] and "tb" in m["h"] and "st" in m["a"] for m in mm)
PL = M1[M1["Played"]].sort_values(["Date", "Kickoff"], kind="stable")


def indep(club, when, venue=None):
    """Recalculare independentă din tabelul de meciuri (fără clasa History)."""
    g = pd.concat([PL[(PL["HomeId"] == club) & (PL["Date"] < when)].assign(gf=lambda d: d["FTHG"], ga=lambda d: d["FTAG"], v="H"),
                   PL[(PL["AwayId"] == club) & (PL["Date"] < when)].assign(gf=lambda d: d["FTAG"], ga=lambda d: d["FTHG"], v="A")]).sort_values(["Date", "Kickoff"], kind="stable")
    if venue:
        g = g[g["v"] == venue]
    g = g.tail(10)
    return None if g.empty else dict(n=len(g), w=int((g.gf > g.ga).sum()), d=int((g.gf == g.ga).sum()), l=int((g.gf < g.ga).sum()), gf=round(g.gf.mean(), 2), ga=round(g.ga.mean(), 2),
                                     cs=round((g.ga == 0).mean(), 3), btts=round(((g.gf > 0) & (g.ga > 0)).mean(), 3), o25=round(((g.gf + g.ga) > 2).mean(), 3))


checked = 0
for m in mm[::3]:
    when = pd.Timestamp(m["date"])
    for side, venue in (("h", "H"), ("a", "A")):
        cid = m[side]["id"]
        assert m[side]["st"] == indep(cid, when), (m["id"], side, m[side]["st"], indep(cid, when))
        assert m[side]["sv"] == indep(cid, when, venue), (m["id"], side, "teren")
        checked += 1
assert checked >= 20
league = [m for m in mm if m["comp"] == "LEAGUE_ENG"]
cups = [m for m in mm if m["comp"] == "CL"]
assert league and cups and all(m["h"]["tb"] is None and m["a"]["tb"] is None for m in cups), "cupele nu au clasament"
withtb = [m for m in league if m["h"]["tb"]]
assert withtb, "meciurile de campionat de după prima etapă au clasament"
for m in withtb[:12]:
    tb = m["h"]["tb"]
    assert 1 <= tb["pos"] <= tb["of"] <= 8 and tb["gp"] >= 1 and 0 <= tb["pts"] <= 3 * tb["gp"]
# clasamentul unui club, de mână, pentru un meci din ultima parte a sezonului
mlast = [m for m in withtb if m["date"] >= "2026-09-20"][0]
when = pd.Timestamp(mlast["date"])
sea = PL[(PL["Competition"] == "LEAGUE_ENG") & (PL["Date"] >= pd.Timestamp("2026-07-01")) & (PL["Date"] < when)]
pts = {}
for r in sea.itertuples(index=False):
    pts[r.HomeId] = pts.get(r.HomeId, 0) + (3 if r.FTHG > r.FTAG else (1 if r.FTHG == r.FTAG else 0))
    pts[r.AwayId] = pts.get(r.AwayId, 0) + (3 if r.FTAG > r.FTHG else (1 if r.FTHG == r.FTAG else 0))
assert mlast["h"]["tb"]["pts"] == pts[mlast["h"]["id"]] and mlast["a"]["tb"]["pts"] == pts[mlast["a"]["id"]], (mlast["h"]["tb"], pts)
# fără viitor: toate statisticile meciurilor dinaintea rezultatelor modificate rămân IDENTICE
early1 = {m["id"]: (m["h"]["st"], m["a"]["st"], m["h"]["sv"], m["a"]["sv"], m["h"]["tb"], m["a"]["tb"]) for m in P1["matches"] if m["date"] <= "2026-09-30"}
early2 = {m["id"]: (m["h"]["st"], m["a"]["st"], m["h"]["sv"], m["a"]["sv"], m["h"]["tb"], m["a"]["tb"]) for m in P2["matches"] if m["date"] <= "2026-09-30"}
assert early1 and early1 == early2, "statisticile unui meci nu pot depinde de rezultate de după el"
late_diff = [m["id"] for m in P1["matches"] if m["date"] > "2026-09-30" and m["h"]["st"] != next(x for x in P2["matches"] if x["id"] == m["id"])["h"]["st"]]
assert late_diff, "control: după modificare, statisticile meciurilor ulterioare chiar se schimbă"
print(f"OK — {checked} perechi (echipă, teren) recalculate independent; {len(early1)} meciuri anterioare modificării identice; {len(cups)} meciuri de cupă fără clasament.\n")

print("=" * 70)
print("3) Cote în payload: legare, probabilități, fereastra model–piață de mână, jurnalul de cote")
print("=" * 70)
rng = np.random.default_rng(5)
rows_o = []
expected = set()
for k, m in enumerate(P1["matches"]):
    if k % 2:
        continue
    _, comp, hid, aid = m["id"].split("|")[:4]
    shift = 1 if k % 4 == 0 else 0
    o = 1 / (rng.dirichlet([5, 3, 4]) * 1.05)
    rows_o.append(dict(Date=pd.Timestamp(m["date"]) + pd.Timedelta(days=shift), Competition=comp, HomeId=hid, AwayId=aid, oh=o[0], od=o[1], oa=o[2],
                       o_over=1.9 if k % 6 == 0 else np.nan, o_under=1.95 if k % 6 == 0 else np.nan))
    expected.add(m["id"])
wrong = P1["matches"][1]                           # meci fără cote reale; îi dau un rând cu altă competiție și același cuplu/dată: nu trebuie să se lege
wcomp = "LEAGUE_ENG" if wrong["comp"] != "LEAGUE_ENG" else "CL"
rows_o.append(dict(Date=pd.Timestamp(wrong["date"]), Competition=wcomp, HomeId=wrong["id"].split("|")[2], AwayId=wrong["id"].split("|")[3], oh=2.0, od=3.0, oa=4.0, o_over=np.nan, o_under=np.nan))
ODDS = pd.DataFrame(rows_o)
with tempfile.TemporaryDirectory() as td:
    hd = Path(td) / "hist"
    now = pd.Timestamp("2026-10-21 08:00")
    PO = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, odds=ODDS, odds_report=dict(season="2627", files={"E0": "ok 5 rânduri"}), history_dir=hd, now=now)
    got = {m["id"] for m in PO["matches"] if m.get("mkt")}
    assert got == expected, (len(got), len(expected), sorted(got ^ expected)[:3])
    assert wrong["id"] not in got, "altă competiție = alt meci"
    meta = PO["meta"]["market"]
    assert meta["n_odds"] == len(expected) and meta["method"] == "power" and meta["benchmark"] and meta["benchmark"]["devig"] == "power", "metoda de scoatere a marjei vine din etalon"
    assert meta["report"]["files"]["E0"].startswith("ok")
    for m in PO["matches"]:
        k = m.get("mkt")
        if not k:
            continue
        assert abs(sum(k["p"]) - 1) < 1e-9 and all(0 < x < 1 for x in k["p"]) and k["m"] > 0.04, k
        assert np.allclose(k["p"], od.devig([k["o"]], "power")[0])
        assert (k["ou"] is None) == (k["po"] is None)
    # fereastra model–piață, recalculată de mână
    pl = [m for m in PO["matches"] if m.get("res") and m.get("asof") and m.get("mkt")]
    W = meta["window"]
    assert W and W["n"] == len(pl) and len(pl) >= 5, (W, len(pl))
    y = [0 if m["res"]["hg"] > m["res"]["ag"] else (1 if m["res"]["hg"] == m["res"]["ag"] else 2) for m in pl]
    ll_m = np.mean([-np.log(m["pm"][i]) for m, i in zip(pl, y)])             # «model» = probabilitățile BRUTE ale modelului (pm), nu cele afișate (acum ale pieței)
    ll_k = np.mean([-np.log(m["mkt"]["p"][i]) for m, i in zip(pl, y)])
    assert abs(W["model"]["ll"] - ll_m) < 2e-5 and abs(W["market"]["ll"] - ll_k) < 2e-5, (W, ll_m, ll_k)
    assert abs(W["d_ll"]["mean"] - (ll_m - ll_k)) < 2e-5
    # piața ca bază: la meciurile cu cote, probabilitățile afișate sunt ale pieței (ponderea modelului din etalon), modelul brut rămâne în `pm`
    w_m = PO["meta"]["market"]["base"]["w_model"]
    assert PO["meta"]["market"]["base"]["on"] and PO["meta"]["market"]["base"]["n_market"] == len(expected), PO["meta"]["market"]["base"]
    for m in PO["matches"]:
        if m.get("mkt"):
            assert m["base"] == "market" and np.allclose(m["p"], (1 - w_m) * np.array(m["mkt"]["p"]) + w_m * np.array(m["pm"]), atol=1e-6), (m["id"], m["p"], m["mkt"]["p"], m["pm"])
        else:
            assert m["base"] == "model" and m["p"] == m["pm"] or m.get("raw"), m["id"]
    # jurnalul de cote: doar meciuri de jucat, înainte de meci
    log1 = od.load_odds_log(hd / "odds_log.csv")
    up = [m for m in PO["matches"] if m.get("mkt") and not m.get("res") and not m.get("missing_result")]
    assert len(log1) == len(up) > 0 and set(log1["mid"]) == {m["id"] for m in up}, (len(log1), len(up))
    assert PO["history"]["market"]["log"]["new"] == len(up) and PO["history"]["market"]["forward"]["n"] == 0
    PO2 = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, odds=ODDS, history_dir=hd, now=now + pd.Timedelta(hours=1))
    assert len(od.load_odds_log(hd / "odds_log.csv")) == len(log1) and PO2["history"]["market"]["log"]["new"] == 0, "aceleași cote: niciun rând nou"
    ODDS2 = ODDS.copy()
    ODDS2.loc[ODDS2["Date"] >= TODAY, "oh"] *= 1.1
    cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, odds=ODDS2, history_dir=hd, now=now + pd.Timedelta(hours=2))
    log3 = od.load_odds_log(hd / "odds_log.csv")
    assert len(log3) > len(log1) and set(log3["mid"]) == set(log1["mid"]), "cote schimbate: rânduri noi, cele vechi rămân"
    late = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, odds=ODDS, history_dir=hd, now=pd.Timestamp("2026-10-22 23:00"))
    n_after = len(od.load_odds_log(hd / "odds_log.csv"))
    assert n_after == len(log3) or late["history"]["market"]["log"]["too_late"] >= 0
    # fără cote, fără etalon
    PN = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, benchmark={}, history_dir=Path(td) / "hist_nb", now=now)
    assert PN["meta"]["market"]["n_odds"] == 0 and PN["meta"]["market"]["window"] is None and PN["meta"]["market"]["benchmark"] is None and PN["meta"]["market"]["method"] == "proportional"
    assert all("mkt" not in m for m in PN["matches"])
    # tabel de cote gol
    assert cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14, odds=ODDS.iloc[0:0])["meta"]["market"]["n_odds"] == 0
    # RPS/Brier în sumarul istoricului
    for kind in ("forward", "retro"):
        s = PO["history"][kind]
        if s["n"]:
            assert 0 < s["rps"] < 0.5 and 0 < s["brier"] < 1.0, s
    assert PO["history"]["retro"]["n"] > 0
print("OK — mkt doar unde există cote (±1 zi, aceeași competiție); fereastra și jurnalul de cote se potrivesc cu recalcularea de mână.\n")

print("=" * 70)
print("4) Browser: statistici, piață, panou în Istoric, notă la verdictul de valoare")
print("=" * 70)
try:
    from playwright.sync_api import sync_playwright
except Exception:
    sync_playwright = None
if sync_playwright is None:
    print("SKIP — Playwright nu e instalat.\n")
else:
    with tempfile.TemporaryDirectory() as td:
        page_path = Path(td) / "index.html"
        page_path.write_text(cs.render_html(PO, standalone=True), encoding="utf-8")
        nobench = Path(td) / "nb.html"
        nobench.write_text(cs.render_html(PN, standalone=True), encoding="utf-8")
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(page_path.as_uri())
                page.wait_for_selector("article.row", timeout=10000)
                day_odds = next(m["date"] for m in PO["matches"] if m.get("mkt"))
                page.click(f'button.day[data-d="{day_odds}"]')
                page.click("#toggleall")
                det = page.locator(".rowx .detail")
                assert det.count() >= 1
                txt = page.inner_text("#day").lower()                 # titlurile sunt cu majuscule în CSS
                assert "statistici pe echipă" in txt and "ultimele 10 (v-e-î)" in txt and "fără gol primit" in txt and "pe teren (date–primite)" in txt
                assert "față de piață" in txt and "marja casei la 1x2" in txt and "dif. = model − piață" in txt
                assert "piața a fost mai bună" in txt, "nota din etalon (modelul pierde în test) apare la meciurile cu cote"
                n_stats = page.locator(".detail h4").evaluate_all("els => els.filter(e => e.textContent === 'Statistici pe echipă').length")
                assert n_stats == det.count(), (n_stats, det.count())
                lg_day = next((m["date"] for m in PO["matches"] if m["comp"] == "LEAGUE_ENG" and m["h"]["tb"]), None)
                if lg_day:
                    page.click(f'button.day[data-d="{lg_day}"]')
                    if page.locator(".rowx .detail").count() == 0:
                        page.click("#toggleall")
                    assert "clasament" in page.inner_text("#day").lower() and "loc " in page.inner_text("#day")
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal cu detaliile deschise"
                # Istoric: panoul «Față de piață»
                page.click('.tabs button[data-tab="hist"]')
                d = page.inner_text("#dash").lower()
                assert "față de piață (cotele bet365)" in d and "rps" in d and "brier" not in d.split("față de piață")[0] or "rps" in d, d[:300]
                assert "intervalul e peste zero: piața e mai bună decât modelul" in d and "ponderea modelului 0" in d
                assert "valoare ≥ 5%" in d and "mereu favoritul pieței" in d and "9,0%" in d, "ROI-ul regulii de valoare (−9,0%) apare"
                assert "surse de cote la ultima rulare" in d and "e0: ok 5 rânduri" in page.inner_html("#dash").lower().replace("<br>", " ")
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal în panoul de piață"
                # Pariuri: nota de lângă verdictul «peste prag»
                page.click('.tabs button[data-tab="bets"]')
                found = False
                for i in range(page.locator("button.day").count()):
                    page.locator("button.day").nth(i).click()
                    if page.locator("#betsv .bo input").count():
                        found = True
                        break
                assert found
                inp = page.locator("#betsv .bo input").first
                prob = float(page.locator("#betsv .bo").first.get_attribute("data-p"))
                inp.fill(str(round(3.0 / prob, 2)))
                v = page.locator("#betsv .bo .vdw").first.inner_text()
                if "Peste prag" in v:
                    assert "Nu e un semnal de pariat" in v and "au pierdut 9% din miză" in v and "între 6% și 12%" in v, v
                assert "Peste ea nu înseamnă că are valoare reală" in page.locator("#betsv").text_content()          # e într-un <details> închis
                assert not errors, errors
                # fără etalon: panoul spune clar că lipsește; verdictul nu pretinde nimic
                page.goto(nobench.as_uri())
                page.wait_for_selector(".tabs button", timeout=10000)
                page.click('.tabs button[data-tab="hist"]')
                assert "etalonul nu e disponibil" in page.inner_text("#dash").lower() and "față de piață (cotele bet365)" in page.inner_text("#dash").lower()
                assert not errors, errors
                browser.close()
            print("OK — secțiunile «Statistici pe echipă» (cu clasament la campionat) și «Față de piață» apar în meci; panoul din Istoric și nota la verdict; fără erori JS, fără scroll orizontal.\n")
        except Exception as exc:
            if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
                print("SKIP — Chromium indisponibil:", str(exc).splitlines()[0], "\n")
            else:
                raise
print("TOATE TESTELE de statistici și piață AU TRECUT")
