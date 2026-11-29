"""
Teste offline pentru cups_site.py + build_site.py + site_template.html («Tabloul zilei»):
  * programul de meciuri: același meci din două surse (±1 zi) apare O dată, rezultatul bate programul, football-data.org bate openfootball,
    competiții necunoscute / anulate / echipe nerezolvate sunt scoase și raportate;
  * istoricul «la data meciului» (ultimele 5, H2H) nu include meciul însuși și nici ce a urmat;
  * onestitate: schimb TOATE rezultatele de la o dată încolo -> predicțiile meciurilor de dinainte (și ale celor din acea zi) rămân IDENTICE;
  * «a ieșit / nu a ieșit» recalculat de mână din scorul real; coerența cifrelor din payload (1X2, Peste/Sub, distribuția totalului);
  * JSON-ul din pagină: fără NaN, fără `</script>` care să închidă eticheta, nume cu HTML nu sparg pagina;
  * avertismentele de date vechi, build_site.build() cap-coadă pe date sintetice.
Date sintetice (nume inventate); nimic nu pleacă pe rețea.
"""
import json
import logging
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import build_site as bs
import cups_bets as cb
import cups_inference as ci
import cups_picks as cpk
import cups_site as cs
import european_cups as ec

logging.disable(logging.CRITICAL)
TODAY = pd.Timestamp("2026-10-21")
EVIL = "Delta </script><!-- <b>XSS</b> FC"

# ---------------------------------------------------------------------------
# Motor sintetic: 8 cluburi, campionat + CL, 5 sezoane; rundele de la TODAY-7 încolo sunt doar programate (r10 = 14.10 rămâne «fără rezultat»).
# ---------------------------------------------------------------------------
NAMES = ["Alfa FC", "Beta CF", "Gamma SK", EVIL, "Epsilon", "Zeta", "Eta", "Theta"]


def make_world(modify_from=None, shift=3):
    rng = np.random.default_rng(11)
    reg = ec.ClubRegistry()
    ids = [reg.resolve(n, "ENG") for n in NAMES]
    strength = rng.normal(0, 0.5, 8)
    recs = []
    for s in range(5):
        base = pd.Timestamp("2022-08-10") + pd.Timedelta(days=364 * s)            # ultimul sezon: runda r la 2026-08-05 + 7r (r10 = 14.10, r11 = 21.10 = azi)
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


def make_engine(**kw):
    M, reg, ids = make_world(**kw)
    eng = ci.CupEngine(M, reg, today=TODAY)
    return eng, ids


print("=" * 70)
print("1) Programul: dubluri între surse, rezultat > program, football-data.org > openfootball, ce se scoate")
print("=" * 70)
A, B, C, D, E, F = ("ENG:a", "ENG:b", "ENG:c", "ENG:d", "ENG:e", "ENG:f")
kick = pd.Timestamp("2026-10-25 15:00")
recs = [
    dict(Date="2026-10-20", Competition="CL", HomeId=A, AwayId=B, FTHG=2, FTAG=1, Played=True),                       # jucat, openfootball
    dict(Date="2026-10-13", Competition="CL", HomeId=A, AwayId=B, FTHG=0, FTAG=0, Played=True),                       # alt meci A-B, cu 7 zile înainte: NU e dublură
    dict(Date="2026-10-25", Kickoff=kick, Competition="LEAGUE_ENG", HomeId=C, AwayId=D, FTHG=np.nan, FTAG=np.nan, Played=False),   # program openfootball
    dict(Date="2026-10-12", Competition="LEAGUE_XXX", HomeId=E, AwayId=F, FTHG=1, FTAG=1, Played=True),               # competiție care nu e pe site
    dict(Date="2026-10-14", Competition="LEAGUE_ENG", HomeId=E, AwayId=F, FTHG=3, FTAG=3, Played=True, Cancelled=True),   # anulat
    dict(Date="2026-10-30", Competition="LEAGUE_ENG", HomeId=E, AwayId=F, FTHG=np.nan, FTAG=np.nan, Played=False),
    dict(Date="2026-10-30", Competition="LEAGUE_ENG", HomeId=E, AwayId=F, FTHG=np.nan, FTAG=np.nan, Played=False),    # dublură în aceeași sursă
]
M1 = ci.make_match_rows(recs)
M1["Played"] = M1["Played"].astype(bool)
up = pd.DataFrame([
    dict(Date=pd.Timestamp("2026-10-21"), Competition="CL", Stage="League, Matchday 1", StageType="league", HomeId=A, AwayId=B),     # același A-B din 20.10, cu data +1 zi
    dict(Date=pd.Timestamp("2026-10-26"), Competition="LEAGUE_ENG", Stage="", StageType="league", HomeId=C, AwayId=D),               # programul C-D mutat cu o zi
    dict(Date=pd.Timestamp("2026-10-27"), Competition="CL", Stage="League, Matchday 2", StageType="league", HomeId=A, AwayId=B),     # al treilea A-B (6 zile după): legitim
    dict(Date=pd.Timestamp("2026-10-28"), Competition="CL", Stage="", StageType="league", HomeId=None, AwayId=B),                    # echipă nerezolvată
])
fake = SimpleNamespace(matches=M1, upcoming=up)
sched, rep = cs.collect_schedule(fake, "2026-10-01", "2026-11-04")
assert rep["unresolved"] == 1 and rep["duplicates"] == 3, rep
rows = {(r.Competition, r.HomeId, r.AwayId, r.Date.date().isoformat()): r for r in sched.itertuples(index=False)}
assert set(rows) == {("CL", A, B, "2026-10-13"), ("CL", A, B, "2026-10-20"), ("CL", A, B, "2026-10-27"),
                     ("LEAGUE_ENG", C, D, "2026-10-26"), ("LEAGUE_ENG", E, F, "2026-10-30")}, sorted(rows)
r_play = rows[("CL", A, B, "2026-10-20")]
assert r_play.Played and (r_play.FTHG, r_play.FTAG) == (2, 1), "rezultatul trebuie să bată programul din cealaltă sursă"
r_cd = rows[("LEAGUE_ENG", C, D, "2026-10-26")]
assert r_cd.Source == "football-data.org" and not r_cd.Played, "data de la football-data.org (mutată) trebuie să câștige"
assert pd.Timestamp(r_cd.Kickoff) == kick, "ora din openfootball se păstrează când football-data.org nu are oră"
assert sched["Date"].is_monotonic_increasing
assert len(cs.collect_schedule(fake, "2026-10-14", "2026-10-19")[0]) == 0, "fereastra respectată"
print("OK — 5 meciuri rămase din 11 rânduri; 3 dubluri + 1 echipă nerezolvată raportate; competiția străină și meciul anulat scoase.\n")

print("=" * 70)
print("2) History: ultimele 5 și H2H «la data meciului» (fără meciul însuși, fără viitorul)")
print("=" * 70)
hist_recs = [dict(Date=f"2026-0{m}-1{d}", Competition="LEAGUE_ENG", HomeId=(A if k % 2 == 0 else B), AwayId=(B if k % 2 == 0 else A),
                  FTHG=k % 4, FTAG=(k + 1) % 3, Played=True)
             for k, (m, d) in enumerate([(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (8, 0)])]
hist_recs += [dict(Date="2026-03-05", Competition="CL", HomeId=A, AwayId=C, FTHG=4, FTAG=0, Played=True),
              dict(Date="2026-09-05", Competition="CL", HomeId=A, AwayId=C, FTHG=0, FTAG=1, Played=False)]       # nejucat: nu intră în istoric
H = cs.History(ci.make_match_rows(hist_recs).assign(Played=lambda d: d["Played"].astype(bool)))
when = pd.Timestamp("2026-06-10")                      # chiar ziua unui meci A-B: acela NU intră
last = H.last(A, when, 5)
assert [g[0].strftime("%m-%d") for g in last] == ["05-10", "04-10", "03-10", "03-05", "02-10"], [g[0] for g in last]
assert H.count_before(A, when) == 6 and H.count_before(A, pd.Timestamp("2026-01-10")) == 0
assert all(g[0] < when for g in last)
h_ab = H.h2h(A, B, when)
assert h_ab["n"] == 5 and h_ab["home_w"] + h_ab["draws"] + h_ab["away_w"] == 5, h_ab
h_ba = H.h2h(B, A, when)                               # perspectiva inversă: victoriile se schimbă între ele
assert (h_ba["home_w"], h_ba["away_w"], h_ba["draws"]) == (h_ab["away_w"], h_ab["home_w"], h_ab["draws"])
assert [m[0].strftime("%m-%d") for m in h_ab["recent"]] == ["05-10", "04-10", "03-10", "02-10"], "ultimele 4, cele mai noi primele"
assert H.h2h(A, C, pd.Timestamp("2026-12-01"))["n"] == 1, "meciul nejucat nu e întâlnire directă"
# de mână: k=0 A-B 0-1 (B), k=1 B-A 1-2 (A), k=2 A-B 2-0 (A), k=3 B-A 3-1 (B), k=4 A-B 0-2 (B) => A 2 victorii, B 3, egaluri 0
assert (h_ab["home_w"], h_ab["away_w"], h_ab["draws"]) == (2, 3, 0), h_ab
print("OK\n")

print("=" * 70)
print("3) Onestitate: schimb rezultatele de la 30.09 încolo -> predicțiile de dinainte rămân IDENTICE")
print("=" * 70)
eng1, ids = make_engine()
eng2, _ = make_engine(modify_from="2026-09-30")
P1 = cs.build_payload(eng1, today=TODAY, days_back=30, days_ahead=14)
P2 = cs.build_payload(eng2, today=TODAY, days_back=30, days_ahead=14)
assert P1["meta"]["n"] == P2["meta"]["n"] and P1["meta"]["n_played"] >= 12, P1["meta"]
assert P1["meta"]["honest_trained_until"] == P2["meta"]["honest_trained_until"]
by1 = {m["id"]: m for m in P1["matches"]}
by2 = {m["id"]: m for m in P2["matches"]}
assert set(by1) == set(by2)
SAME = ("p", "xg", "elo", "score", "score_p", "ov", "dc", "pick", "top_scores", "tdist", "notable", "scorers", "h2h", "pred", "conf")
n_before = n_same_day = n_after_diff = 0
for k, m1 in by1.items():
    m2 = by2[k]
    if not m1["asof"]:
        continue
    if m1["date"] < "2026-09-30":
        n_before += 1
        for f in SAME + ("h", "a"):
            assert m1[f] == m2[f], f"scurgere din viitor: «{f}» diferă la {k}"
        assert m1["res"] == m2["res"], "meciurile de dinainte nu au fost atinse"
    elif m1["date"] == "2026-09-30":
        n_same_day += 1
        for f in SAME + ("h", "a"):
            assert m1[f] == m2[f], f"predicția meciului din ziua schimbată depinde de propriul rezultat: «{f}» la {k}"
        assert m2["res"]["hg"] == m1["res"]["hg"] + 3, "controlul negativ: rezultatul real chiar s-a schimbat"
    elif m1["p"] != m2["p"]:
        n_after_diff += 1
assert n_before >= 4 and n_same_day >= 2, (n_before, n_same_day)
assert n_after_diff >= 2, "controlul negativ: meciurile de DUPĂ schimbare trebuie să vadă diferența (altfel testul nu dovedește nimic)"
print(f"OK — {n_before} meciuri anterioare + {n_same_day} din ziua schimbată: identice; {n_after_diff} de după: diferite (control).\n")

print("=" * 70)
print("4) „A ieșit / nu a ieșit” și cifrele de acuratețe, recalculate de mână")
print("=" * 70)
played = [m for m in P1["matches"] if m["res"]]
assert played and all(m["asof"] and m["hit"] for m in played)
for m in played:
    hg, ag = m["res"]["hg"], m["res"]["ag"]
    assert m["res"]["r"] == ("H" if hg > ag else ("A" if ag > hg else "D"))
    assert m["hit"]["x12"] == (m["pred"] == m["res"]["r"])
    assert m["hit"]["score"] == (m["score"] == f"{hg}-{ag}")
    assert m["hit"]["o25"] == ((m["ov"]["o25"] > 0.5) == (hg + ag >= 3))
    assert m["hit"]["btts"] == ((m["ov"]["btts"] > 0.5) == (hg >= 1 and ag >= 1))
    mk = m["pick"]["main"]
    assert (m["hit"]["main"] is None) == (mk is None)
    if mk:
        assert m["hit"]["main"] == cpk.pick_hit(mk["code"], hg, ag)
    gl = m["pick"]["goals"]
    assert (m["hit"]["goals"] is None) == (gl is None)
    if gl:
        assert m["hit"]["goals"] == cpk.pick_hit(gl["code"], hg, ag)
    assert m["pred"] == "HDA"[int(np.argmax(m["p"]))], "prezicerea = rezultatul cu probabilitatea cea mai mare"
tr = P1["meta"]["track_record"]
assert tr["n"] == len(played)
assert abs(tr["x12"] - sum(m["pred"] == m["res"]["r"] for m in played) / len(played)) < 1e-12
assert abs(tr["base_home"] - sum(m["res"]["hg"] > m["res"]["ag"] for m in played) / len(played)) < 1e-12
assert tr["main"]["n"] == sum(1 for m in played if m["hit"]["main"] is not None)
assert cs.track_record([])["n"] == 0
print(f"OK — {len(played)} meciuri jucate verificate rând cu rând; track_record = media lor.\n")

print("=" * 70)
print("5) Coerența cifrelor din payload (același matrice de scor în spatele tuturor)")
print("=" * 70)
for m in P1["matches"]:
    assert abs(sum(m["p"]) - 1) < 1e-9 and all(0 <= x <= 1 for x in m["p"]), m["p"]
    assert abs(sum(m["tdist"]) - 1) < 1e-6 and len(m["tdist"]) == 6
    assert abs(m["ov"]["o25"] - sum(m["tdist"][3:])) < 1e-6, (m["ov"]["o25"], m["tdist"])
    assert abs(m["ov"]["o35"] - sum(m["tdist"][4:])) < 1e-6
    assert m["ov"]["o15"] >= m["ov"]["o25"] >= m["ov"]["o35"] - 1e-12
    assert len(m["top_scores"]) == 3 and m["top_scores"][0][2] >= m["top_scores"][1][2] >= m["top_scores"][2][2]
    assert abs(m["dc"][0] - (m["p"][0] + m["p"][1])) < 1e-6 and abs(m["dc"][1] - (m["p"][1] + m["p"][2])) < 1e-6
    assert len(m["h"]["last5"]) <= 5 and len(m["a"]["last5"]) <= 5
    assert m["h"]["pts"] == sum({"W": 3, "D": 1, "L": 0}[x["r"]] for x in m["h"]["last5"])
    assert all(x["d"] < m["date"] for x in m["h"]["last5"] + m["a"]["last5"]), "ultimele 5 sunt strict dinaintea meciului"
    assert len(m["notable"]) <= 5 and all(n["p"] >= 0.05 and n["lift"] >= 1.25 - 1e-9 for n in m["notable"])
    if m["res"]:
        assert not m["missing_result"] and m["asof"]
    else:
        assert m["missing_result"] == (m["date"] < TODAY.date().isoformat()), "un meci din trecut fără rezultat e semnalat"
meta = P1["meta"]
assert meta["n"] == len(P1["matches"]) == meta["n_played"] + meta["n_upcoming"] + meta["n_missing_result"]
assert meta["n_missing_result"] > 0 and meta["n_upcoming"] > 0, "scenariul trebuie să conțină și meciuri fără rezultat, și viitoare"
dates = [m["date"] for m in P1["matches"]]
assert dates == sorted(dates) and min(dates) >= meta["start"] and max(dates) <= meta["end"]
assert meta["honest_trained_until"] < min(m["date"] for m in P1["matches"] if m["res"])
print("OK\n")

print("=" * 70)
print("6) Date vechi: avertismente la nivel de meci + prospețime pe competiții")
print("=" * 70)
miss = next(m for m in P1["matches"] if m["missing_result"])
assert miss["res"] is None and not miss["asof"] and miss["date"] < TODAY.date().isoformat()
fr = {f["comp"]: f for f in cs.freshness(eng1, TODAY)}
assert (fr["CL"]["days"], fr["CL"]["level"]) == (21, "ok"), fr["CL"]               # ultimul CL: 30.09 -> 21 zile (prag cupă: ok până la 21)
assert (fr["LEAGUE_ENG"]["days"], fr["LEAGUE_ENG"]["level"]) == (14, "warn"), fr["LEAGUE_ENG"]    # ultimul campionat: 07.10 -> 14 zile (prag campionat: ok până la 10, avertisment până la 21)
assert fr["EL"]["level"] == "none" and fr["EL"]["last"] is None and fr["LEAGUE_ESP"]["level"] == "none"
early = {f["comp"]: f for f in cs.freshness(eng1, TODAY - pd.Timedelta(days=7))}
assert (early["LEAGUE_ENG"]["days"], early["LEAGUE_ENG"]["level"]) == (7, "ok"), early["LEAGUE_ENG"]
late = {f["comp"]: f for f in cs.freshness(eng1, TODAY + pd.Timedelta(days=30))}
assert (late["CL"]["days"], late["CL"]["level"]) == (51, "warn") and late["LEAGUE_ENG"]["level"] == "stale", late
# un club fără niciun meci în date
sb = cs.SiteBuilder(eng1, today=TODAY)
w = sb._warnings("CL", "ENG:necunoscut", ids[0], TODAY, False)
assert any("niciun meci în date" in x for x in w), w
w2 = sb._warnings("LEAGUE_ENG", ids[0], ids[1], TODAY + pd.Timedelta(days=90), False)
assert any("ultimul meci cunoscut" in x for x in w2) and any("se opresc la" in x for x in w2), w2
print("OK\n")

print("=" * 70)
print("7) JSON-ul din pagină: NaN, tipuri numpy, `</script>` în nume")
print("=" * 70)
nasty = {"a": float("nan"), "b": np.float64("inf"), "c": np.int64(3), "d": pd.Timestamp("2026-10-24"), "e": "</script><!-- x   y   z",
         "f": np.array([1.0, np.nan]), "g": pd.NaT, "h": np.bool_(True), "i": (1, 2), "j": {1: np.float32(0.5)}}
txt = cs.to_json_text(nasty)
assert "NaN" not in txt and "Infinity" not in txt and "</" not in txt and "<!--" not in txt and " " not in txt and " " not in txt
back = json.loads(txt)
assert back["a"] is None and back["b"] is None and back["c"] == 3 and back["d"] == "2026-10-24" and back["e"] == nasty["e"]
assert back["f"] == [1.0, None] and back["g"] is None and back["h"] is True and back["i"] == [1, 2] and back["j"] == {"1": 0.5}
frag = cs.render_html(P1)
tpl_text = Path(cs.TEMPLATE).read_text(encoding="utf-8")
assert cs.PLACEHOLDER not in frag and frag.count("</script>") == tpl_text.count("</script>"), "numele cu </script> NU au voie să închidă eticheta"
m_json = re.search(r'<script id="data" type="application/json">(.*?)</script>', frag, re.S)
data = json.loads(m_json.group(1))
assert data["meta"]["n"] == P1["meta"]["n"] and len(data["matches"]) == len(P1["matches"])
assert any(EVIL in (m["h"]["name"], m["a"]["name"]) for m in data["matches"]), "numele ciudat trebuie să ajungă intact în date"
assert "<!doctype" not in frag.lower() and "<html" not in frag.lower() and "<body" not in frag.lower(), "fragmentul nu are schelet HTML"
assert '<meta name="claude:viewport-fit-sides"' in frag and "<title>" in frag
full = cs.render_html(P1, standalone=True)
assert full.startswith("<!doctype html>") and full.count("<body>") == 1 and full.rstrip().endswith("</body></html>") and full.count("<html") == 1
assert full.index("<title>") < full.index("<body>") < full.index('<header class="top">')
with tempfile.TemporaryDirectory() as td:
    bad = Path(td) / "bad.html"
    bad.write_text("<p>fără loc pentru date</p>", encoding="utf-8")
    try:
        cs.render_html(P1, template_path=bad)
        raise AssertionError("trebuia ValueError")
    except ValueError:
        pass
    bad.write_text(cs.PLACEHOLDER + cs.PLACEHOLDER, encoding="utf-8")
    try:
        cs.render_html(P1, template_path=bad)
        raise AssertionError("trebuia ValueError")
    except ValueError:
        pass
print("OK\n")

print("=" * 70)
print("8) Referința din backtest vine din JSON (nu scrisă de mână) și build_site.build() cap-coadă")
print("=" * 70)
summ = cs.load_summary()
assert summ is not None, "cups_backtest_summary.json lipsește"
ref = cs._reference(summ)
assert set(ref) == {"cup", "league", "euro2"} and all(0.3 < ref[k]["base"] < ref[k]["acc"] < 0.8 for k in ref), ref
assert ref["cup"]["n"] == summ["n"] and abs(ref["cup"]["acc"] - summ["models"]["blend0.75"]["accuracy"]) < 1e-12
assert cs._reference(None) == {} and cs._reference({"models": {}}) == {}, "JSON incomplet nu strică pagina"
with tempfile.TemporaryDirectory() as td:
    M, reg, _ids = make_world()
    orig = ec.load_matches
    ec.load_matches = lambda first_season=2011, **kw: (M, reg)
    try:
        out = Path(td) / "sub" / "index.html"
        logs = []
        hist_dir = Path(td) / "hist"                  # NICIODATĂ folderul real de istoric: testul ar scrie meciuri sintetice în registrul tău
        pay = bs.build(str(out), days_back=30, days_ahead=14, today="2026-10-21", offline=True, log=logs.append,
                       history_dir=hist_dir, now="2026-10-20 09:00")
    finally:
        ec.load_matches = orig
    assert (hist_dir / "ledger.csv").exists() and pay["history"]["ledger"]["snapshots"] > 0 and any("Istoric" in l for l in logs)
    html_out = out.read_text(encoding="utf-8")
    assert html_out.startswith("<!doctype html>") and len(html_out) > 20000 and pay["meta"]["n"] > 20
    assert any("Site scris" in l for l in logs) and any("ATENȚIE" in l for l in logs), "lipsa EL/ECL/campionate trebuie să apară în jurnal"
    assert json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html_out, re.S).group(1))["meta"]["n"] == pay["meta"]["n"]
print("OK\n")

print("=" * 70)
print("9) Browser real (doar dacă Playwright + Chromium există): fără erori JS, fiecare zi arată exact meciurile ei, fără scroll orizontal")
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
        page_path.write_text(cs.render_html(P1, standalone=True), encoding="utf-8")
        try:
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(page_path.as_uri())
                page.wait_for_selector("article.row", timeout=10000)       # vederea implicită: lista compactă
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal la lățime de telefon"
                # ziua aleasă trebuie să fie vizibilă în bara de zile de la prima afișare (bug de derulare reparat)
                sel_box = page.evaluate("""() => { const s = document.querySelector('#strip [aria-pressed="true"]').getBoundingClientRect(), c = document.getElementById('strip').getBoundingClientRect();
                    return [s.left >= c.left - 1, s.right <= c.right + 1]; }""")
                assert all(sel_box), ("ziua aleasă nu e vizibilă în bara de zile", sel_box)
                # primul meci apare pe primul ecran de telefon, nu sub texte
                first_top = page.evaluate("document.querySelector('article.row').getBoundingClientRect().top")
                assert first_top < 700, ("primul meci prea jos pe telefon", first_top)
                # doar bara cu zilele rămâne lipită sus la derulare
                page.evaluate("window.scrollTo(0, 600)")
                nav_top = page.evaluate("document.querySelector('.navbar').getBoundingClientRect().top")
                brand_bottom = page.evaluate("document.querySelector('.brandbar').getBoundingClientRect().bottom")
                assert abs(nav_top) < 2 and brand_bottom < 0, (nav_top, brand_bottom)
                page.evaluate("window.scrollTo(0, 0)")
                assert page.evaluate("document.body.innerHTML.includes('<b>XSS</b>')") is False, "numele cu HTML trebuie escapat"
                by_day = {}
                for m in P1["matches"]:
                    by_day[m["date"]] = by_day.get(m["date"], 0) + 1
                pills = page.locator("button.day")
                assert pills.count() == len(by_day), (pills.count(), len(by_day))
                for i in range(pills.count()):                       # fiecare zi arată exact meciurile ei
                    pills.nth(i).click()
                    d = pills.nth(i).get_attribute("data-d")
                    assert page.locator("article.row").count() == by_day[d], (d, page.locator("article.row").count(), by_day[d])
                    assert page.locator("article.card").count() == 0
                n_rows = page.locator("article.row").count()
                page.check("#onlypicks")
                assert page.locator("article.row").count() <= n_rows
                page.uncheck("#onlypicks")
                assert page.locator("article.row").count() == n_rows
                # rândul se deschide/închide din tastatură-buton și păstrează focusul; "Deschide toate" funcționează
                btn = page.locator("button.rowmain").first
                assert btn.get_attribute("aria-expanded") == "false"
                btn.click()
                btn = page.locator("button.rowmain").first
                assert btn.get_attribute("aria-expanded") == "true" and page.locator(".rowx .detail").count() == 1
                assert page.evaluate("document.activeElement.classList.contains('rowmain')"), "focusul trebuie păstrat pe rând"
                page.click("#toggleall")
                assert page.locator(".rowx .detail").count() == n_rows
                page.click("#toggleall")
                assert page.locator(".rowx .detail").count() == 0
                # comutatorul Listă/Carduri: aceleași meciuri, alt aspect, alegerea rămâne la schimbarea zilei
                page.click('#view button[data-view="cards"]')
                assert page.locator("article.card").count() == n_rows and page.locator("article.row").count() == 0
                assert page.locator("button.day").nth(0).evaluate("e => e.click()") is None
                assert page.locator("article.card").count() == by_day[page.locator("button.day").nth(0).get_attribute("data-d")]
                page.click('#view button[data-view="list"]')
                assert page.locator("article.row").count() > 0 and page.locator("article.card").count() == 0
                # banner-ele sunt pliabile (<details>) și nu apar duplicate
                titles = [t.strip() for t in page.locator("details.banner summary").all_inner_texts()]            # «Pagina nu e proaspătă» + (cel mult) unul pentru rezultate vechi
                assert len(titles) <= 2 and len({t.split("·")[0] for t in titles}) == len(titles), titles
                # fila «Pariuri propuse»: aceleași zile, 3 secțiuni, probabilități afișate, cotele casei comparate, fără scroll orizontal
                assert page.locator('.tabs button[aria-selected="true"]').get_attribute("data-tab") == "match"
                page.click('.tabs button[data-tab="bets"]')
                assert page.locator("#betsv").is_visible() and not page.locator("#day").is_visible() and not page.locator(".controls").is_visible()
                assert page.locator('.tabs button[aria-selected="true"]').get_attribute("data-tab") == "bets"
                with_input = None
                for i in range(pills.count()):
                    pills.nth(i).click()
                    assert page.locator("#betsv .bsec").count() == 5, (i, page.locator("#betsv").inner_text()[:200])     # cele 3 propuneri + combinațiile + (în «Toate selecțiile») simple, bilet, neobișnuite
                    assert "cele 3 propuneri" in page.locator("#betsv .bsec").nth(0).inner_text().lower() and page.locator("#betsv details.allsel .bsec").count() == 3
                    singles = page.locator("#betsv details.allsel .bsec").nth(0).locator("article.bet")
                    assert singles.count() <= cb.TOP_SINGLES
                    for j in range(singles.count()):
                        assert re.fullmatch(r"\d+(\.\d)?%", singles.nth(j).locator(".bp strong").text_content().strip())      # text_content: lista e într-un <details> închis
                    if with_input is None and page.locator("#betsv .bo input").count():
                        with_input = i
                    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal în fila de pariuri"
                assert "<b>XSS</b>" not in page.locator("#betsv").inner_html()
                assert with_input is not None, "nicio zi cu o selecție de jucat în datele de test"
                pills.nth(with_input).click()
                inp = page.locator("#betsv .bo input").first
                prob = float(page.locator("#betsv .bo").first.get_attribute("data-p"))
                inp.fill("abc")
                assert page.locator("#betsv .bo .vdw").first.inner_text().strip() == "", "cotă nevalidă: nu se afișează verdict"
                inp.fill(str(max(1.01, round(0.9 / prob, 2))).replace(".", ","))          # cotă sub cea corectă (virgula zecimală e acceptată)
                assert "prag" in page.locator("#betsv .bo .vdw").first.inner_text() or "Probabilitate" in page.locator("#betsv .bo .vdw").first.inner_text()
                inp.fill(str(round(3.0 / prob, 2)))
                v3 = page.locator("#betsv .bo .vdw").first.inner_text()
                assert "Peste prag" in v3 or "Probabilitate" in v3, v3                     # peste prag, sau prea improbabil ca să pretind valoare
                # fila «Istoric» fără registru: mesaj clar + acuratețea din fereastră + backtest-ul; bara de zile dispare
                page.click('.tabs button[data-tab="hist"]')
                assert page.locator("#histv").is_visible() and not page.locator(".nav").is_visible()
                body_text = page.inner_text("body").lower()
                assert "fără registru" in body_text and "cât a nimerit" in body_text and "cât de sigur e" in body_text
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
                page.click('.tabs button[data-tab="match"]')
                assert page.locator("article.row").count() > 0 and page.locator("#day").is_visible()
                assert not errors, errors
                browser.close()
            print(f"OK — {len(by_day)} zile verificate (rânduri = meciuri, și în vederea cu carduri), zi aleasă vizibilă, primul meci pe primul ecran, bară de zile lipită, rând deschis/închis, tab-uri (meciuri / pariuri / istoric), verdict pe cota casei, fără erori JS, fără scroll orizontal la 400px, nume escapate.\n")
        except Exception as exc:                       # lipsă browser în mediu: nu e eșec al codului
            if "Executable doesn't exist" in str(exc) or "BrowserType.launch" in str(exc):
                print("SKIP — Chromium indisponibil:", str(exc).splitlines()[0], "\n")
            else:
                raise
        else:
            # pagina cu registru (payload-ul din grupa 8): dashboard-ul cu grafice, tooltip, salt la ziua apăsată, învățare, fără scroll orizontal
            hpath = Path(td) / "hist.html"
            hpath.write_text(cs.render_html(pay, standalone=True), encoding="utf-8")
            with sync_playwright() as pw:
                browser = pw.chromium.launch()
                page = browser.new_page(viewport={"width": 400, "height": 900})
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(hpath.as_uri())
                page.wait_for_selector("article.row", timeout=10000)
                page.click('.tabs button[data-tab="hist"]')
                assert page.locator("#dash .panel").count() >= 5
                assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), "scroll orizontal în dashboard la 400px"
                assert page.locator("#dash .lrow").count() == 9 and page.locator("#dash .lk.on").count() == 0, "date puține: învățarea rămâne inactivă"
                txt = page.inner_text("#dash").lower()
                assert "real (ante-meci)" in txt and "reconstituit" in txt and "învăț din istoric" in txt
                bars = page.locator("#ch1 path.bar")
                assert bars.count() >= 1
                bars.first.hover(); page.wait_for_timeout(150); bars.first.hover()           # prima mișcare poate derula pagina, ceea ce ascunde corect tooltip-ul
                assert page.locator(".tip").is_visible() and "1x2 corect" in page.locator(".tip").inner_text().lower()
                day_target = bars.last.get_attribute("data-goday")
                bars.last.click()
                assert page.locator('.tabs button[aria-selected="true"]').get_attribute("data-tab") == "match"
                assert page.locator('#strip [aria-pressed="true"]').get_attribute("data-d") == day_target
                assert not errors, errors
                browser.close()
            print("OK — dashboard cu registru: panouri, grafic pe zile, tooltip, salt la ziua apăsată, 9 verdicte de învățare (toate inactive), fără scroll orizontal.\n")

print("TOATE TESTELE DE SITE AU TRECUT")
