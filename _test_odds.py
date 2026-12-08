"""
Teste offline pentru odds_data.py și odds_benchmark.py. Date sintetice cu răspunsuri calculate de mână; nimic nu pleacă pe rețea.

  1. cote -> probabilități fără marjă (proporțional / putere), marja, erori la cote invalide
  2. citirea fișierelor football-data (coloane lipsă = eroare clară, nume nelegate raportate, zi-lună-an, Peste/Sub opționale)
  3. fetch_current_odds cu o funcție de descărcare falsă: fișier care cade nu oprește restul, dubluri scoase, nimic descărcat = (None, raport)
  4. legarea de meciuri: toleranță de o zi, fără cote = NaN / lipsă (nu se inventează)
  5. jurnalul de cote: doar înainte de meci, append-only, fără rânduri identice
  6. metrici (log-loss, Brier, RPS) verificate de mână; amestecul log-liniar; alegerea ponderii
  7. comparația model–piață: model slab față de piață -> interval peste zero; ROI verificat de mână; concluzie pe un set sintetic cap-coadă
  8. forward_vs_market, trim_benchmark/load_benchmark (inclusiv fișier lipsă / stricat)
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import odds_benchmark as ob
import odds_data as od

print("=" * 70)
print("1) devig / marjă")
print("=" * 70)
P = od.devig([[2.0, 3.0, 6.0]])
assert np.allclose(P, [[0.5, 1 / 3, 1 / 6]]) and abs(od.overround([[2.0, 3.0, 6.0]])[0]) < 1e-12, "fără marjă: probabilitățile = 1/cotă"
odds = np.array([[1.8, 3.5, 5.0], [2.5, 3.2, 2.9], [1.25, 6.0, 12.0]])
q = 1 / odds
prop, powr = od.devig(odds, "proportional"), od.devig(odds, "power")
assert np.allclose(prop.sum(axis=1), 1) and np.allclose(powr.sum(axis=1), 1)
assert np.allclose(prop, q / q.sum(axis=1, keepdims=True)), "proporțional = 1/cotă împărțit la sumă (de mână)"
assert np.allclose(od.overround(odds), q.sum(axis=1) - 1) and (od.overround(odds) > 0).all()
ar = np.arange(len(odds))
fav, dog = q.argmax(axis=1), q.argmin(axis=1)
assert (powr[ar, fav] > prop[ar, fav]).all() and (powr[ar, dog] < prop[ar, dog]).all(), "metoda putere scade mai mult pe outsider, crește favoritul"
assert np.allclose(od.devig([[2.0, 2.0]])[0], [0.5, 0.5]) and abs(od.devig([[1.9, 1.9]], "power")[0, 0] - 0.5) < 1e-9, "2 rezultate, simetric"
for bad in ([[1.0, 3.0, 5.0]], [[0.9, 3.0, 5.0]], [[np.nan, 3.0, 5.0]]):
    try:
        od.devig(bad)
        raise SystemExit(f"cote invalide acceptate: {bad}")
    except ValueError:
        pass
try:
    od.devig(odds, "magie")
    raise SystemExit("metodă necunoscută acceptată")
except ValueError:
    pass
assert od.season_code("2026-11-03") == "2627" and od.season_code("2027-02-01") == "2627" and od.season_code("2026-06-30") == "2526" and od.season_code("2026-07-01") == "2627"
print("OK\n")


class FakeReg:
    """Registru fals: find(nume, țară) -> 'ȚARĂ:nume' pentru numele cunoscute, None altfel."""
    KNOWN = {"Man City", "Arsenal", "Chelsea", "Fulham", "Bayern", "Dortmund"}

    def find(self, name, country=None):
        return f"{country}:{name.lower().replace(' ', '-')}" if name in self.KNOWN else None


REG = FakeReg()
CSV = ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,B365H,B365D,B365A,B365>2.5,B365<2.5\n"
       "E0,03/11/2026,20:00,Man City,Arsenal,,,1.80,3.60,4.50,1.70,2.10\n"
       "E0,04/11/2026,20:00,Chelsea,Fulham,,,1.50,4.20,6.50,,\n"
       "E0,05/11/2026,20:00,Chelsea,Nimeni FC,,,2.00,3.40,3.60,1.90,1.90\n"      # nume nelegat
       "E0,06/11/2026,20:00,Fulham,Arsenal,,,0.90,3.40,3.60,1.90,1.90\n"          # cotă ≤ 1: rând aruncat
       "D1,07/11/26,15:30,Bayern,Dortmund,,,1.40,5.00,7.50,1.45,2.70\n"           # an cu două cifre
       "E1,03/11/2026,20:00,Man City,Arsenal,,,1.80,3.60,4.50,1.70,2.10\n"       # alt campionat: nu e pe site
       ",,,,,,,,,,,\n")
print("=" * 70)
print("2) citirea fișierelor football-data")
print("=" * 70)
T, rep = od.parse_fd_csv(CSV, REG)
assert len(T) == 3 and set(T["Competition"]) == {"LEAGUE_ENG", "LEAGUE_GER"}, T
assert rep["unlinked_names"] == {"ENG:Nimeni FC": 1}, rep
r0 = T[(T["HomeId"] == "ENG:man-city")].iloc[0]
assert r0["Date"] == pd.Timestamp("2026-11-03") and (r0["oh"], r0["od"], r0["oa"]) == (1.8, 3.6, 4.5) and (r0["o_over"], r0["o_under"]) == (1.7, 2.1), "zi/lună/an, nu lună/zi"
assert abs(r0["mh"] + r0["md"] + r0["ma"] - 1) < 1e-12 and abs(r0["margin"] - (1 / 1.8 + 1 / 3.6 + 1 / 4.5 - 1)) < 1e-12
assert abs(r0["mo"] - (1 / 1.7) / (1 / 1.7 + 1 / 2.1)) < 1e-12, "Peste 2.5 fără marjă, de mână"
r1 = T[(T["HomeId"] == "ENG:chelsea")].iloc[0]
assert np.isnan(r1["o_over"]) and np.isnan(r1["mo"]), "fără Peste/Sub: NaN, nu inventat"
assert T[T["Competition"] == "LEAGUE_GER"].iloc[0]["Date"] == pd.Timestamp("2026-11-07")
assert rep["first"] == "2026-11-03" and rep["last"] == "2026-11-07" and rep["rows_raw"] == 5
try:                                                       # coloane lipsă -> eroare clară
    od.parse_fd_csv("Div,Date,HomeTeam,AwayTeam\nE0,01/01/2026,A,B\n", REG)
    raise SystemExit("coloane lipsă acceptate")
except ValueError as ex:
    assert "B365H" in str(ex)
try:
    od.load_matches_odds(pd.DataFrame({"Division": ["E0"], "MatchDate": ["2026-01-01"]}), REG)
    raise SystemExit("coloane lipsă acceptate (DataFrame)")
except ValueError as ex:
    assert "OddHome" in str(ex)
Tp, _ = od.parse_fixtures_odds(CSV, REG)
assert len(Tp) == 3, "numele vechi rămâne valabil"
print("OK\n")

print("=" * 70)
print("3) fetch_current_odds cu descărcare falsă")
print("=" * 70)


class Resp:
    def __init__(self, code, text=""):
        self.status_code, self.content = code, text.encode("utf-8")


def make_get(table):
    calls = []

    def get(url, timeout=None):
        calls.append(url)
        for k, v in table.items():
            if url.endswith(k):
                if isinstance(v, Exception):
                    raise v
                return v
        return Resp(404)
    get.calls = calls
    return get


g = make_get({"/2627/E0.csv": Resp(200, CSV), "/fixtures.csv": Resp(200, CSV), "/2627/D1.csv": Resp(500), "/2627/SP1.csv": TimeoutError("lent")})
out, frep = od.fetch_current_odds(REG, "2026-11-03", get=g)
assert len(g.calls) == 6 and all("2627" in u or u.endswith("fixtures.csv") for u in g.calls), g.calls
assert len(out) == 3 and frep["rows"] == 3, "același meci în fișierul sezonului și în fixtures: o singură dată"
assert frep["files"]["E0"].startswith("ok 3") and frep["files"]["fixtures"].startswith("ok 3")
assert "HTTP 500" in frep["files"]["D1"] and "TimeoutError" in frep["files"]["SP1"] and "HTTP 404" in frep["files"]["I1"], frep
none, nrep = od.fetch_current_odds(REG, "2026-11-03", get=make_get({}))
assert none is None and "rows" not in nrep and len(nrep["files"]) == 6
bad_cols, brep = od.fetch_current_odds(REG, "2026-11-03", get=make_get({"fixtures.csv": Resp(200, "Div,Date\nE0,01/01/2026\n")}))
assert bad_cols is None and "ValueError" in brep["files"]["fixtures"], brep
print("OK — un fișier care cade e raportat, restul se folosesc; nimic descărcat -> (None, raport).\n")

print("=" * 70)
print("4) legarea de meciuri (toleranță de o zi, fără inventat)")
print("=" * 70)
frame = pd.DataFrame(dict(Date=pd.to_datetime(["2026-11-03", "2026-11-04", "2026-11-09", "2026-11-05"]), HomeId=["ENG:man-city", "ENG:chelsea", "ENG:chelsea", "ENG:fulham"],
                          AwayId=["ENG:arsenal", "ENG:fulham", "ENG:fulham", "ENG:arsenal"], Competition="LEAGUE_ENG"))
att = od.attach(frame, T, tol_days=1)
assert len(att) == 4 and list(att["HomeId"]) == list(frame["HomeId"]), "ordinea și numărul rândurilor se păstrează"
assert att.loc[0, "oh"] == 1.8 and att.loc[1, "oh"] == 1.5
assert np.isnan(att.loc[2, "oh"]), "Chelsea–Fulham la 9.11 când cotele sunt la 4.11 (5 zile): NaN"
assert np.isnan(att.loc[3, "oh"]), "nicio cotă pentru Fulham–Arsenal"
shifted = frame.assign(Date=frame["Date"] + pd.Timedelta(days=1))
assert od.attach(shifted, T, tol_days=1).loc[0, "oh"] == 1.8 and np.isnan(od.attach(shifted.assign(Date=shifted["Date"] + pd.Timedelta(days=1)), T, tol_days=1).loc[0, "oh"])
mt = [dict(id="2026-11-03|LEAGUE_ENG|ENG:man-city|ENG:arsenal", date="2026-11-03"), dict(id="2026-11-04|LEAGUE_ENG|ENG:chelsea|ENG:fulham", date="2026-11-04"),
      dict(id="2026-11-09|LEAGUE_ENG|ENG:chelsea|ENG:fulham", date="2026-11-09"), dict(id="2026-11-05|CL|ENG:chelsea|ENG:fulham", date="2026-11-05")]
mo = od.match_odds(mt, T, "power")
assert set(mo) == {mt[0]["id"], mt[1]["id"]}, ("Chelsea–Fulham în CL (aceeași echipă, alt turneu) nu primește cotele campionatului; 9.11 e prea departe", sorted(mo))
k = mo[mt[0]["id"]]
assert abs(sum(k["p"]) - 1) < 1e-9 and k["o"] == [1.8, 3.6, 4.5] and abs(k["m"] - od.overround([[1.8, 3.6, 4.5]])[0]) < 1e-12 and k["src"] == "Bet365"
assert np.allclose(k["p"], od.devig([[1.8, 3.6, 4.5]], "power")[0]) and k["ou"] == [1.7, 2.1] and 0 < k["po"] < 1
assert mo[mt[1]["id"]]["ou"] is None and mo[mt[1]["id"]]["po"] is None
assert od.match_odds(mt, None) == {} and od.match_odds(mt, T.iloc[0:0]) == {}
print("OK\n")

print("=" * 70)
print("5) jurnalul de cote: doar înainte de meci, append-only")
print("=" * 70)
with tempfile.TemporaryDirectory() as td:
    lp = Path(td) / "h" / "odds_log.csv"
    ms = [dict(id="2026-11-10|LEAGUE_ENG|ENG:a|ENG:b", date="2026-11-10", t="20:00", res=None, mkt=dict(o=[2.0, 3.4, 3.8], ou=[1.9, 1.95])),
          dict(id="2026-11-03|LEAGUE_ENG|ENG:c|ENG:d", date="2026-11-03", t="15:00", res=None, mkt=dict(o=[1.5, 4.0, 7.0], ou=None)),              # a început (azi, 15:00)
          dict(id="2026-10-30|LEAGUE_ENG|ENG:e|ENG:f", date="2026-10-30", t="15:00", res=dict(hg=1, ag=0), mkt=dict(o=[2.2, 3.3, 3.3], ou=None)),  # deja jucat
          dict(id="2026-11-12|LEAGUE_ENG|ENG:g|ENG:h", date="2026-11-12", t="20:00", res=None)]                                                   # fără cote
    now = pd.Timestamp("2026-11-03 14:00")         # 15:00 − 3h de siguranță = 12:00 < 14:00: meciul de la 15:00 e «prea târziu»
    r1 = od.update_odds_log(lp, ms, now)
    assert r1 == dict(new=1, unchanged=0, too_late=1), r1
    L1 = od.load_odds_log(lp)
    assert list(L1["mid"]) == [ms[0]["id"]] and L1.iloc[0]["oh"] == 2.0 and L1.iloc[0]["o_over"] == 1.9
    r2 = od.update_odds_log(lp, ms, now + pd.Timedelta(hours=1))
    assert r2["new"] == 0 and r2["unchanged"] == 1 and len(od.load_odds_log(lp)) == 1, "aceleași cote: niciun rând nou"
    ms[0]["mkt"] = dict(o=[2.1, 3.3, 3.6], ou=[1.9, 1.95])
    r3 = od.update_odds_log(lp, ms, now + pd.Timedelta(hours=2))
    L3 = od.load_odds_log(lp)
    assert r3["new"] == 1 and len(L3) == 2 and list(L3["oh"]) == [2.0, 2.1], "cota schimbată: rând nou, cel vechi rămâne"
    assert lp.read_text(encoding="utf-8").count("mid,made_at") == 1, "antetul o singură dată"
    assert od.load_odds_log(Path(td) / "nu_exista.csv").empty
    ms[1]["mkt"]["ou"] = None
    od.update_odds_log(lp, [dict(ms[0], mkt=dict(o=[2.1, 3.3, 3.6], ou=None))], now + pd.Timedelta(hours=3))
    L4 = od.load_odds_log(lp)
    assert len(L4) == 3 and np.isnan(L4.iloc[-1]["o_over"]), "Peste/Sub dispărut din sursă: rând nou cu NaN, nu valoarea veche"
    # cotele de la The Odds API merg în fișierul-soră (nu în depozitul public); jurnalul le citește pe amândouă
    cup = dict(id="2026-12-09|CL|x|y", date="2026-12-09", t="21:00", res=None, mkt=dict(o=[2.0, 3.4, 3.8], ou=[1.9, 1.95], src="The Odds API, mediana a 5 case"))
    cup1 = dict(id="2026-12-09|CL|z|w", date="2026-12-09", t="21:00", res=None, mkt=dict(o=[2.2, 3.4, 3.4], ou=None, src="The Odds API, 1 casă · acum 3 h"))
    bet = dict(id="2026-12-09|LEAGUE_ENG|ENG:p|ENG:q", date="2026-12-09", t="20:00", res=None, mkt=dict(o=[2.5, 3.2, 2.9], ou=None, src="Bet365"))
    main_before = lp.read_text(encoding="utf-8")
    rr = od.update_odds_log(lp, [cup, cup1, bet], now + pd.Timedelta(hours=4))
    assert rr["new"] == 3, rr
    api_p = od.api_log_path(lp)
    assert api_p.name == "odds_log_api.csv" and api_p.parent == lp.parent and api_p.exists()
    main_txt, api_txt = lp.read_text(encoding="utf-8"), api_p.read_text(encoding="utf-8")
    assert "CL" not in main_txt and "ENG:p" in main_txt and main_txt.startswith(main_before), "depozitul public: doar Bet365, fișierul vechi doar prelungit"
    assert "ENG:p" not in api_txt and api_txt.count("CL|") == 2 and api_txt.count("mid,made_at") == 1
    L5 = od.load_odds_log(lp)
    assert len(L5) == 6 and set(L5["mid"]) >= {cup["id"], cup1["id"], bet["id"]}, "încărcarea citește ambele fișiere"
    rr2 = od.update_odds_log(lp, [cup, cup1, bet], now + pd.Timedelta(hours=5))
    assert rr2["new"] == 0 and rr2["unchanged"] == 3, rr2          # aceleași cote: nimic nou, nici în fișierul-soră
    cup["mkt"]["o"] = [1.9, 3.5, 4.0]
    rr3 = od.update_odds_log(lp, [cup], now + pd.Timedelta(hours=6))
    assert rr3["new"] == 1 and api_p.read_text(encoding="utf-8").count("CL|") == 3 and lp.read_text(encoding="utf-8") == main_txt
print("OK\n")

print("=" * 70)
print("6) metrici verificate de mână, amestec, alegerea ponderii")
print("=" * 70)
Pm = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])
y = np.array([0, 2])
L = ob.losses_1x2(Pm, y)
assert np.allclose(L["ll"], [-np.log(0.5), -np.log(0.2)])
assert np.allclose(L["brier"], [0.5 ** 2 + 0.3 ** 2 + 0.2 ** 2, 0.5 ** 2 + 0.3 ** 2 + 0.8 ** 2]), L["brier"]
assert np.allclose(L["rps"], [0.5 * ((0.5 - 1) ** 2 + (0.8 - 1) ** 2), 0.5 * (0.5 ** 2 + 0.8 ** 2)]), L["rps"]      # 0.145 și 0.445
assert np.allclose(L["hit"], [1.0, 0.0])
perfect = ob.losses_1x2(np.array([[1.0, 0.0, 0.0]]), np.array([0]))
assert perfect["rps"][0] < 1e-9 and perfect["brier"][0] < 1e-9
# RPS ține cont de ordine: prezici 1 și iese X e mai puțin rău decât prezici 1 și iese 2
close = ob.losses_1x2(np.array([[0.8, 0.1, 0.1]]), np.array([1]))["rps"][0]
far = ob.losses_1x2(np.array([[0.8, 0.1, 0.1]]), np.array([2]))["rps"][0]
assert close < far, (close, far)
b = ob.losses_binary(np.array([0.8, 0.3]), np.array([1.0, 0.0]))
assert np.allclose(b["ll"], [-np.log(0.8), -np.log(0.7)]) and np.allclose(b["brier"], [0.04, 0.09]) and np.allclose(b["hit"], [1, 1])
pm, pk = np.array([[0.6, 0.3, 0.1]]), np.array([[0.4, 0.3, 0.3]])
assert np.allclose(ob.pool_1x2(pm, pk, 1.0), pm) and np.allclose(ob.pool_1x2(pm, pk, 0.0), pk)
mid = ob.pool_1x2(pm, pk, 0.5)
geo = np.sqrt(pm * pk)
assert np.allclose(mid, geo / geo.sum()) and abs(mid.sum() - 1) < 1e-12
assert np.allclose(ob.pool_binary(np.array([0.7]), np.array([0.2]), 1.0), 0.7) and np.allclose(ob.pool_binary(np.array([0.7]), np.array([0.2]), 0.0), 0.2)
assert 0.2 < ob.pool_binary(np.array([0.7]), np.array([0.2]), 0.5)[0] < 0.7
rng = np.random.default_rng(0)
n = 6000
true = rng.dirichlet([4, 3, 3], size=n)
noisy = np.clip(true + rng.normal(0, 0.12, true.shape), 0.02, None)
noisy /= noisy.sum(axis=1, keepdims=True)
yt = np.array([rng.choice(3, p=p) for p in true])
assert ob.choose_weight(noisy, true, yt) <= 0.25, "piața = adevărul, modelul zgomotos: ponderea modelului mică"
assert ob.choose_weight(true, noisy, yt) >= 0.75, "modelul = adevărul, piața zgomotoasă: ponderea modelului mare"
d = np.array([0.05] * 200 + [0.04] * 200)
lo, hi = ob.boot_ci(d)
assert lo > 0.03 and hi < 0.06 and ob.boot_ci(np.array([])) [0] != ob.boot_ci(np.array([]))[0], "n=0 -> NaN"
print("OK\n")

print("=" * 70)
print("7) model vs piață pe un set sintetic cap-coadă + ROI de mână")
print("=" * 70)


def make_frame(n_per_season=450, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    seasons = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22"]
    for si, season in enumerate(seasons):
        for i in range(n_per_season):
            true = rng.dirichlet([5, 3, 4])
            y = rng.choice(3, p=true)
            hg, ag = [(2, 0), (1, 1), (0, 2)][y]
            mkt = true * np.exp(rng.normal(0, 0.05, 3))
            mkt /= mkt.sum()
            mod = true * np.exp(rng.normal(0, 0.35, 3))
            mod /= mod.sum()
            o = 1.0 / (mkt * 1.05)
            rows.append(dict(Date=pd.Timestamp("2017-08-01") + pd.Timedelta(days=365 * si + i % 300), Season=season, Competition="LEAGUE_ENG", HomeId=f"ENG:h{si}-{i}", AwayId=f"ENG:a{si}-{i}",
                             FTHG=hg + (i % 2) * 1, FTAG=ag + (i % 2) * 1 if y != 0 else ag, pH=mod[0], pD=mod[1], pA=mod[2], pO25=float(np.clip(0.5 + rng.normal(0, 0.12), 0.05, 0.95)),
                             oh=o[0], od=o[1], oa=o[2], mo=float(np.clip(0.5 + rng.normal(0, 0.05), 0.2, 0.8))))
    return pd.DataFrame(rows)


F = make_frame()
# FTHG/FTAG construite ca să păstreze rezultatul y (cu golurile în plus doar când nu schimbă rezultatul): verific
assert (ob.outcome_index(F["FTHG"], F["FTAG"]) >= 0).all()
one = ob.compare_1x2(F, "2019-20")
assert "error" not in one and one["n_test"] == 900 and one["n_select"] == 1350, {k: one.get(k) for k in ("error", "n_test", "n_select")}
assert one["devig"] in ("proportional", "power") and one["blend_weight_model"] <= 0.5, "modelul e mai zgomotos decât piața: pondere mică"
assert one["delta_model_minus_market"]["ll"]["ci"][0] > 0, "model mai slab: intervalul diferenței de log-loss e peste zero"
assert one["delta_model_minus_market"]["hit"]["mean"] <= 0.02
assert one["metrics"]["blend"]["ll"] <= one["metrics"]["model"]["ll"] + 1e-9, "amestecul (ales pe vechi) nu e mai rău decât modelul singur"
assert set(one["seasons_test"]) == {"2020-21", "2021-22"} and 0 < one["margin_mean"] < 0.1
small = ob.compare_1x2(F[F["Season"] > "2019-20"], "2019-20")
assert "error" in small and "minim 300" in small["error"], "prea puține meciuri: eroare, nu verdict"
# ROI de mână: 400 de meciuri, aceleași cote 2.0 / 3.5 / 4.0; 160 gazdă, 140 egal, 100 oaspete
n = 400
res = [(1, 0)] * 160 + [(1, 1)] * 140 + [(0, 1)] * 100
G = pd.DataFrame(dict(Season="2020-21", Competition="LEAGUE_ENG", HomeId=[f"h{i}" for i in range(n)], AwayId=[f"a{i}" for i in range(n)],
                      FTHG=[r[0] for r in res], FTAG=[r[1] for r in res], oh=2.0, od=3.5, oa=4.0, pH=0.55, pD=0.25, pA=0.20))
roi = ob.roi_rules(G, "2019-20", "proportional", None)
assert roi["n_matches"] == 400 and roi["favorit_piata"]["n_bets"] == 400
assert abs(roi["favorit_piata"]["roi"] - (160 * 1.0 - 240) / 400) < 1e-4 and abs(roi["favorit_piata"]["hit"] - 0.4) < 1e-4, roi["favorit_piata"]       # −0,20
assert abs(roi["favorit_model"]["roi"] - (160 * 1.0 - 240) / 400) < 1e-4, "modelul și piața au același favorit (gazda)"
assert roi["valoare_5"]["n_bets"] == 400 and abs(roi["valoare_5"]["roi"] + 0.2) < 1e-4, "0,55 × 2,0 = 1,10 ≥ 1,05 și p ≥ 35%: pariu pe gazdă în toate; rezultat −0,20"
assert roi["valoare_5"]["ci"][0] < -0.2 < roi["valoare_5"]["ci"][1]
G2 = G.assign(pH=0.40, pD=0.30, pA=0.30)
roi2 = ob.roi_rules(G2, "2019-20", "proportional", None)
assert roi2["valoare_5"]["n_bets"] == 0 and roi2["valoare_5"]["roi"] is None, "0,40 × 2,0 = 0,8 < 1,05; 0,30 < 35%: niciun pariu, niciun ROI inventat"
G3 = G.assign(pH=0.20, pD=0.25, pA=0.55)
assert abs(ob.roi_rules(G3, "2019-20")["favorit_model"]["roi"] - (100 * 3.0 - 300) / 400) < 1e-4, "favoritul modelului = oaspete (cota 4,0): 100 câștiguri × 3 − 300 = 0"
assert "error" in ob.roi_rules(G.iloc[:100], "2019-20")
# run() cap-coadă: tabel de cote în formatul loader-ului, legat prin id + dată
oddsT = F[["Date", "Competition", "HomeId", "AwayId", "oh", "od", "oa"]].copy()
oddsT["o_over"] = np.nan
oddsT["o_under"] = np.nan
oddsT["mo"] = F["mo"]
frame_in = F.drop(columns=["oh", "od", "oa", "mo"])
out = ob.run(frame_in, oddsT, "2019-20")
assert out["coverage"]["with_odds"] == len(F) and out["coverage"]["share"] == 1.0 and out["x12"]["n_test"] == 900
assert "error" not in out["over25"] and out["roi"]["n_matches"] == 900
part = ob.run(frame_in, oddsT.iloc[:-100], "2019-20")
assert part["coverage"]["with_odds"] == len(F) - 100 and part["coverage"]["share"] < 1.0, "meciurile fără cote sunt numărate, nu aruncate pe tăcute"
cr = ob.compare_rows(np.array([[0.5, 0.3, 0.2]] * 40), np.array([[0.6, 0.25, 0.15]] * 40), np.array([0, 1, 2, 0] * 10))
assert cr["n"] == 40 and cr["d_ll"]["ci"] is not None and set(cr["model"]) == {"ll", "brier", "rps", "hit"}
assert ob.compare_rows(np.array([[0.5, 0.3, 0.2]] * 5), np.array([[0.6, 0.25, 0.15]] * 5), np.array([0, 0, 0, 0, 0]))["d_ll"]["ci"] is None, "sub 30 de meciuri: fără interval"
assert ob.compare_rows(np.zeros((0, 3)), np.zeros((0, 3)), np.array([]))["n"] == 0
print("OK — model zgomotos față de piață: interval peste zero, pondere mică; ROI-urile de mână se potrivesc; meciurile fără cote sunt raportate.\n")

print("=" * 70)
print("8) forward_vs_market, trim_benchmark / load_benchmark")
print("=" * 70)
ev = pd.DataFrame(dict(mid=["m1", "m2", "m3", "m4"], kind=["forward", "forward", "forward", "retro"], done=[True, True, False, True], res=["H", "A", "", "D"],
                       r_h=[0.5, 0.4, 0.3, 0.3], r_d=[0.3, 0.3, 0.3, 0.4], r_a=[0.2, 0.3, 0.4, 0.3],            # r_* = modelul BRUT (cu el se compară piața)
                       p_h=[0.8, 0.1, 0.3, 0.3], p_d=[0.1, 0.1, 0.3, 0.4], p_a=[0.1, 0.8, 0.4, 0.3]))             # p_* = ce s-a afișat (aici deliberat diferit: nu trebuie folosit)
log = pd.DataFrame(dict(mid=["m1", "m1", "m2", "m3", "m4"], made_at=["2026-11-01T10:00", "2026-11-02T10:00", "2026-11-02T10:00", "2026-11-02T10:00", "2026-11-02T10:00"],
                        oh=[2.2, 2.0, 2.5, 2.0, 2.0], od=[3.4, 3.4, 3.2, 3.4, 3.4], oa=[3.6, 3.8, 2.9, 3.8, 3.8], o_over=np.nan, o_under=np.nan))
fv = ob.forward_vs_market(ev, log, "proportional")
assert fv["n"] == 2, "doar real (forward), cu rezultat și cu cote: m1 și m2 (m3 nejucat, m4 e reconstituit)"
Pk = od.devig([[2.0, 3.4, 3.8], [2.5, 3.2, 2.9]], "proportional")      # ultimul rând al lui m1, singurul al lui m2
want_mkt = np.mean([-np.log(Pk[0, 0]), -np.log(Pk[1, 2])])
want_mod = np.mean([-np.log(0.5), -np.log(0.3)])
assert abs(fv["market"]["ll"] - want_mkt) < 1e-4 and abs(fv["model"]["ll"] - want_mod) < 1e-4, (fv, want_mkt, want_mod)
assert ob.forward_vs_market(ev, log.iloc[0:0])["n"] == 0 and ob.forward_vs_market(ev.iloc[0:0], log)["n"] == 0
assert ob.forward_vs_market(ev, log.assign(mid="zzz"))["n"] == 0
shipped = Path(ob.__file__).resolve().parent / "odds_benchmark.json"
if shipped.exists():
    tb = ob.load_benchmark()
    assert tb and tb["n_test"] > 1000 and tb["d_ll"]["ci"][0] > 0 and tb["roi"]["valoare_5"]["roi"] is not None and tb["seasons"][0] < tb["seasons"][1], tb
    assert tb["devig"] in ("proportional", "power") and "model" in tb and "market" in tb
    big = json.loads(json.dumps(tb))
    assert len(json.dumps(tb)) < 12000, "în pagină intră doar agregate"                              # inclusiv tabelul «gap» (8.17)
    assert tb["gap"] is None or not any(k in json.dumps(tb["gap"]) for k in ("HomeId", "AwayId", "Date")), "gap: doar agregate, fără meciuri"
assert ob.load_benchmark(Path("/nu/exista.json")) is None
with tempfile.TemporaryDirectory() as td:
    bad = Path(td) / "b.json"
    bad.write_text("{nu e json", encoding="utf-8")
    assert ob.load_benchmark(bad) is None
    bad.write_text(json.dumps({"x12": {"error": "prea puține"}}), encoding="utf-8")
    assert ob.load_benchmark(bad) is None, "etalon cu eroare -> None, nu cifre inventate"
    good = Path(td) / "g.json"
    good.write_text(json.dumps(out, default=float), encoding="utf-8")
    tg = ob.load_benchmark(good)
    assert tg and tg["n_test"] == 900 and tg["ou"] and tg["roi"]["favorit_piata"]["n_bets"] == 900
print("OK\n")
print("TOATE TESTELE de cote AU TRECUT.")
