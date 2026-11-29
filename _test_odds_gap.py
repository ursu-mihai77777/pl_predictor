"""
Test odds_gap.py (date sintetice, fără rețea):
  * `bucket_index`: marginile intervalelor (a, b];
  * piață perfectă + model zgomotos: modelul nu are cum să câștige: coeficientul diferenței b2 < 0 (IC sub zero), ROI-ul intervalului «model ≥ 10 p.p. peste piață» < 0 cu IC sub zero,
    pariurile pe favoriți foarte probabili pierd aprox. marja;
  * model bun + piață zgomotoasă: testul DETECTEAZĂ avantajul (b2 > 0 cu IC peste zero, ROI pozitiv la diferență mare) -> testul n-are cum să dea mereu «fără avantaj»;
  * structura: 7 intervale în ambele perioade, celule cu < 30 cazuri = None, totul serializabil JSON, aceleași rezultate la două rulări (seed fix);
  * `odds_benchmark.run` include `gap`, `trim_benchmark` îl păstrează; prea puține meciuri -> eroare clară, nu cifre.
"""
import json
import logging

import numpy as np
import pandas as pd

import odds_benchmark as ob
import odds_data as od
import odds_gap as og

logging.disable(logging.CRITICAL)
og.BOOT, og.BOOT_REG = 400, 80

# --- margini ---
assert og.bucket_index(-0.10) == 0 and og.bucket_index(-0.1001) == 0 and og.bucket_index(-0.0999) == 1
assert og.bucket_index(-0.02) == 2 and og.bucket_index(-0.0199) == 3 and og.bucket_index(0.0) == 3 and og.bucket_index(0.02) == 3
assert og.bucket_index(0.0201) == 4 and og.bucket_index(0.05) == 4 and og.bucket_index(0.0501) == 5 and og.bucket_index(0.10) == 5 and og.bucket_index(0.1001) == 6
assert og.bucket_index(-0.99) == 0 and og.bucket_index(0.99) == 6
print("bucket_index ok")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_consistent(truth: str, n: int = 6000, seed: int = 3, margin: float = 0.06, noise: float = 0.45):
    """truth='market': rezultatele ies după piață; modelul = piață + zgomot. truth='model': rezultatele ies după model; piața = model + zgomot.
    Scorul e ales ca să fie consistent cu rezultatul 1X2 și cu Peste/Sub 2.5."""
    rng = np.random.default_rng(seed)
    base = softmax(rng.normal(0, 0.9, (n, 3)) + np.array([0.3, -0.1, -0.2]))
    other = softmax(np.log(base) + rng.normal(0, noise, (n, 3)))
    true_p, mk_p, md_p = (base, base, other) if truth == "market" else (base, other, base)
    y = np.array([rng.choice(3, p=p) for p in true_p])
    odds = np.maximum(1.0 / (mk_p * (1 + margin)), 1.02)                              # cota minimă reală ~1.01
    q = 1 / (1 + np.exp(-rng.normal(0, 0.5, n)))                                     # probabilitatea reală de Peste 2.5
    qn = 1 / (1 + np.exp(-(np.log(q / (1 - q)) + rng.normal(0, noise, n))))          # varianta zgomotoasă
    p_model_o, p_mkt_o = (qn, q) if truth == "market" else (q, qn)
    over = rng.random(n) < q
    hg, ag = np.zeros(n, int), np.zeros(n, int)
    for i, (yi, o) in enumerate(zip(y, over)):
        if yi == 0:
            hg[i], ag[i] = (3, 1) if o else (1, 0)
        elif yi == 1:
            hg[i], ag[i] = (2, 2) if o else (1, 1)
        else:
            hg[i], ag[i] = (1, 3) if o else (0, 1)
    seasons = np.array([f"{2013 + i % 10}-{14 + i % 10}" for i in range(n)])
    df = pd.DataFrame(dict(Season=seasons, Competition="LEAGUE_X", FTHG=hg, FTAG=ag, pH=md_p[:, 0], pD=md_p[:, 1], pA=md_p[:, 2],
                           oh=odds[:, 0], od=odds[:, 1], oa=odds[:, 2], pO25=p_model_o, mo=p_mkt_o,
                           o_over=np.maximum(1 / (p_mkt_o * (1 + margin / 2)), 1.02), o_under=np.maximum(1 / ((1 - p_mkt_o) * (1 + margin / 2)), 1.02)))
    return df, y


for truth in ("market", "model"):
    df, y = make_consistent(truth)
    assert np.where(df.FTHG > df.FTAG, 0, np.where(df.FTHG == df.FTAG, 1, 2)).tolist() == y.tolist()
    G = og.gap_analysis(df, "2019-20", "proportional")
    assert "error" not in G, G
    json.dumps(G)                                                                    # serializabil
    assert G["x12"]["select"].__len__() == 7 and G["x12"]["verdict"].__len__() == 7 and len(G["labels"]) == 7
    for per in ("select", "verdict"):
        tot = sum(c["n"] for c in G["x12"][per] if c)
        assert tot <= 3 * (G["n_select"] if per == "select" else G["n_test"]) and tot > 0.9 * 3 * (G["n_select"] if per == "select" else G["n_test"])
        for c in G["x12"][per]:
            if c:
                assert c["n"] >= og.MIN_CELL and c["ci"][0] <= c["roi"] <= c["ci"][1]
    assert og.gap_analysis(df, "2019-20", "proportional") == G, "două rulări, rezultate diferite"
    top, reg = G["x12"]["verdict"][6], G["reg"]["verdict"]
    if truth == "market":
        assert reg["b2"] < 0 and reg["ci2"][1] < 0.05, reg                           # când diferă, piața are dreptate
        assert top and top["roi"] < 0 and top["ci"][1] < 0, top                      # «modelul mult peste piață» pierde
        sure = G["rules"]["sigur_piata_70"]["verdict"]
        assert sure and -0.12 < sure["roi"] < 0.03, sure                             # favoriții foarte probabili: ~ marja
        assert abs(G["adjusted"]["d_ll"]["mean"]) < 0.01
    else:
        assert reg["b2"] > 0.5 and reg["ci2"][0] > 0, reg                            # modelul chiar știe ceva în plus
        assert top and top["roi"] > 0 and top["ci"][0] > 0, top                      # și testul îl vede: ROI pozitiv la diferență mare
    print(f"truth={truth}: b2={reg['b2']} {reg['ci2']}  top-gap ROI={top['roi']} {top['ci']}  ok")

# O/U
G = og.gap_analysis(make_consistent("market")[0], "2019-20", "power")
assert G["ou"] and set(G["ou"]) >= {"over_0", "over_3", "over_6", "under_0", "under_3", "under_6", "reg"}
assert G["ou"]["reg"]["verdict"]["b2"] < 0.2
print("Peste/Sub ok")

# prea puține meciuri
small = make_consistent("market", n=200)[0]
assert "error" in og.gap_analysis(small, "2019-20", "power")
# celule mici = None, nu cifre
tiny = make_consistent("market", n=1200)[0]
Gt = og.gap_analysis(tiny, "2019-20", "power")
assert all((c is None) or c["n"] >= og.MIN_CELL for c in Gt["x12"]["verdict"] + Gt["x12"]["select"])

# integrare în benchmark: run -> gap; trim păstrează gap
frame = make_consistent("market", n=3000)[0].drop(columns=["oh", "od", "oa", "o_over", "o_under", "mo"])
frame["Date"] = pd.to_datetime("2015-01-01") + pd.to_timedelta(np.arange(len(frame)), unit="D")
frame["HomeId"] = [f"X:h{i}" for i in range(len(frame))]; frame["AwayId"] = [f"X:a{i}" for i in range(len(frame))]
src = make_consistent("market", n=3000)[0]
odds = pd.DataFrame(dict(Date=frame["Date"], HomeId=frame["HomeId"], AwayId=frame["AwayId"], Competition="LEAGUE_X", oh=src.oh, od=src.od, oa=src.oa, o_over=src.o_over, o_under=src.o_under, mo=src.mo, margin=0.06, mh=0.4, md=0.3, ma=0.3))
old_boot = ob.BOOT
ob.BOOT = 300
try:
    res = ob.run(frame, odds, "2019-20")
finally:
    ob.BOOT = old_boot
assert "gap" in res and "error" not in res["gap"], res.get("gap")
t = ob.trim_benchmark(dict(res, odds_source=None))
assert t and t["gap"] and t["gap"]["method"] == res["x12"]["devig"] and len(t["gap"]["labels"]) == 7
assert ob.trim_benchmark(dict(res, gap={"error": "x"}, odds_source=None))["gap"] is None
print("integrare benchmark ok")

# fișierul livrat
real = ob.load_benchmark()
assert real and real["gap"] and real["gap"]["n_test"] == real["n_test"] and real["gap"]["method"] == real["devig"]
assert len(real["gap"]["x12"]["verdict"]) == 7 and real["gap"]["reg"]["verdict"]["b2"] is not None
print("odds_benchmark.json livrat: gap prezent (n_test =", real["gap"]["n_test"], ")")
print("TOATE TESTELE odds_gap AU TRECUT")
