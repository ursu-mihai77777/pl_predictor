"""
Test pentru simulate.py (Monte Carlo pe clasamente). Dovedește că MECANISMUL e corect, nu că previziunea e bună (asta nu e validat istoric):
  1. calendarul: faza de ligă UEFA completă / incompletă (echipe, meciuri, perechi repetate, acasă-deplasare), campionat tur-retur complet / incomplet;
  2. cazuri calculabile de mână (un singur meci rămas; 2 meciuri; fără meciuri rămase = clasament determinist după puncte, golaveraj, goluri marcate);
  3. ENUMERARE EXACTĂ pe un exemplu mic (4 echipe, 3 meciuri rămase, matrice 3×3 -> 729 de rezultate posibile, cu egalitățile împărțite egal, ca sorțul din simulare):
     simularea trebuie să fie în ±4 erori standard de valoarea exactă pentru fiecare echipă și fiecare loc;
  4. invarianți: fiecare echipă are probabilitățile locurilor însumate la 1, fiecare loc e ocupat de exact o echipă (coloane = 1), puncte așteptate = cele analitice;
  5. rezumate: top 8 + baraj + eliminat = 1; titlu însumat pe echipe = 1, primele 4 = 4, retrogradare = numărul de locuri;
  6. reproductibilitate (aceeași sămânță = același rezultat) și mărime reală (campionat de 20 de echipe, 330 de meciuri rămase, 20 000 de repetări) în timp rezonabil.
"""
import itertools
import time

import numpy as np

import simulate as sm

TOL = 4.0


def check(p_hat, p, n, what):
    se = max(np.sqrt(max(p * (1 - p), 1e-12) / n), 1e-9)
    assert abs(p_hat - p) <= TOL * se + 1e-9, f"{what}: simulat {p_hat:.5f} vs exact {p:.5f} (se {se:.5f})"


print("1. verificarea calendarului")
teams36 = [f"T{i:02d}" for i in range(36)]
# o fază de ligă UEFA corectă: 8 etape «rotite» (fiecare echipă joacă acasă/deplasare alternativ, nicio pereche de două ori)
# construcție simplă și sigură: circulant (i joacă acasă cu i+1..i+4 și în deplasare cu i-1..i-4) -> 4 acasă + 4 deplasare, perechi distincte
fx = [(teams36[i], teams36[(i + d) % 36]) for i in range(36) for d in (1, 2, 3, 4)]
assert len(fx) == 144 and len({frozenset(x) for x in fx}) == 144
fmt = sm.FORMATS["EL"]
assert sm.check_schedule(teams36, [], fx, fmt) == []
assert sm.check_schedule(teams36, [(h, a, 1, 0) for h, a in fx[:50]], fx[50:], fmt) == []                  # jucate + rămase = tot calendarul
assert any("meciuri în calendar" in p for p in sm.check_schedule(teams36, [], fx[:-2], fmt))
assert any("de două ori" in p for p in sm.check_schedule(teams36, [], fx[:-1] + [(fx[0][1], fx[0][0])], fmt))
assert any("echipe în date" in p for p in sm.check_schedule(teams36[:-1], [], fx, fmt))
bad = fx[:-1] + [(fx[-1][1], fx[-1][0])]                                                                      # o gazdă schimbată cu oaspetele: 5 acasă pentru unii
assert any("meciuri acasă" in p or "în deplasare" in p for p in sm.check_schedule(teams36, [], bad, fmt))
assert any("necunoscute" in p for p in sm.check_schedule(teams36, [], fx[:-1] + [("X", "T01")], fmt))
assert sm.check_schedule(teams36, [], fx[:108], sm.FORMATS["ECL"]) != []                                      # ECL are 108, nu 144 (și 3+3 pe echipă)
t20 = [f"C{i}" for i in range(20)]
full = [(h, a) for h in t20 for a in t20 if h != a]
assert sm.check_schedule(t20, [], full, sm.FORMATS["LEAGUE_ENG"]) == []
assert sm.check_schedule(t20, [(h, a, 0, 0) for h, a in full[:100]], full[100:], sm.FORMATS["LEAGUE_ENG"]) == []
assert any("tur-retur complet" in p for p in sm.check_schedule(t20, [], full[:-1], sm.FORMATS["LEAGUE_ENG"]))
assert any("tur-retur complet" in p for p in sm.check_schedule(t20, [], full[:-1] + [full[0]], sm.FORMATS["LEAGUE_ENG"]))
print("   ok")

print("2. cazuri calculabile de mână")
def mat(cells, K=3):
    m = np.zeros((K, K))
    for (i, j), p in cells.items():
        m[i, j] = p
    return m
# două echipe, la egalitate perfectă (0 puncte), un singur meci: A–B 1-0 cu 0,6; 0-1 cu 0,4 -> A câștigă «titlul» cu exact 0,6
N = 40000
r = sm.simulate_table(["A", "B"], [], [("A", "B")], [mat({(1, 0): 0.6, (0, 1): 0.4})], n_sims=N, seed=1)
check(r["pos"][0, 0], 0.6, N, "P(A pe 1)"); check(r["pos"][1, 0], 0.4, N, "P(B pe 1)")
assert np.allclose(r["pts_mean"], [1.8, 1.2], atol=0.03), r["pts_mean"]
assert list(r["pts_q"][0]) == [0, 3, 3] and list(r["pts_q"][1]) == [0, 0, 3], r["pts_q"]
# fără meciuri rămase: clasament determinist: puncte > golaveraj > goluri marcate
played = [("A", "B", 2, 1), ("C", "D", 3, 2), ("B", "C", 0, 0), ("A", "D", 0, 0)]
r = sm.simulate_table(["A", "B", "C", "D"], played, [], [], n_sims=50, seed=0)
# A: 4 p, gd 1, gf 2; C: 4 p, gd 1, gf 3; B: 1 p; D: 1 p, gd -1, gf 2; B gd -1, gf 1 -> C, A, D, B
order = [r["teams"][int(np.argmax(r["pos"][:, k]))] for k in range(4)]
assert order == ["C", "A", "D", "B"], order
assert (r["pos"].max(axis=1) == 1.0).all() and r["left"].sum() == 0 and list(r["now"]["gp"]) == [2, 2, 2, 2]
print("   ok")

print("3. enumerare exactă (4 echipe, 3 meciuri rămase, matrice 3×3 -> 729 rezultate)")
rng = np.random.default_rng(7)
teams = ["A", "B", "C", "D"]
played = [("A", "B", 1, 0), ("C", "D", 1, 1), ("B", "C", 2, 2), ("D", "A", 0, 1)]
fixtures = [("A", "C"), ("B", "D"), ("C", "B")]
mats = []
for _ in fixtures:
    m = rng.random((3, 3)) ** 2
    mats.append(m / m.sum())
# starea de acum
base = {t: [0, 0, 0] for t in teams}
def add(state, h, a, gh, ga):
    state[h][0] += 3 * (gh > ga) + (gh == ga); state[a][0] += 3 * (ga > gh) + (gh == ga)
    state[h][1] += gh - ga; state[a][1] += ga - gh; state[h][2] += gh; state[a][2] += ga
for h, a, gh, ga in played:
    add(base, h, a, gh, ga)
exact = np.zeros((4, 4))
for cells in itertools.product(range(9), repeat=3):
    pr = 1.0
    st = {t: list(v) for t, v in base.items()}
    for k, c in enumerate(cells):
        gh, ga = divmod(c, 3)
        pr *= mats[k][gh, ga]
        add(st, *fixtures[k], gh, ga)
    # grupăm echipele cu (puncte, golaveraj, goluri) identice: împart locurile egal (sorț uniform)
    keyed = sorted(teams, key=lambda t: tuple(-x for x in st[t]))
    i = 0
    while i < 4:
        j = i
        while j + 1 < 4 and st[keyed[j + 1]] == st[keyed[i]]:
            j += 1
        g = j - i + 1
        for t in keyed[i:j + 1]:
            for pos in range(i, j + 1):
                exact[teams.index(t), pos] += pr / g
        i = j + 1
assert abs(exact.sum() - 4) < 1e-9
N = 200000
r = sm.simulate_table(teams, played, fixtures, mats, n_sims=N, seed=3)
for t in range(4):
    for k in range(4):
        check(r["pos"][t, k], exact[t, k], N, f"echipa {teams[t]} locul {k + 1}")
print("   ok — 16 probabilități (4 echipe × 4 locuri) în ±4 erori standard de valoarea exactă")

print("4. invarianți și puncte așteptate")
assert np.allclose(r["pos"].sum(axis=1), 1.0) and np.allclose(r["pos"].sum(axis=0), 1.0), "fiecare loc e ocupat de exact o echipă"
xp = np.array([base[t][0] for t in teams], float)
for k, (h, a) in enumerate(fixtures):
    m = mats[k]
    ii, jj = np.indices((3, 3))
    xp[teams.index(h)] += (m * (3 * (ii > jj) + (ii == jj))).sum()
    xp[teams.index(a)] += (m * (3 * (jj > ii) + (ii == jj))).sum()
assert np.allclose(r["pts_mean"], xp, atol=0.02), (r["pts_mean"], xp)
assert np.allclose(r["exp_pos"], (r["pos"] * np.arange(1, 5)).sum(axis=1))
assert list(r["left"]) == [1, 2, 2, 1] and r["n_sims"] == N
try:
    sm.simulate_table(["A", "B"], [], [("A", "B")], [np.array([[0.5, np.nan], [0.1, 0.4]])], n_sims=10)
    raise SystemExit("matrice cu NaN acceptată")
except ValueError:
    pass
try:
    sm.simulate_table(["A", "B"], [], [("A", "B")], [], n_sims=10)
    raise SystemExit("meci rămas fără matrice acceptat")
except ValueError:
    pass
print("   ok")

print("5. rezumate pentru pagină")
rows = sm.summarize(r, sm.FORMATS["LEAGUE_ENG"] | dict(top=1, rel=1, relpo=0), {"A": "Alfa"})
assert abs(sum(x["title"] for x in rows) - 1) < 1e-9 and abs(sum(x["rel"] for x in rows) - 1) < 1e-9 and abs(sum(x["top"] for x in rows) - 1) < 1e-9
assert all(x["relpo"] is None for x in rows) and rows[0]["xpos"] <= rows[-1]["xpos"] and any(x["name"] == "Alfa" for x in rows)
assert all(sum(x["pos"]) in range(998, 1003) for x in rows), [sum(x["pos"]) for x in rows]
# 36 de echipe: top 8 + baraj + eliminat = 1; sume pe competiție = 8, 16, 12
rng = np.random.default_rng(1)
fx36 = [(teams36[i], teams36[(i + d) % 36]) for i in range(36) for d in (1, 2, 3, 4)]
ms = []
for _ in fx36:
    m = rng.random((9, 9)) * np.exp(-0.5 * (np.add.outer(np.arange(9), np.arange(9)))); ms.append(m / m.sum())
t0 = time.time()
r36 = sm.simulate_table(teams36, [], fx36, ms, n_sims=5000, seed=5)
rows36 = sm.summarize(r36, sm.FORMATS["EL"])
assert all(abs(x["top8"] + x["po"] + x["out"] - 1) < 1e-9 for x in rows36)
assert abs(sum(x["top8"] for x in rows36) - 8) < 1e-9 and abs(sum(x["po"] for x in rows36) - 16) < 1e-9 and abs(sum(x["out"] for x in rows36) - 12) < 1e-9
rowsG = sm.summarize(sm.simulate_table(t20[:18], [], [(h, a) for h in t20[:18] for a in t20[:18] if h != a][:0], [], n_sims=10), sm.FORMATS["LEAGUE_GER"])
assert len(rowsG) == 18 and all(x["relpo"] is not None for x in rowsG) and sum(x["rel"] for x in rowsG) == 2 and sum(x["relpo"] for x in rowsG) == 1
print("   ok")

print("6. reproductibilitate și mărime reală")
a = sm.simulate_table(teams, played, fixtures, mats, n_sims=3000, seed=11)
b = sm.simulate_table(teams, played, fixtures, mats, n_sims=3000, seed=11)
c = sm.simulate_table(teams, played, fixtures, mats, n_sims=3000, seed=12)
assert np.array_equal(a["pos"], b["pos"]) and not np.array_equal(a["pos"], c["pos"])
# chunk-ul nu schimbă rezultatul distribuțional (alt ordin de numere aleatoare, dar aceeași lege): diferență în ±4 se
d = sm.simulate_table(teams, played, fixtures, mats, n_sims=3000, seed=11, chunk=700)
assert np.abs(a["pos"] - d["pos"]).max() < 0.08
# campionat realist: 20 de echipe, 330 de meciuri rămase, forță diferită (Poisson), 20 000 de repetări
from scipy.stats import poisson
strength = np.linspace(1.8, 0.7, 20)
fixt, mm = [], []
for i, h in enumerate(t20):
    for j, a_ in enumerate(t20):
        if i == j:
            continue
        lh, la = 1.35 * strength[i] / strength[j] ** 0.5 * 0.9, 1.1 * strength[j] / strength[i] ** 0.5 * 0.9
        m = np.outer(poisson.pmf(np.arange(9), lh), poisson.pmf(np.arange(9), la)); fixt.append((h, a_)); mm.append(m / m.sum())
t0 = time.time()
big = sm.simulate_table(t20, [], fixt[:330], mm[:330], n_sims=20000, seed=2026)
dt = time.time() - t0
rb = sm.summarize(big, sm.FORMATS["LEAGUE_ENG"])
assert rb[0]["id"] == "C0" and rb[-1]["id"] == "C19" and rb[0]["title"] > 0.3 and rb[-1]["rel"] > 0.3, (rb[0], rb[-1])
assert dt < 90, dt
print(f"   ok — 20 echipe × 330 meciuri × 20 000 repetări în {dt:.1f} s; favorita: titlu {rb[0]['title']:.0%}, ultima: retrogradare {rb[-1]['rel']:.0%}")

print("\nTOATE TESTELE simulate AU TRECUT")
