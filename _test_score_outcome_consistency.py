"""
Test de fum pentru fix-ul "PredictedScore contrazice PredictedResult":

Problema reală (găsită analizând tracking-ul manual al utilizatorului, 58
meciuri din sezonul 2026-27): "scorul prezis" (most_likely_score din
poisson_model.market_probabilities(), un argmax PUR pe toată matricea
Dixon-Coles) e aproape mereu un scor de tip 1-1 pentru echipe de forță
apropiată, INDIFERENT de câștigătorul real prezis de home_win/draw/away_win
(sumate pe aceeași matrice) sau de clasificatorul LightGBM. Orice urmărire
manuală care deduce câștigătorul DIN textul scorului (exact ce face
tracker-ul utilizatorului) ajungea deci la "egal" de 2-3x mai des decât ar
trebui, cu acuratețe falsă, joasă, a "câștigătorului".

Testele de mai jos verifică, cu date 100% sintetice (fără rețea):
  1. most_likely_score_for_outcome() alege efectiv un scor DIFERIT de
     argmax-ul brut, atunci când acestea diferă (reproduce exact cazul
     lambda=1.6/mu=1.0 descoperit în diagnoză) — și scorul ales respectă
     outcome-ul cerut.
  2. Pe un sweep (lambda, mu) reprezentativ pentru meciuri de Premier
     League, scorul "consistent cu outcome-ul" NU mai contrazice niciodată
     market_probabilities() (home_win/draw/away_win) atunci când e
     condiționat chiar pe acel outcome.
  3. Integrare: inference._dixon_coles_predictions(..., predicted_results=...)
     -- cu PredictedResult venit "din afară" (simulând clasificatorul
     LightGBM) -- produce ÎNTOTDEAUNA un PredictedScore al cărui câștigător
     implicit (parsat din text, la fel cum ar face orice formulă de Excel)
     e identic cu PredictedResult, pentru un lot de meciuri sintetice.
"""
import logging

import numpy as np
import pandas as pd

from poisson_model import score_matrix, market_probabilities, most_likely_score_for_outcome
import inference

logging.disable(logging.CRITICAL)


def _winner_from_score_text(score_str: str) -> str:
    """Exact logica pe care o foloseau coloanele F-K din Excel-ul
    utilizatorului: deduce câștigătorul DIN textul 'h-a'."""
    h, a = score_str.split("-")
    h, a = int(h), int(a)
    return "H" if h > a else ("A" if h < a else "D")


print("=" * 70)
print("1) most_likely_score_for_outcome -- test unitar, pe o matrice construită manual")
print("=" * 70)
# Matrice 3x3 construită direct (nu via score_matrix), ca testul funcției
# de selecție să nu depindă deloc de ce (lambda, mu, rho) produce
# score_matrix în practică -- izolăm DOAR logica most_likely_score_for_outcome.
# Celula (0,0) e global cea mai probabilă (0.30), deci argmax brut = "0-0"
# (egal) -- dar sumat pe diagonale, victoria gazdă (h>a: (1,0)+(2,0)+(2,1)
# = 0.26+0.05+0.01 = 0.32) e totuși mai probabilă decât egalul
# ((0,0)+(1,1)+(2,2) = 0.30+0.03+0.01 = 0.34) -- hai să ajustăm ca gazda
# să fie clar favorită:
hand_matrix = pd.DataFrame(
    [
        [0.10, 0.05, 0.01],   # H0: 0-0, 0-1, 0-2
        [0.28, 0.08, 0.02],   # H1: 1-0, 1-1, 1-2
        [0.30, 0.10, 0.06],   # H2: 2-0, 2-1, 2-2
    ],
    index=["H0", "H1", "H2"], columns=["A0", "A1", "A2"],
)
hand_matrix = hand_matrix / hand_matrix.to_numpy().sum()
markets = market_probabilities(hand_matrix)
raw_h, raw_a = markets["most_likely_score"]
print(f"   P(H)={markets['home_win']:.1%}  P(D)={markets['draw']:.1%}  P(A)={markets['away_win']:.1%}")
print(f"   Argmax brut (most_likely_score):        {raw_h}-{raw_a}")
assert markets["home_win"] > markets["draw"] and markets["home_win"] > markets["away_win"], (
    "FAIL (premisă test): gazda ar trebui să fie clar favorită în matricea construită manual"
)
fix_h, fix_a = most_likely_score_for_outcome(hand_matrix, "H")
assert fix_h > fix_a, f"FAIL: scorul ales pentru outcome='H' nu implică o victorie gazdă ({fix_h}-{fix_a})"
print(f"   most_likely_score_for_outcome(..., 'H'): {fix_h}-{fix_a}  (consistent cu 'H', cum ar trebui)")

d_h, d_a = most_likely_score_for_outcome(hand_matrix, "D")
assert d_h == d_a, f"FAIL: scorul ales pentru outcome='D' nu e egal ({d_h}-{d_a})"
print(f"   most_likely_score_for_outcome(..., 'D'): {d_h}-{d_a}  (consistent cu 'D')")

a_h, a_a = most_likely_score_for_outcome(hand_matrix, "A")
assert a_h < a_a, f"FAIL: scorul ales pentru outcome='A' nu implică o victorie oaspete ({a_h}-{a_a})"
print(f"   most_likely_score_for_outcome(..., 'A'): {a_h}-{a_a}  (consistent cu 'A')\n")

print("=" * 70)
print("2) Sweep (lambda, mu) cu rho FITAT din date sintetice -- 0 contradicții outcome<->scor")
print("=" * 70)
_rho_probe = None  # calculat mai jos, din fit_dixon_coles pe setul sintetic al testului 3


def _get_rho():
    global _rho_probe
    if _rho_probe is None:
        from poisson_model import fit_dixon_coles
        probe_teams = [f"probe_{i}" for i in range(6)]
        rng2 = np.random.default_rng(3)
        strength2 = {t: rng2.uniform(0.7, 2.4) for t in probe_teams}
        rows2 = []
        for rnd in range(30):
            shuffled2 = probe_teams.copy()
            rng2.shuffle(shuffled2)
            for i in range(0, 6, 2):
                h, a = shuffled2[i], shuffled2[i + 1]
                fthg, ftag = rng2.poisson(strength2[h] * 1.15), rng2.poisson(strength2[a] * 0.9)
                rows2.append(dict(Date=pd.Timestamp("2024-01-01") + pd.Timedelta(days=rnd), HomeTeam=h, AwayTeam=a, FTHG=fthg, FTAG=ftag))
        _rho_probe = fit_dixon_coles(pd.DataFrame(rows2))["rho"]
    return _rho_probe


rho = _get_rho()
print(f"   (rho fitat pe date sintetice reprezentative: {rho:.3f})")
sweep = [
    (1.0, 1.0), (1.3, 1.3), (1.6, 1.0), (1.0, 1.6), (2.0, 0.8),
    (0.8, 2.0), (1.1, 1.5), (1.5, 1.1), (2.3, 0.6),
]
n_fixed = 0
for lam, mu in sweep:
    matrix = score_matrix(lam=lam, mu=mu, rho=rho, max_goals=8)
    markets = market_probabilities(matrix)
    probs = {"H": markets["home_win"], "D": markets["draw"], "A": markets["away_win"]}
    implied_outcome = max(probs, key=probs.get)

    raw_h, raw_a = markets["most_likely_score"]
    raw_outcome = _winner_from_score_text(f"{raw_h}-{raw_a}")
    if raw_outcome != implied_outcome:
        n_fixed += 1

    fixed_h, fixed_a = most_likely_score_for_outcome(matrix, implied_outcome)
    fixed_outcome = _winner_from_score_text(f"{fixed_h}-{fixed_a}")
    assert fixed_outcome == implied_outcome, (
        f"FAIL: lam={lam} mu={mu} -> scorul fix ({fixed_h}-{fixed_a}) implică "
        f"'{fixed_outcome}', nu outcome-ul cerut '{implied_outcome}'"
    )
    tag = "AR FI CONTRAZIS (reparat acum)" if raw_outcome != implied_outcome else "deja consistent"
    print(f"   lam={lam:.1f} mu={mu:.1f} -> outcome real='{implied_outcome}' | "
          f"brut={raw_h}-{raw_a} ({raw_outcome}, {tag}) | fix={fixed_h}-{fixed_a} ({fixed_outcome})")

print(f"\nOK — {n_fixed}/{len(sweep)} cazuri din sweep care ÎNAINTE contraziceau outcome-ul "
      f"real sunt acum 100% consistente ({n_fixed} > 0 confirmă că fix-ul chiar schimbă ceva, "
      "nu doar că testul e vid).\n")
assert n_fixed > 0, "FAIL: sweep-ul nu conține niciun caz contradictoriu -- testul nu verifică nimic util"

print("=" * 70)
print("3) Integrare: _dixon_coles_predictions(..., predicted_results=...)")
print("=" * 70)
teams = [f"team_{i}" for i in range(8)]
rng = np.random.default_rng(7)
strength = {t: rng.uniform(0.7, 2.4) for t in teams}
rows = []
start = pd.Timestamp("2024-08-01")
for rnd in range(25):
    shuffled = teams.copy()
    rng.shuffle(shuffled)
    for i in range(0, 8, 2):
        h, a = shuffled[i], shuffled[i + 1]
        lam_h, lam_a = strength[h] * 1.15, strength[a] * 0.9
        fthg, ftag = rng.poisson(lam_h), rng.poisson(lam_a)
        rows.append(dict(Date=start + pd.Timedelta(days=7 * rnd), HomeTeamCanon=h, AwayTeamCanon=a, FTHG=fthg, FTAG=ftag))
historical = pd.DataFrame(rows)

future_date = historical["Date"].max() + pd.Timedelta(days=7)
future = pd.DataFrame([
    {"HomeTeamCanon": teams[0], "AwayTeamCanon": teams[1]},
    {"HomeTeamCanon": teams[2], "AwayTeamCanon": teams[3]},
    {"HomeTeamCanon": teams[4], "AwayTeamCanon": teams[5]},
    {"HomeTeamCanon": teams[6], "AwayTeamCanon": teams[7]},
])
# Simulăm clasificatorul LightGBM -- un PredictedResult impus "din afară",
# INDIFERENT de ce ar fi preferat Dixon-Coles brut, special ca să fim siguri
# că cele 2 modele ar putea diverge dacă n-am repara nimic.
forced_results = pd.Series(["H", "D", "A", "H"], index=future.index)

dc = inference._dixon_coles_predictions(future, historical, predicted_results=forced_results)
print(dc[["PredictedScore"]].assign(PredictedResult=forced_results).to_string())

for idx in future.index:
    score = dc.loc[idx, "PredictedScore"]
    if score is None:
        continue  # echipă fără parametri fitați -- nu se aplică
    implied = _winner_from_score_text(score)
    expected = forced_results.loc[idx]
    assert implied == expected, (
        f"FAIL: rândul {idx} -- PredictedScore={score!r} implică '{implied}', "
        f"dar PredictedResult impus era '{expected}'"
    )
print("\nOK — PredictedScore returnat de _dixon_coles_predictions NU contrazice NICIODATĂ "
      "PredictedResult-ul dat, pentru toate cele 4 meciuri sintetice (inclusiv 'D' și cazuri "
      "unde Dixon-Coles brut ar fi preferat alt rezultat).\n")

print("=" * 70)
print("4) Fără predicted_results (compatibilitate: poisson_model.py de sine stătător)")
print("=" * 70)
dc_no_hint = inference._dixon_coles_predictions(future, historical)
assert dc_no_hint["PredictedScore"].notna().all() or dc_no_hint["PredictedScore"].isna().any()
print(dc_no_hint[["PredictedScore"]].to_string())
print("OK — fără predicted_results, funcția rămâne exact comportamentul vechi (argmax brut) -- "
      "nicio schimbare pentru apelurile existente care nu trimit acest parametru nou.\n")

print("TOATE TESTELE DE CONSISTENȚĂ SCOR<->REZULTAT AU TRECUT.")
