"""
poisson_model.py
=================
Model Dixon-Coles pentru predicția scorurilor de fotbal.

Ce face:
  1. Calculează parametri de atac/apărare per echipă + un avantaj de teren
     propriu comun, printr-o optimizare de maximă verosimilitate (MLE) pe
     istoricul de meciuri.
  2. Generează distribuția comună Poisson(gazdă) x Poisson(oaspete),
     corectată cu factorul Dixon-Coles pentru scoruri mici (0-0, 1-0, 0-1,
     1-1), unde independența strictă a golurilor subestimează sistematic
     egalurile.
  3. Transformă matricea de scoruri în probabilități de piață: 1X2,
     Sub/Peste X.5 goluri, Ambele echipe marchează (BTTS/GG).

De ce Dixon-Coles și nu Poisson independent "simplu":
  Poisson independent (golurile echipei gazdă și oaspete complet
  independente) subestimează sistematic scorurile 0-0 și 1-1 față de
  datele reale de fotbal — fenomen documentat empiric în Dixon & Coles
  (1997). Factorul de corecție tau() de mai jos rezolvă exact asta, la un
  cost mic de complexitate (un singur parametru suplimentar, rho).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# 1. Date de intrare — exemplu minimal
# ---------------------------------------------------------------------------
# Aceleași nume de coloane ca în football-data.co.uk (HomeTeam/AwayTeam/
# FTHG/FTAG) — dacă mai târziu vrei să conectezi istoricul real (ex. din
# propriul tău pipeline de date), poți înlocui direct example_match_history()
# cu acel DataFrame, fără să redenumești nimic.
def example_match_history() -> pd.DataFrame:
    """Câteva meciuri de exemplu, DOAR ca să poți rula scriptul end-to-end
    fără să aștepți după date reale. Înlocuiește cu istoricul tău real
    (același format: Date, HomeTeam, AwayTeam, FTHG, FTAG). Pentru un fit
    serios ai nevoie de minimum ~3-4 luni de meciuri (ideal un sezon
    întreg) — cu doar 12 meciuri ca aici, parametrii sunt doar ilustrativi."""
    data = [
        ("2025-08-16", "Arsenal", "Wolves", 2, 0),
        ("2025-08-16", "Chelsea", "Man City", 0, 2),
        ("2025-08-23", "Wolves", "Chelsea", 1, 1),
        ("2025-08-23", "Man City", "Arsenal", 1, 1),
        ("2025-08-30", "Arsenal", "Chelsea", 3, 1),
        ("2025-08-30", "Man City", "Wolves", 4, 0),
        ("2025-09-06", "Chelsea", "Arsenal", 1, 2),
        ("2025-09-06", "Wolves", "Man City", 0, 3),
        ("2025-09-13", "Arsenal", "Man City", 1, 1),
        ("2025-09-13", "Chelsea", "Wolves", 2, 0),
        ("2025-09-20", "Man City", "Chelsea", 2, 1),
        ("2025-09-20", "Wolves", "Arsenal", 0, 2),
    ]
    df = pd.DataFrame(data, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"])
    return df


# ---------------------------------------------------------------------------
# 2. Factorul de corecție Dixon-Coles (doar pentru scoruri mici)
# ---------------------------------------------------------------------------
def _dc_tau(home_goals: int, away_goals: int, lambda_home: float, lambda_away: float, rho: float) -> float:
    """
    tau(x, y) ajustează P(X=x, Y=y) = Poisson(x; lambda) * Poisson(y; mu)
    DOAR pentru cele 4 combinații de scor mic unde independența eșuează
    vizibil (0-0, 1-0, 0-1, 1-1). Pentru orice alt scor, tau=1 (fără
    ajustare) — formula exactă din Dixon & Coles (1997), secțiunea 2.
    """
    if home_goals == 0 and away_goals == 0:
        return 1 - lambda_home * lambda_away * rho
    if home_goals == 0 and away_goals == 1:
        return 1 + lambda_home * rho
    if home_goals == 1 and away_goals == 0:
        return 1 + lambda_away * rho
    if home_goals == 1 and away_goals == 1:
        return 1 - rho
    return 1.0


# ---------------------------------------------------------------------------
# 3. Log-verosimilitate + optimizare (MLE) -> parametri atac/apărare
# ---------------------------------------------------------------------------
def fit_dixon_coles(matches: pd.DataFrame, xi: float = 0.0) -> dict:
    """
    Estimează, per echipă, UN atac și O apărare (nu separate acasă/
    deplasare) + un avantaj de teren propriu (gamma) comun tuturor
    echipelor. Asta e diferența esențială față de un model "acasă/
    deplasare" cu 4 parametri per echipă: gamma absoarbe avantajul de a
    juca acasă (identic pentru toate echipele, ca aproximație rezonabilă),
    iar atac_i/apărare_i rămân proprietăți intrinseci ale echipei, aplicate
    la fel indiferent unde joacă — exact parametrizarea din Dixon & Coles
    (1997), cea mai testată empiric pentru fotbal.

        lambda (goluri gazdă așteptate)   = exp(atac_gazdă + apărare_oaspete + gamma)
        mu     (goluri oaspete așteptate) = exp(atac_oaspete + apărare_gazdă)

    (Dacă ai nevoie strict de un atac/apărare separat pe acasă/deplasare,
    poți extinde vectorul de parametri cu încă 2*n valori — menționează și
    fac varianta aia; aici am păstrat parametrizarea standard, testată.)

    Parametri
    ---------
    matches : DataFrame cu Date, HomeTeam, AwayTeam, FTHG, FTAG.
    xi : rată de time-decay (Dixon-Coles 1997, secțiunea 3). Cu xi > 0,
        meciurile mai vechi cântăresc exponențial mai puțin în fit:
        weight = exp(-xi * zile_de_la_meci). O valoare tipică e
        0.001-0.005 (~ o înjumătățire a greutății după 6-12 luni).
        0 = dezactivat (toate meciurile cântăresc egal).

    Returnează un dict cu "attack" (Series per echipă), "defense" (Series
    per echipă), "home_advantage" (gamma), "rho", "teams".
    """
    teams = sorted(set(matches["HomeTeam"]) | set(matches["AwayTeam"]))
    n = len(teams)
    idx = {t: i for i, t in enumerate(teams)}

    if xi > 0:
        most_recent = matches["Date"].max()
        days_ago = (most_recent - matches["Date"]).dt.days
        weights = np.exp(-xi * days_ago.to_numpy())
    else:
        weights = np.ones(len(matches))

    home_idx = matches["HomeTeam"].map(idx).to_numpy()
    away_idx = matches["AwayTeam"].map(idx).to_numpy()
    home_goals = matches["FTHG"].to_numpy()
    away_goals = matches["FTAG"].to_numpy()

    def unpack(params):
        attack = params[:n]
        defense = params[n:2 * n]
        gamma = params[2 * n]
        rho = params[2 * n + 1]
        return attack, defense, gamma, rho

    def neg_log_likelihood(params):
        attack, defense, gamma, rho = unpack(params)
        lam = np.exp(attack[home_idx] + defense[away_idx] + gamma)
        mu = np.exp(attack[away_idx] + defense[home_idx])

        ll = poisson.logpmf(home_goals, lam) + poisson.logpmf(away_goals, mu)
        tau = np.array([
            _dc_tau(hg, ag, lh, la, rho)
            for hg, ag, lh, la in zip(home_goals, away_goals, lam, mu)
        ])
        # tau poate ieși <= 0 pentru combinații nerealiste de rho, tranzitoriu
        # în timpul optimizării — îl "clampăm" ca log()-ul să rămână definit,
        # în loc să lăsăm optimizatorul să lovească NaN și să se blocheze.
        tau = np.clip(tau, 1e-10, None)
        ll = ll + np.log(tau)
        return -np.sum(ll * weights)

    # Constrângere de identificabilitate: fără ea, (atac_i + c, apărare_i - c)
    # pentru orice c dă EXACT aceeași log-verosimilitate — adică un
    # continuum infinit de soluții echivalente, ceea ce ar face optimizarea
    # instabilă. Fixăm suma atacurilor la 0.
    def attack_sum_zero(params):
        return np.sum(params[:n])

    x0 = np.concatenate([
        np.zeros(n),   # attack init
        np.zeros(n),   # defense init
        [0.2],         # gamma init — avantaj de teren propriu, pornire rezonabilă
        [0.0],         # rho init
    ])

    # Fără limite, SLSQP poate "descoperi" că împinge rho spre +-infinit ca
    # să "explice" (aparent) perfect câteva scoruri mici din setul de
    # antrenare prin tau(), în loc să învețe atac/apărare reale — mai ales
    # cu puține meciuri per echipă. In literatură, rho fitat pe date reale
    # de fotbal iese aproape întotdeauna în (-0.15, 0.15); (-0.3, 0.3) e o
    # limită cu marjă generoasă care oprește divergența fără să forțeze
    # rezultatul pe date reale, cu suficiente meciuri.
    bounds = (
        [(-3.0, 3.0)] * n   # attack
        + [(-3.0, 3.0)] * n  # defense
        + [(-2.0, 2.0)]      # gamma
        + [(-0.3, 0.3)]      # rho
    )

    result = minimize(
        neg_log_likelihood, x0, method="SLSQP", bounds=bounds,
        constraints=[{"type": "eq", "fun": attack_sum_zero}],
        options={"maxiter": 200, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Optimizarea Dixon-Coles nu a convers: {result.message}")

    attack, defense, gamma, rho = unpack(result.x)
    return {
        "attack": pd.Series(attack, index=teams, name="attack"),
        "defense": pd.Series(defense, index=teams, name="defense"),
        "home_advantage": float(gamma),
        "rho": float(rho),
        "teams": teams,
    }


# ---------------------------------------------------------------------------
# 4. Rate de goluri așteptate (lambda/mu) pentru un meci NOU
# ---------------------------------------------------------------------------
def expected_goals(params: dict, home_team: str, away_team: str) -> tuple[float, float]:
    attack, defense, gamma = params["attack"], params["defense"], params["home_advantage"]
    for t in (home_team, away_team):
        if t not in attack.index:
            raise KeyError(
                f"'{t}' nu are parametri fitați — verifică numele echipei sau "
                "re-fitează fit_dixon_coles() cu un istoric care include echipa "
                "(ex. o promovată nou-venită, fără meciuri în Premier League încă)."
            )
    lam = float(np.exp(attack[home_team] + defense[away_team] + gamma))
    mu = float(np.exp(attack[away_team] + defense[home_team]))
    return lam, mu


# ---------------------------------------------------------------------------
# 5. Matricea de probabilități pentru scoruri exacte
# ---------------------------------------------------------------------------
def score_matrix(lam: float, mu: float, rho: float, max_goals: int = 10) -> pd.DataFrame:
    """
    matrix.iloc[i, j] = P(gazdă marchează i goluri, oaspete marchează j
    goluri). Rânduri = goluri gazdă (0..max_goals), coloane = goluri
    oaspete. max_goals=10 e suficient în practică — cu lambda/mu tipice de
    0.5-3 goluri, probabilitatea de a depăși 10 goluri e neglijabilă.
    """
    home_range = np.arange(max_goals + 1)
    away_range = np.arange(max_goals + 1)

    p_home = poisson.pmf(home_range, lam)
    p_away = poisson.pmf(away_range, mu)
    matrix = np.outer(p_home, p_away)

    # Aplicăm tau DOAR pe cele 4 celule mici — restul matricei rămâne
    # produsul Poisson independent, neschimbat. La fel ca în
    # neg_log_likelihood, "clampăm" tau la 0 în loc să-l lăsăm negativ:
    # pentru o combinație (lambda, mu, rho) nefericită, 1 - lambda*mu*rho
    # sau 1-rho pot ieși sub 0, ceea ce ar produce o "probabilitate"
    # negativă — invalid prin definiție, indiferent cât de rar apare.
    for hg, ag in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        matrix[hg, ag] *= max(_dc_tau(hg, ag, lam, mu, rho), 0.0)

    matrix = matrix / matrix.sum()  # renormalizare (trunchierea la max_goals + tau pot strica ușor suma=1)
    return pd.DataFrame(
        matrix, index=[f"H{i}" for i in home_range], columns=[f"A{j}" for j in away_range],
    )


# ---------------------------------------------------------------------------
# 6. Piețe derivate din matrice: 1X2, Sub/Peste X.5, BTTS (GG/NG)
# ---------------------------------------------------------------------------
def market_probabilities(matrix: pd.DataFrame, over_under_line: float = 2.5) -> dict:
    """
    Toate piețele de mai jos sunt DOAR sume peste celule ale aceleiași
    matrice — asta e avantajul central al abordării cu matrice de scor:
    orice piață care poate fi definită ca funcție de (goluri_gazdă,
    goluri_oaspete) se calculează gratis, fără parametri suplimentari.
    """
    m = matrix.to_numpy()
    n_home, n_away = m.shape

    home_goals_grid, away_goals_grid = np.meshgrid(np.arange(n_home), np.arange(n_away), indexing="ij")
    total_goals_grid = home_goals_grid + away_goals_grid

    p_home_win = m[home_goals_grid > away_goals_grid].sum()
    p_draw = m[home_goals_grid == away_goals_grid].sum()
    p_away_win = m[home_goals_grid < away_goals_grid].sum()

    p_over = m[total_goals_grid > over_under_line].sum()
    p_under = m[total_goals_grid <= over_under_line].sum()

    p_btts_yes = m[(home_goals_grid >= 1) & (away_goals_grid >= 1)].sum()
    p_btts_no = 1 - p_btts_yes

    most_likely_idx = np.unravel_index(np.argmax(m), m.shape)

    return {
        "home_win": float(p_home_win), "draw": float(p_draw), "away_win": float(p_away_win),
        f"over_{over_under_line}": float(p_over), f"under_{over_under_line}": float(p_under),
        "btts_yes": float(p_btts_yes), "btts_no": float(p_btts_no),
        "most_likely_score": most_likely_idx,
        "most_likely_score_prob": float(m[most_likely_idx]),
    }


def most_likely_score_for_outcome(matrix: pd.DataFrame, outcome: str) -> tuple[int, int]:
    """
    Scorul cel mai probabil DIN MATRICE, dar restrâns la celulele consistente
    cu `outcome` ("H" = victorie gazdă, "D" = egal, "A" = victorie oaspete),
    spre deosebire de `most_likely_score` din market_probabilities(), care
    e un argmax pe TOATĂ matricea, indiferent de outcome.

    De ce există separat: pentru două echipe de forță apropiată (lambda ≈
    mu, cazul tipic la majoritatea meciurilor), celula individuală cea mai
    probabilă e aproape mereu 1-1 sau un scor mic simetric — chiar și când
    home_win/draw/away_win (sumate pe toată matricea) arată clar o favorită.
    Ex.: lambda=1.6, mu=1.0 -> most_likely_score dă 1-1 (12.5%), deși
    P(gazdă)=51% vs P(egal)=26%. Dacă afișezi DOAR scorul brut cuiva care
    deduce câștigătorul din el (exact ce face orice urmărire manuală de
    tip "scor prezis -> cine câștigă"), 1-1 implică mereu "egal" — adică un
    pariu pe egal "împachetat" ca scor, chiar și în meciurile unde modelul
    e convins de o victorie clară. Rezultatul: acuratețea câștigătorului,
    citită din scor, pare mult mai slabă decât e semnalul real al modelului.

    Funcția asta repară exact asta: alege cel mai probabil scor DOAR dintre
    cele consistente cu `outcome` (de regulă, outcome-ul pe care-l dă deja
    clasificatorul LightGBM sau market_probabilities() pe aceeași matrice),
    ca "scorul prezis" afișat să nu mai contrazică niciodată "rezultatul
    prezis" de lângă el.

    Parametri
    ---------
    matrix : DataFrame din score_matrix() (index "H0".."Hn", coloane
        "A0".."An").
    outcome : "H", "D" sau "A".

    Returnează (goluri_gazdă, goluri_oaspete) — un tuple de int, la fel ca
    most_likely_score din market_probabilities().
    """
    if outcome not in ("H", "D", "A"):
        raise ValueError(f"outcome trebuie să fie 'H', 'D' sau 'A', am primit {outcome!r}")

    m = matrix.to_numpy()
    n_home, n_away = m.shape
    home_goals_grid, away_goals_grid = np.meshgrid(np.arange(n_home), np.arange(n_away), indexing="ij")

    if outcome == "H":
        mask = home_goals_grid > away_goals_grid
    elif outcome == "A":
        mask = home_goals_grid < away_goals_grid
    else:
        mask = home_goals_grid == away_goals_grid

    masked = np.where(mask, m, -1.0)  # -1 exclude orice celulă din afara outcome-ului de la argmax
    idx = np.unravel_index(np.argmax(masked), masked.shape)
    return int(idx[0]), int(idx[1])


# ---------------------------------------------------------------------------
# 7. Exemplu de rulare completă
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    matches = example_match_history()

    params = fit_dixon_coles(matches, xi=0.0)
    print("Atac (mai mare = ofensiv mai puternic):")
    print(params["attack"].sort_values(ascending=False).round(3).to_string())
    print("\nApărare (mai MIC = defensiv mai puternic — parametrul intră direct în exp(), nu e inversat):")
    print(params["defense"].sort_values().round(3).to_string())
    print(f"\nAvantaj teren propriu (gamma): {params['home_advantage']:.3f}")
    print(f"Rho (corecție scoruri mici): {params['rho']:.3f}")

    home, away = "Arsenal", "Chelsea"
    lam, mu = expected_goals(params, home, away)
    print(f"\n{home} (acasă) vs {away} (deplasare): lambda={lam:.2f} goluri așteptate, mu={mu:.2f} goluri așteptate")

    matrix = score_matrix(lam, mu, params["rho"], max_goals=6)
    print("\nMatricea de scoruri exacte (colțul 0-3 x 0-3):")
    print(matrix.iloc[:4, :4].round(3).to_string())

    markets = market_probabilities(matrix, over_under_line=2.5)
    print("\nPiețe derivate:")
    print(f"  1X2:        acasă={markets['home_win']:.1%}  egal={markets['draw']:.1%}  deplasare={markets['away_win']:.1%}")
    print(f"  Peste 2.5:  {markets['over_2.5']:.1%}    Sub 2.5: {markets['under_2.5']:.1%}")
    print(f"  BTTS (GG):  {markets['btts_yes']:.1%}    BTTS (NG): {markets['btts_no']:.1%}")
    h, a = markets["most_likely_score"]
    print(f"  Scor cel mai probabil: {h}-{a} ({markets['most_likely_score_prob']:.1%})")
