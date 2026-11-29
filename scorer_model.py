"""
scorer_model.py
================
Extensie a poisson_model.py pentru piața Marcator Oricând (Anytime
Goalscorer): combină rata istorică de gol per jucător cu golurile așteptate
ale ECHIPEI în meciul curent (din poisson_model.fit_dixon_coles /
expected_goals) ca să estimeze probabilitatea individuală de a marca.

Model:
    goluri_jucător ~ Poisson(lambda_jucător), cu

    lambda_jucător = rată_istorică_per_90 * factor_ajustare_echipă * (minute_așteptate / 90)

    factor_ajustare_echipă = lambda_echipă_meciul_curent / lambda_echipă_mediu_istoric

Adică: păstrăm rata proprie de finalizare a jucătorului (câte goluri dă el,
per 90 de minute, istoric), dar o SCALĂM în funcție de cât de periculos e
proiectat să fie atacul echipei în ACEST meci specific (din Dixon-Coles)
față de media lui istorică — împotriva unei apărări slabe, factorul crește;
împotriva uneia puternice, scade.

De ce Poisson și la nivel de jucător: aceeași presupunere ca la nivel de
echipă (goluri independente, rată constantă) — o aproximare rezonabilă
pentru un singur meci, deși în realitate rata unui jucător variază cu forma
recentă/poziția tactică/cine execută penalty-urile. Dacă ai datele, cea mai
simplă îmbunătățire e să calculezi `goals_per_90` doar pe ultimele N meciuri
(formă recentă) în loc de tot istoricul — vezi nota din player_goals_per_90().
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import poisson

from poisson_model import expected_goals


# ---------------------------------------------------------------------------
# 1. Date de intrare — exemplu minimal (istoric goluri/minute per jucător)
# ---------------------------------------------------------------------------
def example_player_log() -> pd.DataFrame:
    """Un rând per (jucător, meci) în care a fost folosit măcar 1 minut.
    Înlocuiește cu istoricul tău real — 5 coloane sunt tot ce ai nevoie:
    Player, Team, Goals, Assists (în acel meci), Minutes (jucate în acel meci)."""
    data = [
        # Arsenal
        ("Saka", "Arsenal", 1, 0, 90), ("Saka", "Arsenal", 0, 1, 90), ("Saka", "Arsenal", 1, 0, 75),
        ("Saka", "Arsenal", 0, 1, 90), ("Saka", "Arsenal", 1, 0, 90), ("Saka", "Arsenal", 0, 0, 60),
        ("Havertz", "Arsenal", 1, 0, 90), ("Havertz", "Arsenal", 1, 1, 80), ("Havertz", "Arsenal", 0, 0, 90),
        ("Havertz", "Arsenal", 0, 1, 90), ("Havertz", "Arsenal", 1, 0, 90), ("Havertz", "Arsenal", 0, 0, 70),
        # Chelsea
        ("Jackson", "Chelsea", 1, 0, 90), ("Jackson", "Chelsea", 0, 1, 90), ("Jackson", "Chelsea", 1, 0, 90),
        ("Jackson", "Chelsea", 0, 0, 45), ("Jackson", "Chelsea", 0, 1, 90), ("Jackson", "Chelsea", 1, 0, 90),
        ("Palmer", "Chelsea", 1, 0, 90), ("Palmer", "Chelsea", 1, 1, 90), ("Palmer", "Chelsea", 0, 1, 90),
        ("Palmer", "Chelsea", 1, 0, 90), ("Palmer", "Chelsea", 0, 1, 90), ("Palmer", "Chelsea", 1, 0, 85),
    ]
    return pd.DataFrame(data, columns=["Player", "Team", "Goals", "Assists", "Minutes"])


# ---------------------------------------------------------------------------
# 2. Rata istorică de gol per 90 de minute, per jucător
# ---------------------------------------------------------------------------
def player_goals_per_90(player_log: pd.DataFrame, min_minutes: int = 180) -> pd.DataFrame:
    """
    Rata brută = goluri_totale / (minute_totale / 90).

    `min_minutes` e un prag minim de minute jucate istoric sub care rata nu
    e de încredere (eșantion prea mic — un jucător cu 1 gol în 20 de minute
    "arată" ca 4.5 goluri/90, ceea ce e absurd) — sub prag, funcția
    întoarce NaN în loc să dea o rată înșelător de mare.

    Pentru formă RECENTĂ (mai relevantă decât tot istoricul) în loc de
    medie pe toată cariera: filtrează `player_log` la ultimele N meciuri
    ale fiecărui jucător înainte să apelezi funcția asta — restul codului
    rămâne identic.
    """
    agg = player_log.groupby(["Player", "Team"], as_index=False).agg(
        total_goals=("Goals", "sum"), total_minutes=("Minutes", "sum"),
    )
    agg["goals_per_90"] = np.where(
        agg["total_minutes"] >= min_minutes,
        agg["total_goals"] / (agg["total_minutes"] / 90),
        np.nan,
    )
    return agg


# ---------------------------------------------------------------------------
# 3. Lambda mediu istoric al echipei (pentru factorul de ajustare)
# ---------------------------------------------------------------------------
def team_avg_lambda(matches: pd.DataFrame) -> pd.Series:
    """
    Media golurilor marcate per meci, per echipă (acasă + deplasare
    combinate) — din ACELAȘI `matches` folosit la poisson_model.fit_dixon_coles(),
    ca să nu ai nevoie de o a doua sursă de adevăr doar pentru asta.
    """
    home_goals = matches.groupby("HomeTeam")["FTHG"].agg(["sum", "count"])
    away_goals = matches.groupby("AwayTeam")["FTAG"].agg(["sum", "count"])
    combined = home_goals.add(away_goals, fill_value=0)
    combined.columns = ["total_goals", "total_matches"]
    return combined["total_goals"] / combined["total_matches"]


# ---------------------------------------------------------------------------
# 4. Probabilitatea de marcator oricând, per jucător
# ---------------------------------------------------------------------------
def anytime_scorer_probability(
    player: str,
    team: str,
    opponent: str,
    is_home: bool,
    dc_params: dict,
    player_rates: pd.DataFrame,
    team_avg_lambdas: pd.Series,
    expected_minutes: float = 90.0,
) -> dict:
    """
    Parametri
    ---------
    dc_params : dict întors de poisson_model.fit_dixon_coles().
    player_rates : DataFrame întors de player_goals_per_90().
    team_avg_lambdas : Series întors de team_avg_lambda().
    expected_minutes : cât se așteaptă să joace jucătorul ÎN ACEST meci
        (90 = titular cert și nu e schimbat; mai puțin pentru un rezervist
        probabil, sau un titular cu risc de a fi schimbat devreme).

    Returnează un dict cu lambda_jucătorului, factorul de ajustare aplicat,
    și probabilitățile de a marca 1+ / 2+ goluri.
    """
    row = player_rates[(player_rates["Player"] == player) & (player_rates["Team"] == team)]
    if row.empty or pd.isna(row["goals_per_90"].iloc[0]):
        raise ValueError(
            f"Nu am o rată de încredere pentru '{player}' ({team}) — verifică numele "
            "exact sau dacă are suficiente minute istorice (vezi min_minutes)."
        )
    rate_per_90 = float(row["goals_per_90"].iloc[0])

    if team not in team_avg_lambdas.index:
        raise KeyError(f"Nu am lambda mediu istoric pentru echipa '{team}'.")
    team_lambda_avg = float(team_avg_lambdas[team])

    if is_home:
        team_lambda_this_match, _ = expected_goals(dc_params, home_team=team, away_team=opponent)
    else:
        _, team_lambda_this_match = expected_goals(dc_params, home_team=opponent, away_team=team)

    adjustment = team_lambda_this_match / team_lambda_avg if team_lambda_avg > 0 else 1.0
    lambda_player = rate_per_90 * adjustment * (expected_minutes / 90.0)

    prob_0 = poisson.pmf(0, lambda_player)
    prob_1plus = 1.0 - prob_0
    prob_2plus = 1.0 - poisson.cdf(1, lambda_player)

    return {
        "lambda_player": float(lambda_player),
        "team_lambda_this_match": float(team_lambda_this_match),
        "adjustment_factor": float(adjustment),
        "prob_score_1plus": float(prob_1plus),
        "prob_score_2plus": float(prob_2plus),
    }


def match_anytime_scorers(
    home_team: str,
    away_team: str,
    dc_params: dict,
    player_rates: pd.DataFrame,
    team_avg_lambdas: pd.Series,
    expected_minutes: "float | dict[str, float]" = 90.0,
) -> pd.DataFrame:
    """
    Calculează P(marchează) pentru TOȚI jucătorii ambelor echipe dintr-un
    meci, dintr-o dată. `expected_minutes` poate fi un singur număr (aplicat
    tuturor) sau un dict {jucător: minute_așteptate} pentru control per
    jucător (ex. un titular cert vs. un rezervist cu șanse mai mici de a
    intra). Jucătorii fără o rată de încredere (prea puține minute
    istorice) sunt omiși din rezultat, nu opresc tot calculul.
    """
    rows = []
    for team, opponent, is_home in [(home_team, away_team, True), (away_team, home_team, False)]:
        team_players = player_rates.loc[player_rates["Team"] == team, "Player"].unique()
        for player in team_players:
            mins = expected_minutes if isinstance(expected_minutes, (int, float)) else expected_minutes.get(player, 90.0)
            try:
                result = anytime_scorer_probability(
                    player, team, opponent, is_home, dc_params, player_rates, team_avg_lambdas, mins,
                )
            except (ValueError, KeyError):
                continue
            rows.append({"Player": player, "Team": team, **result})

    if not rows:
        return pd.DataFrame(columns=["Player", "Team", "lambda_player", "team_lambda_this_match",
                                      "adjustment_factor", "prob_score_1plus", "prob_score_2plus"])
    return pd.DataFrame(rows).sort_values("prob_score_1plus", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4b. La fel, dar pentru PASĂ DE GOL (assist) — structură identică cu 3-4,
#     doar coloana de bază diferă (Assists în loc de Goals). Funcțiile de
#     mai sus (goluri) rămân neatinse; astea sunt gemenele lor pentru assist.
# ---------------------------------------------------------------------------
def player_assists_per_90(player_log: pd.DataFrame, min_minutes: int = 180) -> pd.DataFrame:
    """La fel ca player_goals_per_90(), dar pentru assist-uri — vezi acolo
    pentru explicația pragului min_minutes."""
    agg = player_log.groupby(["Player", "Team"], as_index=False).agg(
        total_assists=("Assists", "sum"), total_minutes=("Minutes", "sum"),
    )
    agg["assists_per_90"] = np.where(
        agg["total_minutes"] >= min_minutes,
        agg["total_assists"] / (agg["total_minutes"] / 90),
        np.nan,
    )
    return agg


def anytime_assist_probability(
    player: str,
    team: str,
    opponent: str,
    is_home: bool,
    dc_params: dict,
    player_assist_rates: pd.DataFrame,
    team_avg_lambdas: pd.Series,
    expected_minutes: float = 90.0,
) -> dict:
    """
    Identic ca logică cu anytime_scorer_probability(), dar pentru assist-uri:
    rata istorică de assist/90 a jucătorului, scalată de factorul de
    ajustare al echipei (golurile așteptate ale echipei ÎN ACEST meci față
    de media ei istorică) — presupunerea e că o echipă mai periculoasă
    generează mai multe ocazii de assist, nu doar de gol propriu.

    Parametri
    ---------
    player_assist_rates : DataFrame întors de player_assists_per_90()
        (nu player_goals_per_90() — sunt rate diferite).
    (restul parametrilor, identici cu anytime_scorer_probability()).
    """
    row = player_assist_rates[(player_assist_rates["Player"] == player) & (player_assist_rates["Team"] == team)]
    if row.empty or pd.isna(row["assists_per_90"].iloc[0]):
        raise ValueError(
            f"Nu am o rată de încredere de assist pentru '{player}' ({team}) — verifică "
            "numele exact sau dacă are suficiente minute istorice (vezi min_minutes)."
        )
    rate_per_90 = float(row["assists_per_90"].iloc[0])

    if team not in team_avg_lambdas.index:
        raise KeyError(f"Nu am lambda mediu istoric pentru echipa '{team}'.")
    team_lambda_avg = float(team_avg_lambdas[team])

    if is_home:
        team_lambda_this_match, _ = expected_goals(dc_params, home_team=team, away_team=opponent)
    else:
        _, team_lambda_this_match = expected_goals(dc_params, home_team=opponent, away_team=team)

    adjustment = team_lambda_this_match / team_lambda_avg if team_lambda_avg > 0 else 1.0
    lambda_player = rate_per_90 * adjustment * (expected_minutes / 90.0)

    return {
        "lambda_player_assist": float(lambda_player),
        "prob_assist_1plus": float(1.0 - poisson.pmf(0, lambda_player)),
    }


def match_player_probabilities(
    home_team: str,
    away_team: str,
    dc_params: dict,
    player_log: pd.DataFrame,
    team_avg_lambdas: pd.Series,
    min_minutes: int = 180,
    expected_minutes: "float | dict[str, float]" = 90.0,
) -> pd.DataFrame:
    """
    Vedere combinată: P(marchează) ȘI P(pasează decisiv), pentru toți
    jucătorii ambelor echipe, dintr-un singur `player_log` (calculează
    ratele de goluri/assist o singură dată, intern).

    `prob_goal_or_assist` = 1 - (1-P(gol))·(1-P(assist)) — presupune
    independență între a marca și a pasa decisiv într-un meci, ceea ce nu e
    strict adevărat (poate marca și pasa în ACELAȘI meci), dar e o
    aproximare rezonabilă și des folosită (ex. în modele de fantasy
    football) pentru "a contribuit la un gol, oricare".

    Jucătorii fără rată de încredere NICI la goluri, NICI la assist-uri
    sunt omiși; dacă au rată doar la una din cele două, cealaltă rămâne
    necompletată (None) pentru acel jucător, în loc să-l elimine din tot.
    """
    goal_rates = player_goals_per_90(player_log, min_minutes)
    assist_rates = player_assists_per_90(player_log, min_minutes)

    rows = []
    for team, opponent, is_home in [(home_team, away_team, True), (away_team, home_team, False)]:
        team_players = set(goal_rates.loc[goal_rates["Team"] == team, "Player"]) | \
                       set(assist_rates.loc[assist_rates["Team"] == team, "Player"])
        for player in team_players:
            mins = expected_minutes if isinstance(expected_minutes, (int, float)) else expected_minutes.get(player, 90.0)
            row = {"Player": player, "Team": team, "prob_score_1plus": None, "prob_assist_1plus": None}
            try:
                g = anytime_scorer_probability(player, team, opponent, is_home, dc_params, goal_rates, team_avg_lambdas, mins)
                row["prob_score_1plus"] = g["prob_score_1plus"]
                row["prob_score_2plus"] = g["prob_score_2plus"]
            except (ValueError, KeyError):
                pass
            try:
                a = anytime_assist_probability(player, team, opponent, is_home, dc_params, assist_rates, team_avg_lambdas, mins)
                row["prob_assist_1plus"] = a["prob_assist_1plus"]
            except (ValueError, KeyError):
                pass
            if row["prob_score_1plus"] is None and row["prob_assist_1plus"] is None:
                continue
            rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["Player", "Team", "prob_score_1plus", "prob_score_2plus",
                                      "prob_assist_1plus", "prob_goal_or_assist"])
    df = pd.DataFrame(rows)
    p_goal = df["prob_score_1plus"].astype(float).fillna(0.0)
    p_assist = df["prob_assist_1plus"].astype(float).fillna(0.0)
    df["prob_goal_or_assist"] = 1.0 - (1.0 - p_goal) * (1.0 - p_assist)
    return df.sort_values("prob_goal_or_assist", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Exemplu de rulare completă
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from poisson_model import example_match_history, fit_dixon_coles

    matches = example_match_history()
    dc_params = fit_dixon_coles(matches)

    player_log = example_player_log()
    rates = player_goals_per_90(player_log, min_minutes=180)
    print("Rate istorice (goluri/90 min):")
    print(rates.round(3).to_string(index=False))

    avg_lambdas = team_avg_lambda(matches)
    print("\nLambda mediu istoric per echipă:")
    print(avg_lambdas.round(3).to_string())

    market = match_player_probabilities("Arsenal", "Chelsea", dc_params, player_log, avg_lambdas)
    print("\nMarcator / pasator oricând — Arsenal vs Chelsea:")
    print(market[["Player", "Team", "prob_score_1plus", "prob_assist_1plus", "prob_goal_or_assist"]].round(3).to_string(index=False))
