"""
Test de fum pentru inference.predict_upcoming(league=...) — cu toate
fetch-urile de rețea MOCKUITE (fără internet), verifică:
  1. league="PD" folosește modelul/feature_columns salvate pt. PD, nu PL.
  2. Rezultatul are coloanele așteptate și predicții valide.
  3. Log-ul de predicții se scrie în fișierul SPECIFIC ligii (predictii_log_PD.csv),
     nu în cel de Premier League.
"""
import logging

import numpy as np
import pandas as pd

import config
import team_mapping as tm
import feature_engineering as fe
import modeling
import inference

logging.disable(logging.CRITICAL)

LEAGUE = "PD"
pd_teams = [t for t, info in tm._CANONICAL_TEAMS.items() if info["league"] == LEAGUE][:10]


def make_synthetic_matches(teams, n_rounds=30, seed=1):
    rng = np.random.default_rng(seed)
    n_teams = len(teams)
    strength = {t: rng.uniform(0.8, 2.2) for t in teams}
    rows = []
    start = pd.Timestamp("2024-08-01")
    for rnd in range(n_rounds):
        shuffled = teams.copy()
        rng.shuffle(shuffled)
        for i in range(0, n_teams - (n_teams % 2), 2):
            h, a = shuffled[i], shuffled[i + 1]
            lam_h, lam_a = strength[h] * 1.15, strength[a] * 0.9
            fthg, ftag = rng.poisson(lam_h), rng.poisson(lam_a)
            ftr = "H" if fthg > ftag else ("A" if ftag > fthg else "D")
            rows.append(dict(
                Date=start + pd.Timedelta(days=7 * rnd), HomeTeam=h, AwayTeam=a,
                HomeTeamCanon=h, AwayTeamCanon=a,
                FTHG=fthg, FTAG=ftag, FTR=ftr,
                HS=rng.integers(5, 20), AS=rng.integers(5, 20),
                HST=rng.integers(1, 10), AST=rng.integers(1, 10),
                HC=rng.integers(1, 10), AC=rng.integers(1, 10),
                AvgH=1.8, AvgD=3.4, AvgA=4.2, B365H=1.8, B365D=3.4, B365A=4.2,
                Season="2425",
            ))
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)


matches = make_synthetic_matches(pd_teams)
empty_elo = pd.DataFrame(columns=["lookup_date", "team_canon", "elo"])
empty_xg = pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])
raw = {"matches": matches, "elo": empty_elo, "xg_understat": empty_xg, "xg_fbref": empty_xg.copy()}

print("=" * 70)
print("0) Antrenez + salvez un model PD 'de test'")
print("=" * 70)
X, y, meta, feature_cols = fe.build_feature_matrix(raw)
model = modeling.train_final_model(X, y, params={"n_estimators": 50, "max_depth": 4})
modeling.save_model(model, feature_cols, league=LEAGUE)
print(f"OK — model PD salvat la {config.model_path_for(LEAGUE)}\n")

print("=" * 70)
print("1) Mockuiesc fetch_upcoming_fixtures / build_raw_dataset / fetch_elo_for_dates")
print("=" * 70)
future_date = matches["Date"].max() + pd.Timedelta(days=7)
fixtures = pd.DataFrame([
    {"FixtureId": 1, "Date": future_date, "HomeTeam": pd_teams[0], "AwayTeam": pd_teams[1],
     "HomeTeamCanon": pd_teams[0], "AwayTeamCanon": pd_teams[1], "Status": "SCHEDULED"},
    {"FixtureId": 2, "Date": future_date, "HomeTeam": pd_teams[2], "AwayTeam": pd_teams[3],
     "HomeTeamCanon": pd_teams[2], "AwayTeamCanon": pd_teams[3], "Status": "SCHEDULED"},
])


def fake_fetch_upcoming_fixtures(next_n=10, league=config.DEFAULT_LEAGUE, source=None, matchday=None):
    assert league == LEAGUE, f"FAIL: predict_upcoming nu a trecut league={LEAGUE!r} mai departe (a venit {league!r})"
    return fixtures.copy()


def fake_build_raw_dataset(seasons=None, league=config.DEFAULT_LEAGUE, fetch_elo=True, fetch_xg=True, match_source="auto"):
    assert league == LEAGUE, f"FAIL: predict_upcoming nu a trecut league={LEAGUE!r} la build_raw_dataset (a venit {league!r})"
    return {"matches": matches.copy(), "elo": empty_elo.copy(), "xg_understat": empty_xg.copy(), "xg_fbref": empty_xg.copy()}


def fake_fetch_elo_for_dates(dates, lag_days=1):
    return empty_elo.copy()


inference.fetch_upcoming_fixtures = fake_fetch_upcoming_fixtures
inference.build_raw_dataset = fake_build_raw_dataset
inference.fetch_elo_for_dates = fake_fetch_elo_for_dates
print("OK — mock-uri instalate.\n")

print("=" * 70)
print("2) predict_upcoming(league='PD') — nu trebuie să atingă rețeaua reală")
print("=" * 70)
# curățăm eventuale log-uri vechi de test
config.prediction_log_path_for("PD").unlink(missing_ok=True)
config.prediction_log_path_for("PL").unlink(missing_ok=True)

results = inference.predict_upcoming(next_n=10, league=LEAGUE)
assert len(results) == 2, f"FAIL: aștept 2 meciuri, am {len(results)}"
assert {"ProbHome", "ProbDraw", "ProbAway", "PredictedResult", "PredictedScore"}.issubset(results.columns)
print(results.to_string(index=False))
print("OK — predict_upcoming(league='PD') rulează end-to-end pe date mockuite.\n")

print("=" * 70)
print("3) Log-ul de predicții s-a scris DOAR la calea specifică PD")
print("=" * 70)
assert config.prediction_log_path_for("PD").exists(), "FAIL: nu s-a scris predictii_log_PD.csv"
assert not config.prediction_log_path_for("PL").exists(), "FAIL: s-a scris din greșeală și în log-ul de Premier League!"
print(f"OK — {config.prediction_log_path_for('PD')} există, log-ul de PL a rămas neatins.\n")

# curățenie
config.model_path_for(LEAGUE).unlink(missing_ok=True)
config.feature_cols_path_for(LEAGUE).unlink(missing_ok=True)
config.prediction_log_path_for("PD").unlink(missing_ok=True)

print("TOATE TESTELE DE INFERENȚĂ MULTI-LIGĂ AU TRECUT.")
