import logging
import numpy as np
import pandas as pd

import feature_engineering as fe
import modeling
import evaluation
import backtesting
import config

logging.disable(logging.CRITICAL)


def make_synthetic_matches(n_teams=10, n_rounds=40, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"team_{i}" for i in range(n_teams)]
    strength = {t: rng.uniform(0.8, 2.2) for t in teams}  # forță "reală" ascunsă, ca rezultatele să nu fie pur zgomot
    rows = []
    start = pd.Timestamp("2022-08-01")
    for rnd in range(n_rounds):
        shuffled = teams.copy()
        rng.shuffle(shuffled)
        for i in range(0, n_teams, 2):
            h, a = shuffled[i], shuffled[i + 1]
            lam_h, lam_a = strength[h] * 1.15, strength[a] * 0.9
            fthg, ftag = rng.poisson(lam_h), rng.poisson(lam_a)
            ftr = "H" if fthg > ftag else ("A" if ftag > fthg else "D")
            true_ph = lam_h / (lam_h + lam_a)
            odds_h = round(max(1.15, 1 / (true_ph * rng.uniform(0.85, 0.95))), 2)
            odds_a = round(max(1.15, 1 / ((1 - true_ph) * rng.uniform(0.85, 0.95))), 2)
            odds_d = round(rng.uniform(3.0, 4.2), 2)
            rows.append(dict(
                Date=start + pd.Timedelta(days=7 * rnd), HomeTeam=h, AwayTeam=a,
                HomeTeamCanon=h, AwayTeamCanon=a,
                FTHG=fthg, FTAG=ftag, FTR=ftr,
                HS=rng.integers(5, 20), AS=rng.integers(5, 20),
                HST=rng.integers(1, 10), AST=rng.integers(1, 10),
                HC=rng.integers(1, 10), AC=rng.integers(1, 10),
                AvgH=odds_h, AvgD=odds_d, AvgA=odds_a,
                B365H=odds_h, B365D=odds_d, B365A=odds_a,
                MaxH=round(odds_h * 1.05, 2), MaxD=round(odds_d * 1.05, 2), MaxA=round(odds_a * 1.05, 2),
                Season="2223",
            ))
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)


matches = make_synthetic_matches()
empty_elo = pd.DataFrame(columns=["lookup_date", "team_canon", "elo"])
empty_xg = pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])
raw = {"matches": matches, "elo": empty_elo, "xg_understat": empty_xg, "xg_fbref": empty_xg.copy()}

print("=" * 70)
print("1) FEATURE ENGINEERING")
print("=" * 70)
X, y, meta, feature_cols = fe.build_feature_matrix(raw)
print(f"X: {X.shape}, feature_cols ({len(feature_cols)}): {feature_cols}")

split = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
meta_train, meta_test = meta.iloc[:split], meta.iloc[split:]
print(f"Train: {len(X_train)}  Test: {len(X_test)}\n")

print("=" * 70)
print("2) MODELING — guard-ul de 'prea puține eșantioane' (testat direct, nu prin Optuna)")
print("=" * 70)
try:
    modeling._require_enough_samples(0, config.N_CV_SPLITS)
    print("FAIL: ar fi trebuit să arunce ValueError")
except ValueError as e:
    msg = str(e)
    assert "feature_engineering" in msg, "FAIL: mesajul nu direcționează spre cauza reală"
    print("OK — mesaj clar în loc de eroarea criptică de sklearn:")
    print(f"   {msg[:160]}...\n")

print("=" * 70)
print("3) MODELING — Optuna (n_trials mic, doar ca test de fum) + antrenare finală")
print("=" * 70)
study = modeling.tune_hyperparameters(X_train, y_train, n_trials=5, n_splits=3)
print(f"Best log-loss (CV): {study.best_value:.4f}")
model = modeling.train_final_model(X_train, y_train, study.best_params)
print(f"Model antrenat: {type(model).__name__}, clase={list(model.classes_)}")

import tempfile, pathlib
tmp_dir = pathlib.Path(tempfile.mkdtemp())
model_path, feat_path = tmp_dir / "model.joblib", tmp_dir / "feature_columns.json"
modeling.save_model(model, feature_cols, model_path=model_path, feature_cols_path=feat_path)
reloaded_model = modeling.load_model(model_path=model_path)
reloaded_cols = modeling.load_feature_cols(feature_cols_path=feat_path)
assert reloaded_cols == feature_cols, "FAIL: feature_columns.json nu se aliniază cu ce s-a antrenat"
print(f"OK — model + feature_columns.json salvate și reîncărcate identic ({len(reloaded_cols)} coloane).\n")

print("=" * 70)
print("4) EVALUATION")
print("=" * 70)
model_metrics = evaluation.evaluate_classifier(reloaded_model, X_test, y_test)
meta_test_with_odds = fe.add_odds_features(meta_test) if "ImpliedProbHome" not in meta_test.columns else meta_test
market_metrics = evaluation.evaluate_market_baseline(meta_test_with_odds, y_test)
evaluation.print_comparison(model_metrics, market_metrics)
print(f"\nConfusion matrix (model):\n{model_metrics['confusion_matrix']}\n")
assert 0 <= model_metrics["brier_score"] <= 2
assert model_metrics["log_loss"] > 0
print("OK — metrici in intervale asteptate.\n")

print("=" * 70)
print("5) BACKTESTING / ROI")
print("=" * 70)
proba = reloaded_model.predict_proba(X_test)
model_classes = list(reloaded_model.classes_)
proba_df = pd.DataFrame(proba, index=X_test.index, columns=model_classes)[["H", "D", "A"]]
result = backtesting.simulate_flat_stake_backtest(proba_df, meta_test_with_odds, y_test, min_edge=0.03)
print(f"Pariuri identificate: {result['n_bets']} / {result['n_matches_considered']} meciuri")
if result["n_bets"] > 0:
    print(f"ROI: {result['roi']:.1%}  |  Rată succes: {result['hit_rate']:.1%}  |  Profit total: {result['total_profit']:.2f}")
    print(result["bets"].head(3).to_string())
    assert "CumulativeProfit" in result["bets"].columns
print("OK — backtest rulează end-to-end pe setul de test.\n")

print("TOATE TESTELE (modeling + evaluation + backtesting) AU TRECUT.")
