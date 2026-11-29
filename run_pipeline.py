"""
run_pipeline.py
===============
Execută întregul proces de antrenare a modelului:

  1. Descarcă datele brute (football-data.co.uk + Elo + xG).
  2. Construiește matricea de features.
  3. Desparte cronologic train/test — backtest-ul de ROI și evaluarea
     rulează DOAR pe test (meciuri pe care modelul nu le-a văzut), altfel
     "profitul" raportat ar fi doar model care își recunoaște propriile
     date de antrenare, nu un semnal real de valoare.
  4. Optimizează hiperparametrii (Optuna, CV cronologic TimeSeriesSplit pe
     train).
  5. Antrenează un model de EVALUARE (doar pe train) → evaluation.py +
     backtesting.py rulează pe test, pentru un raport onest.
  6. Antrenează modelul FINAL pe TOATE datele disponibile (mai multe date
     = model mai bun pentru producție) folosind ACEIAȘI hiperparametri
     găsiți la pasul 4 — acesta, nu cel de evaluare, e salvat pe disc și
     folosit de inference.py.
"""
import argparse
import logging

import pandas as pd

import config
from data_ingestion import build_raw_dataset
from feature_engineering import build_feature_matrix, add_odds_features
from modeling import tune_hyperparameters, train_final_model, save_model
from backtesting import simulate_flat_stake_backtest
import evaluation

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("pl_predictor.main")

# Ultima felie cronologică rezervată strict evaluării/backtestului — NU
# intră în antrenarea modelului de evaluare. Modelul final de producție
# (pasul 6) tot antrenează pe 100% din date, inclusiv această felie.
TEST_FRACTION = 0.2


def _predicted_probabilities(model, X: pd.DataFrame) -> pd.DataFrame:
    """
    model.predict_proba() întoarce coloanele în ordinea model.classes_, care
    NU e garantat mereu ["A", "D", "H"] — reordonăm explicit după clase,
    exact ca evaluation.py, în loc să presupunem o ordine fixă.
    """
    proba = model.predict_proba(X)
    model_classes = list(model.classes_)
    return pd.DataFrame(proba, index=X.index, columns=model_classes)[["H", "D", "A"]]


def main(league: str = config.DEFAULT_LEAGUE):
    """
    Antrenează modelul pentru O SINGURĂ ligă (implicit Premier League, ca
    înainte). Pentru "top 5 ligi", rulează asta o dată per ligă — vezi
    train_all_leagues() mai jos pentru toate 5 dintr-o singură comandă.
    Fiecare ligă își salvează propriul model (config.model_path_for), ca să
    nu se suprascrie una pe alta.
    """
    league_label = config.get_league(league)["display"]
    logger.info("=== Antrenare pentru: %s ===", league_label)
    logger.info("1. Descarc și pregătesc datele brute...")
    raw_data = build_raw_dataset(league=league, fetch_elo=True, fetch_xg=True)

    logger.info("2. Construiesc matricea de features...")
    X, y, meta, feature_cols = build_feature_matrix(raw_data)

    split = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    meta_train, meta_test = meta.iloc[:split], meta.iloc[split:]
    logger.info(
        "Split cronologic: %d antrenare / %d test (%.0f%% test, cel mai recent).",
        len(X_train), len(X_test), 100 * TEST_FRACTION,
    )

    logger.info("3. Optimizez hiperparametrii (Optuna, CV cronologic pe train)...")
    study = tune_hyperparameters(X_train, y_train)
    logger.info("   Cel mai bun log-loss (CV): %.4f", study.best_value)

    logger.info("4. Antrenez modelul de EVALUARE (doar pe train) pentru un raport onest...")
    eval_model = train_final_model(X_train, y_train, study.best_params)

    logger.info("5. Evaluez pe setul de test (nevăzut de model)...")
    meta_test_with_odds = add_odds_features(meta_test) if "ImpliedProbHome" not in meta_test.columns else meta_test
    model_metrics = evaluation.evaluate_classifier(eval_model, X_test, y_test)
    market_metrics = evaluation.evaluate_market_baseline(meta_test_with_odds, y_test)
    evaluation.print_comparison(model_metrics, market_metrics)

    logger.info("6. Rulez backtesting-ul (ROI) pe setul de test...")
    proba_test = _predicted_probabilities(eval_model, X_test)
    backtest_result = simulate_flat_stake_backtest(proba_test, meta_test_with_odds, y_test)
    if backtest_result["n_bets"] > 0:
        logger.info(
            "Backtest: %d pariuri din %d meciuri | ROI=%.1f%% | rată succes=%.1f%% | profit net=%.2f",
            backtest_result["n_bets"], backtest_result["n_matches_considered"],
            100 * backtest_result["roi"], 100 * backtest_result["hit_rate"], backtest_result["total_profit"],
        )
    else:
        logger.info(
            "Backtest: 0 pariuri de valoare găsite din %d meciuri (min_edge=%.0f%%).",
            backtest_result["n_matches_considered"], 100 * config.VALUE_BET_MIN_EDGE,
        )

    logger.info("7. Antrenez modelul FINAL pe toate datele (%d meciuri)...", len(X))
    final_model = train_final_model(X, y, study.best_params)

    logger.info("-> Salvez modelul final (%s)...", league_label)
    save_model(final_model, feature_cols, league=league)
    logger.info(
        "Gata (%s). Modelul final e antrenat pe tot istoricul; raportul de mai sus e din "
        "modelul de evaluare pe test.", league_label,
    )


def train_all_leagues(leagues: list[str] | None = None) -> None:
    """
    Antrenează pe rând modelul pentru "top 5 ligi" (sau orice sub-set dat în
    `leagues`) — o comandă în loc de 5 apeluri manuale la main(league=...).
    O eroare la o ligă (ex. football-data.co.uk picat exact atunci pentru
    divizia respectivă) NU oprește restul ligilor — se loghează și se trece
    mai departe, ca un raport parțial să fie mai util decât 0 modele.
    """
    leagues = leagues or list(config.LEAGUES.keys())
    failures = {}
    for league in leagues:
        try:
            main(league=league)
        except Exception as exc:
            logger.error("Antrenarea pentru liga '%s' a eșuat: %s", league, exc)
            failures[league] = str(exc)
    if failures:
        logger.error("Ligi care AU EȘUAT la antrenare: %s", failures)
    else:
        logger.info("Toate cele %d ligi au fost antrenate cu succes.", len(leagues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Antrenează modelul de predicție meciuri.")
    parser.add_argument(
        "--league", type=str, default=None, choices=list(config.LEAGUES.keys()),
        help="O singură ligă de antrenat (implicit: Premier League). Omite dacă dai --all.",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Antrenează pe rând toate cele 5 ligi (train_all_leagues()) în loc de una singură.",
    )
    args = parser.parse_args()

    if args.all:
        train_all_leagues()
    else:
        main(league=args.league or config.DEFAULT_LEAGUE)
