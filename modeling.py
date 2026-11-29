"""
modeling.py
============
LightGBM e backend-ul implicit (config.MODEL_BACKEND = "lightgbm"): pentru un
dataset de câteva mii de meciuri, se antrenează rapid, nu are nevoie de
compilator separat (spre deosebire de XGBoost, care uneori are probleme de
build pe Windows/ARM), și tratează nativ NaN-uri reziduale fără presetări
suplimentare. Structura de mai jos e totuși scrisă ca backend-ul să fie
schimbabil — vezi `_build_estimator` — dacă preferi XGBoost sau CatBoost,
schimbă `config.MODEL_BACKEND` și instalează pachetul corespunzător.

TimeSeriesSplit, nu KFold obișnuit: la date cronologice, un K-fold aleator ar
antrena pe meciuri din 2026 și ar valida pe meciuri din 2022, ceea ce e o
scurgere masivă de informație din viitor (modelul "vede" indirect ce urmează,
prin faptul că a fost ajustat să performeze bine pe trecut folosind semnale
corelate temporal). TimeSeriesSplit antrenează mereu pe trecut, validează pe
viitor — singura ordine care simulează corect condițiile reale de pariat.

Obiectivul de tuning e log-loss (nu acuratețe): pentru simularea de ROI din
backtesting.py contează CÂT DE BINE CALIBRATE sunt probabilitățile, nu doar
dacă clasa cea mai probabilă e corectă — log-loss (ca și Brier score) e o
"proper scoring rule" care penalizează supra-încrederea, spre deosebire de
acuratețe, care e oarbă la calitatea probabilităților.
"""

from __future__ import annotations

import json
import logging

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit

import config

logger = logging.getLogger("pl_predictor.modeling")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _require_enough_samples(n_samples: int, n_splits: int) -> None:
    min_required = n_splits + 1
    if n_samples < min_required:
        raise ValueError(
            f"Doar {n_samples} meciuri disponibile pentru antrenare, dar "
            f"TimeSeriesSplit cu n_splits={n_splits} are nevoie de cel puțin "
            f"{min_required}. Daca {n_samples} este 0, problema e aproape sigur "
            "in feature_engineering.build_feature_matrix (verifica log-urile de "
            "acolo - de obicei o sursa dezactivata/blocata a golit toate "
            "randurile). Daca numarul e mic dar nenul, extinde "
            "config.TRAIN_SEASONS sau redu config.N_CV_SPLITS."
        )


def _build_estimator(params: dict, backend: str = config.MODEL_BACKEND):
    if backend == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            objective="multiclass", num_class=3, random_state=config.RANDOM_SEED,
            verbosity=-1, **params,
        )
    if backend == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(
            objective="multi:softprob", num_class=3, random_state=config.RANDOM_SEED,
            eval_metric="mlogloss", **params,
        )
    raise ValueError(f"Backend necunoscut: {backend!r}. Foloseste 'lightgbm' sau 'xgboost'.")


def _default_search_space(trial, backend: str) -> dict:
    if backend == "lightgbm":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 80, 600),
            num_leaves=trial.suggest_int("num_leaves", 8, 128),
            max_depth=trial.suggest_int("max_depth", 3, 12),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        )
    if backend == "xgboost":
        return dict(
            n_estimators=trial.suggest_int("n_estimators", 80, 600),
            max_depth=trial.suggest_int("max_depth", 2, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        )
    raise ValueError(f"Backend necunoscut: {backend!r}")


def _cv_log_loss(params: dict, X: pd.DataFrame, y: pd.Series, n_splits: int, backend: str) -> float:
    _require_enough_samples(len(X), n_splits)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_scores = []
    for train_idx, valid_idx in splitter.split(X):
        model = _build_estimator(params, backend)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba = model.predict_proba(X.iloc[valid_idx])
        fold_scores.append(log_loss(y.iloc[valid_idx], proba, labels=model.classes_))
    return float(np.mean(fold_scores))


def tune_hyperparameters(
    X: pd.DataFrame, y: pd.Series,
    n_trials: int = config.OPTUNA_N_TRIALS,
    n_splits: int = config.N_CV_SPLITS,
    backend: str = config.MODEL_BACKEND,
) -> optuna.Study:
    _require_enough_samples(len(X), n_splits)

    def objective(trial) -> float:
        params = _default_search_space(trial, backend)
        return _cv_log_loss(params, X, y, n_splits, backend)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("Optuna: %d trials, cel mai bun log-loss CV = %.4f", n_trials, study.best_value)
    logger.info("Cei mai buni hiperparametri: %s", study.best_params)
    return study


def train_final_model(X: pd.DataFrame, y: pd.Series, params: dict, backend: str = config.MODEL_BACKEND):
    _require_enough_samples(len(X), 1)
    model = _build_estimator(params, backend)
    model.fit(X, y)
    return model


def save_model(model, feature_cols, league: str = config.DEFAULT_LEAGUE, model_path=None, feature_cols_path=None) -> None:
    """
    `league` alege căile IMPLICITE (un model separat per ligă — vezi
    config.model_path_for). `model_path`/`feature_cols_path` rămân
    suprascriabile direct (folosit de ex. de _test_pipeline_e2e.py cu un
    folder temporar) — dacă le dai explicit, `league` e ignorat pentru căi.
    """
    model_path = model_path or config.model_path_for(league)
    feature_cols_path = feature_cols_path or config.feature_cols_path_for(league)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    with open(feature_cols_path, "w", encoding="utf-8") as f:
        json.dump(
            {"feature_cols": feature_cols, "classes": list(getattr(model, "classes_", []))},
            f, indent=2, ensure_ascii=False,
        )
    logger.info("Model salvat in %s (%d feature-uri, listate in %s)", model_path, len(feature_cols), feature_cols_path)


def load_model(league: str = config.DEFAULT_LEAGUE, model_path=None):
    model_path = model_path or config.model_path_for(league)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Nu exista niciun model salvat la {model_path}. Ruleaza intai "
            f"antrenarea pentru liga '{league}' (run_pipeline.main(league=...) sau "
            "celulele de training din notebook) inainte de inferenta."
        )
    return joblib.load(model_path)


def load_feature_cols(league: str = config.DEFAULT_LEAGUE, feature_cols_path=None) -> list:
    feature_cols_path = feature_cols_path or config.feature_cols_path_for(league)
    if not feature_cols_path.exists():
        raise FileNotFoundError(
            f"Nu exista {feature_cols_path} - se genereaza automat la antrenare "
            "(modeling.save_model). Ruleaza antrenarea intai pentru aceasta liga."
        )
    with open(feature_cols_path, "r", encoding="utf-8") as f:
        return json.load(f)["feature_cols"]
