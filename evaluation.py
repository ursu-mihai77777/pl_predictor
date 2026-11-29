"""
evaluation.py
==============
Trei metrici, toate pe setul de TEST (niciodată pe train — altfel măsori cât
de bine a memorat modelul, nu cât de bine generalizează):

  - Log-loss și Brier score sunt "proper scoring rules": penalizează atât
    predicțiile greșite CÂT ȘI supra-încrederea (ex. 95% pentru un rezultat
    care apoi nu se întâmplă e penalizat mult mai dur decât 55%). Astea
    contează pentru value betting, unde miza depinde direct de cât de
    corectă e probabilitatea, nu doar de "cine câștigă".
  - Confusion matrix arată UNDE greșește modelul (ex. confundă des egalul cu
    victoria gazdelor? e un tipar clasic la fotbal, pentru că egalurile sunt
    greu de prezis din features "de formă").

Comparația cu piața de pariuri (evaluate_market_baseline) e inclusă separat
de cele trei metrici cerute, dar e reperul de onestitate: dacă modelul tău
nu bate probabilitățile implicite din cote pe aceleași metrici, orice "value
bet" găsit ulterior e mai probabil zgomot statistic decât un avantaj real.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss

import config
import feature_engineering as fe

logger = logging.getLogger("pl_predictor.evaluation")


def multiclass_brier_score(y_true, y_proba: np.ndarray, classes: list[str]) -> float:
    """
    Brier score multi-clasă = media peste eșantioane a sumei, peste toate
    clasele, a (probabilitate_prezisă - rezultat_real_one_hot)^2.

    Interval [0, 2] pentru 3 clase (0 = predicții perfecte). Unii autori
    normalizează la [0, 1] împărțind la 2 — aici raportăm formula clasică
    (Brier, 1950), nenormalizată, și spunem explicit asta ca să nu compari
    din greșeală cu un scor calculat altfel în altă parte.
    """
    y_true = np.asarray(y_true)
    onehot = np.zeros((len(y_true), len(classes)))
    for i, c in enumerate(classes):
        onehot[:, i] = (y_true == c).astype(float)
    return float(np.mean(np.sum((y_proba - onehot) ** 2, axis=1)))


def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series, classes: list[str] = config.TARGET_CLASSES) -> dict:
    proba = model.predict_proba(X_test)
    model_classes = list(model.classes_)
    # reordonăm coloanele probabilităților ca să corespundă exact cu `classes`,
    # indiferent de ordinea internă a modelului
    proba_ordered = proba[:, [model_classes.index(c) for c in classes]]

    preds = model.predict(X_test)

    cm = confusion_matrix(y_test, preds, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"real_{c}" for c in classes], columns=[f"prezis_{c}" for c in classes])

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "log_loss": float(log_loss(y_test, proba_ordered, labels=classes)),
        "brier_score": multiclass_brier_score(y_test, proba_ordered, classes),
        "confusion_matrix": cm_df,
        "n_test": len(y_test),
    }
    logger.info(
        "Evaluare model | acuratețe=%.1f%% | log-loss=%.4f | Brier=%.4f | n=%d",
        100 * metrics["accuracy"], metrics["log_loss"], metrics["brier_score"], metrics["n_test"],
    )
    return metrics


def evaluate_market_baseline(meta_test: pd.DataFrame, y_test: pd.Series, classes: list[str] = config.TARGET_CLASSES) -> dict:
    """
    Aceleași metrici, dar folosind probabilitățile implicite din cotele
    istorice (deja calculate ca ImpliedProb* dacă meta_test a trecut prin
    feature_engineering.add_odds_features) în loc de predicțiile modelului —
    reperul "cât de greu e de bătut piața".
    """
    needed = {"ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway"}
    if not needed.issubset(meta_test.columns):
        meta_test = fe.add_odds_features(meta_test)

    valid = meta_test.dropna(subset=["ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway"])
    if valid.empty:
        logger.warning("Niciun meci din test nu are cote valide — nu pot calcula reperul de piață.")
        return {"accuracy": None, "log_loss": None, "brier_score": None, "confusion_matrix": None, "n_test": 0}

    y_valid = y_test.loc[valid.index]
    proba = valid[["ImpliedProbAway", "ImpliedProbDraw", "ImpliedProbHome"]].to_numpy()  # ordine A,D,H = config.TARGET_CLASSES
    preds = np.array(classes)[np.argmax(proba, axis=1)]

    cm = confusion_matrix(y_valid, preds, labels=classes)
    cm_df = pd.DataFrame(cm, index=[f"real_{c}" for c in classes], columns=[f"prezis_{c}" for c in classes])

    metrics = {
        "accuracy": float(accuracy_score(y_valid, preds)),
        "log_loss": float(log_loss(y_valid, proba, labels=classes)),
        "brier_score": multiclass_brier_score(y_valid, proba, classes),
        "confusion_matrix": cm_df,
        "n_test": len(y_valid),
    }
    logger.info(
        "Reper piață (cote) | acuratețe=%.1f%% | log-loss=%.4f | Brier=%.4f | n=%d",
        100 * metrics["accuracy"], metrics["log_loss"], metrics["brier_score"], metrics["n_test"],
    )
    return metrics


def print_comparison(model_metrics: dict, market_metrics: dict) -> None:
    rows = []
    for name, m in [("Model", model_metrics), ("Piață (cote)", market_metrics)]:
        if m["n_test"] == 0:
            continue
        rows.append({
            "Sursă": name, "Acuratețe": f"{m['accuracy']:.1%}",
            "Log-loss": f"{m['log_loss']:.4f}", "Brier": f"{m['brier_score']:.4f}", "N": m["n_test"],
        })
    print(pd.DataFrame(rows).to_string(index=False))
    if model_metrics["n_test"] and market_metrics["n_test"]:
        beat_market = model_metrics["log_loss"] < market_metrics["log_loss"]
        print(
            f"\n{'Modelul BATE piața' if beat_market else 'Piața rămâne mai precisă decât modelul'} "
            f"pe log-loss ({model_metrics['log_loss']:.4f} vs {market_metrics['log_loss']:.4f})."
            + ("" if beat_market else " E normal și frecvent — piața agregă informație din multe surse; "
                                       "un avantaj real, dacă există, tinde să fie mic și localizat, nu general.")
        )


def plot_confusion_matrix(cm_df: pd.DataFrame, title: str = "Matrice de confuzie"):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm_df.values, cmap="Blues")
    ax.set_xticks(range(len(cm_df.columns)), labels=cm_df.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(cm_df.index)), labels=cm_df.index)
    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            val = cm_df.values[i, j]
            ax.text(j, i, str(val), ha="center", va="center",
                    color="white" if val > cm_df.values.max() / 2 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig
