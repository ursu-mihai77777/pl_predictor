"""
inference.py
=============
Prezice rezultatele meciurilor VIITOARE, folosind modelul salvat de
run_pipeline.py (model.joblib + feature_columns.json).

Acest fișier lipsea din proiect — era doar REFERIT (de 3 ori, în comentarii)
din feature_engineering.py, fără să existe efectiv. modeling.load_model /
modeling.load_feature_cols, team_mapping.canonical_to_display(prefer_source=
"api_football") și toată secțiunea API_FOOTBALL_* din config.py existau deja
special pentru el.

Flux:
  1. Încarcă modelul + feature_columns.json (modeling.py).
  2. Aduce meciurile VIITOARE (data_ingestion.fetch_upcoming_fixtures —
     football-data.org implicit, API-Football alternativ; football-data.co.uk/
     ClubElo/Understat știu doar despre meciuri deja jucate).
  3. Aduce istoric RECENT (data_ingestion.build_raw_dataset, doar ultimele
     sezoane — suficient pentru ferestrele de formă/H2H, mult mai rapid
     decât toate cele 7 sezoane folosite la antrenare) + Elo specific pentru
     datele fixture-urilor viitoare.
  4. Construiește features pentru fixture-urile viitoare
     (feature_engineering.build_inference_features) și le aliniază DINAMIC
     la feature_columns.json (feature_engineering.align_features_to_model) —
     coloanele lipsă devin NaN, tratate nativ de LightGBM/XGBoost.
  5. Prezice probabilitățile (model.predict_proba) și le afișează.
  6. Adaugă predicțiile în config.PREDICTION_LOG_PATH (CSV, append), ca să
     poți compara ulterior predicția cu rezultatul real.

Rulare:
    python inference.py                          # următoarele 10 meciuri
    python inference.py --next 15                # următoarele 15 meciuri
    python inference.py --odds cote_curente.csv   # + cote reale, pentru
                                                   # ImpliedProb*/edge real
"""
from __future__ import annotations

import argparse
import logging
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

import config
from data_ingestion import (
    build_raw_dataset, fetch_upcoming_fixtures, fetch_elo_for_dates,
    fetch_understat_player_match_stats,
)
from feature_engineering import build_inference_features, align_features_to_model
from modeling import load_model, load_feature_cols
from poisson_model import (
    fit_dixon_coles, expected_goals, score_matrix, market_probabilities,
    most_likely_score_for_outcome,
)
from scorer_model import team_avg_lambda, match_player_probabilities
from evaluation import multiclass_brier_score

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("pl_predictor.inference")

DISPLAY_COLS = [
    "Date", "HomeTeam", "AwayTeam", "Status", "ProbHome", "ProbDraw", "ProbAway", "PredictedResult",
    "PredictedScore", "ActualScore", "ProbOver1.5", "ProbOver2.5", "ProbOver3.5", "ProbBTTS",
    "ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway",
]


def _dixon_coles_predictions(
    future_features: pd.DataFrame,
    historical_matches: pd.DataFrame,
    predicted_results: pd.Series | None = None,
    max_goals: int = 8,
) -> pd.DataFrame:
    """
    Scor cel mai probabil + piețe de goluri (Peste/Sub 1.5/2.5/3.5, BTTS),
    din poisson_model.py (Dixon-Coles) — fitat aici pe ACEEAȘI istorie
    recentă deja adusă pentru LightGBM (raw["matches"] din predict_upcoming),
    nu pe datele de exemplu incluse în poisson_model.py.

    Reutilizează HomeTeamCanon/AwayTeamCanon (nu numele brute de afișare)
    ca "echipe" pentru Dixon-Coles, ca fitarea și look-up-ul pe fixture-uri
    să folosească aceleași ID-uri deja canonicalizate în tot restul
    pipeline-ului — fără nicio potrivire de nume suplimentară.

    `predicted_results` (opțional) — Series indexată la fel ca
    `future_features`, cu valori "H"/"D"/"A" (de regulă
    `results["PredictedResult"]`, calculat de clasificatorul LightGBM ÎNAINTE
    de a apela funcția asta — vezi predict_upcoming). Când e dat,
    "PredictedScore" NU mai e argmax-ul brut pe toată matricea Dixon-Coles
    (most_likely_score din market_probabilities()), ci cel mai probabil
    scor DOAR dintre cele consistente cu acel rezultat
    (most_likely_score_for_outcome) — ca "scorul prezis" afișat să nu mai
    contrazică niciodată "rezultatul prezis" de lângă el. Fără asta (sau
    când o echipă nouă nu are parametri fitați și outcome-ul nu poate fi
    recuperat), rămâne argmax-ul brut Dixon-Coles — pentru piața reală de
    "scor corect" la pariuri, aia e de fapt scorul cu cea mai mare șansă să
    pice EXACT, indiferent de rezultat; doar nu e un proxy sigur pentru
    câștigător, motiv pentru care predict_upcoming îl trece pe acesta aici.
    """
    dc_input = historical_matches[["Date", "HomeTeamCanon", "AwayTeamCanon", "FTHG", "FTAG"]].rename(
        columns={"HomeTeamCanon": "HomeTeam", "AwayTeamCanon": "AwayTeam"}
    )
    dc_params = fit_dixon_coles(dc_input)

    rows = []
    for idx, row in future_features.iterrows():
        try:
            lam, mu = expected_goals(dc_params, row["HomeTeamCanon"], row["AwayTeamCanon"])
        except KeyError as exc:
            logger.warning(
                "Dixon-Coles: %s -- PredictedScore/ProbOver*/ProbBTTS rămân goale pentru acest meci "
                "(probabil o echipă nou-promovată, fără meciuri în istoricul recent folosit).", exc,
            )
            rows.append({
                "PredictedScore": None, "ProbOver1.5": None, "ProbOver2.5": None,
                "ProbOver3.5": None, "ProbBTTS": None,
            })
            continue

        matrix = score_matrix(lam, mu, dc_params["rho"], max_goals=max_goals)
        markets_1_5 = market_probabilities(matrix, over_under_line=1.5)
        markets_2_5 = market_probabilities(matrix, over_under_line=2.5)
        markets_3_5 = market_probabilities(matrix, over_under_line=3.5)

        outcome = None
        if predicted_results is not None and idx in predicted_results.index:
            val = predicted_results.loc[idx]
            if pd.notna(val):
                outcome = val
        if outcome in ("H", "D", "A"):
            h, a = most_likely_score_for_outcome(matrix, outcome)
        else:
            h, a = markets_2_5["most_likely_score"]

        rows.append({
            "PredictedScore": f"{h}-{a}",
            "ProbOver1.5": markets_1_5["over_1.5"],
            "ProbOver2.5": markets_2_5["over_2.5"],
            "ProbOver3.5": markets_3_5["over_3.5"],
            "ProbBTTS": markets_2_5["btts_yes"],
        })
    return pd.DataFrame(rows, index=future_features.index)


def _predicted_probabilities(model, X: pd.DataFrame) -> pd.DataFrame:
    """
    La fel ca în evaluation.py / run_pipeline.py: model.predict_proba()
    întoarce coloanele în ordinea model.classes_, care NU e garantat mereu
    ["A", "D", "H"] — reordonăm explicit, în loc să presupunem o ordine
    fixă a claselor.
    """
    proba = model.predict_proba(X)
    model_classes = list(model.classes_)
    return pd.DataFrame(proba, index=X.index, columns=model_classes)[["H", "D", "A"]]


def predict_upcoming(
    next_n: int = 10,
    league: str = config.DEFAULT_LEAGUE,
    recent_seasons: list[str] | None = None,
    odds_csv: str | None = None,
    matchday: int | None = None,
    source: str | None = None,
) -> pd.DataFrame:
    """Punctul de intrare principal — vezi docstring-ul de sus al fișierului.

    `league` — cod scurt din config.LEAGUES: "PL" (implicit, Premier
    League), "PD" (La Liga), "SA" (Serie A), "BL1" (Bundesliga), "FL1"
    (Ligue 1) — vezi config.LEAGUES pentru lista completă. Alege atât
    modelul salvat de folosit (fiecare ligă are modelul ei — vezi
    modeling.load_model), cât și competiția/liga cerută de la
    fetch_upcoming_fixtures/build_raw_dataset.

    `matchday` — cere direct etapa cu acel număr (ex. 3), în loc de
    "următoarele N meciuri". Dacă etapa e deja jucată, meciurile vin cu
    Status="FINISHED" și predicția e retrospectivă, nu o prognoză reală —
    tot rulează, doar interpretează-o ca atare.

    `source` — "football_data_org" (implicit), "api_football", sau "auto"
    (încearcă football_data_org, dacă eșuează trece automat la
    api_football) — vezi data_ingestion.fetch_upcoming_fixtures(). Îl dai
    direct aici, la apel — nu trebuie să schimbi os.environ (care oricum nu
    prinde dacă modulul e deja importat în sesiunea curentă).
    """
    recent_seasons = recent_seasons or config.TRAIN_SEASONS[-2:]
    league_label = config.get_league(league)["display"]

    logger.info("1. Încarc modelul și feature_columns.json (liga=%s)...", league_label)
    model = load_model(league=league)
    feature_cols = load_feature_cols(league=league)
    logger.info("   Model: %s | %d feature-uri.", type(model).__name__, len(feature_cols))

    source_label = source or config.FIXTURES_SOURCE
    if matchday is not None:
        logger.info("2. Aduc meciurile din etapa %d (%s, sursă=%s)...", matchday, league_label, source_label)
    else:
        logger.info("2. Aduc meciurile viitoare (%s, sursă=%s, next=%d)...", league_label, source_label, next_n)
    fixtures = fetch_upcoming_fixtures(next_n=next_n, league=league, matchday=matchday, source=source)
    if fixtures.empty:
        raise RuntimeError("Niciun meci găsit — vezi log-urile de mai sus (league/season/next/matchday).")
    logger.info("   %d meciuri găsite.", len(fixtures))

    logger.info("3. Aduc istoricul recent (%s) pentru formă/H2H/Elo...", recent_seasons)
    raw = build_raw_dataset(seasons=recent_seasons, league=league, fetch_elo=True, fetch_xg=True)

    logger.info("   Aduc Elo specific pentru datele fixture-urilor viitoare...")
    try:
        elo_future = fetch_elo_for_dates(fixtures["Date"])
        raw["elo"] = pd.concat([raw["elo"], elo_future], ignore_index=True).drop_duplicates()
    except Exception as exc:
        logger.warning("Elo pentru fixture-uri viitoare indisponibil (%s) — continui fără (HomeElo/AwayElo=NaN pt. ele).", exc)

    odds = None
    if odds_csv:
        logger.info("   Încarc cote curente din %s...", odds_csv)
        odds = pd.read_csv(odds_csv, parse_dates=["Date"])
    else:
        logger.info(
            "   Fără --odds: ImpliedProbHome/Draw/Away vor rămâne NaN pentru fixture-urile "
            "viitoare (nici football-data.org, nici API-Football nu oferă cote pe planul "
            "gratuit). Modelul tot prezice "
            "(LightGBM/XGBoost tratează NaN nativ), doar fără semnalul de piață."
        )

    logger.info("4. Construiesc și aliniez features pentru meciurile viitoare...")
    future_features = build_inference_features(raw, fixtures, odds=odds)
    X_infer = align_features_to_model(future_features, feature_cols)

    logger.info("5. Prezic probabilitățile...")
    proba = _predicted_probabilities(model, X_infer)

    results = future_features[["Date", "HomeTeam", "AwayTeam"]].join(
        proba.rename(columns={"H": "ProbHome", "D": "ProbDraw", "A": "ProbAway"})
    )
    results["PredictedResult"] = proba[["H", "D", "A"]].idxmax(axis=1)
    for col in ("ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway"):
        if col in future_features.columns:
            results[col] = future_features[col].values

    logger.info("   Calculez scor/goluri (Dixon-Coles, poisson_model.py)...")
    # Trecem PredictedResult (clasificatorul LightGBM, deja calculat mai sus)
    # ca să alegem scorul Dixon-Coles cel mai probabil CONSISTENT cu acel
    # rezultat -- vezi docstring-ul _dixon_coles_predictions pentru de ce
    # (fără asta, PredictedScore era aproape mereu un scor-tip-1-1, chiar și
    # pe meciuri unde PredictedResult zicea clar "H" sau "A").
    dc_results = _dixon_coles_predictions(future_features, raw["matches"], predicted_results=results["PredictedResult"])
    results = results.join(dc_results)

    # Dacă etapa e deja jucată, atașăm rezultatul real (Status/scor) ca să
    # compari direct cu predicția — build_inference_features NU păstrează
    # aceste coloane (nu fac parte din features de antrenare), așa că le
    # recuperăm din `fixtures` original, potrivind pe (Date, echipe canonice).
    actual_cols = [c for c in ("Status", "HomeGoals", "AwayGoals") if c in fixtures.columns]
    if actual_cols:
        key_cols = ["Date", "HomeTeamCanon", "AwayTeamCanon"]
        actual = fixtures[key_cols + actual_cols].copy()
        actual["Date"] = pd.to_datetime(actual["Date"]).dt.normalize()
        ff_keys = future_features[key_cols].copy()
        ff_keys["Date"] = pd.to_datetime(ff_keys["Date"]).dt.normalize()
        merged = ff_keys.merge(actual, on=key_cols, how="left")
        if "Status" in merged.columns:
            results["Status"] = merged["Status"].values
        if {"HomeGoals", "AwayGoals"}.issubset(merged.columns):
            has_score = merged["HomeGoals"].notna() & merged["AwayGoals"].notna()
            actual_score = pd.Series(index=merged.index, dtype=object)
            actual_score[has_score] = (
                merged.loc[has_score, "HomeGoals"].astype(int).astype(str) + "-"
                + merged.loc[has_score, "AwayGoals"].astype(int).astype(str)
            )
            results["ActualScore"] = actual_score.values

    results = results[[c for c in DISPLAY_COLS if c in results.columns]]

    log_path = config.prediction_log_path_for(league)
    logger.info("6. Adaug predicțiile în %s...", log_path)
    _append_prediction_log(results, log_path)

    return results


def _append_prediction_log(results: pd.DataFrame, log_path=None) -> None:
    """Anexează predicțiile curente la CSV-ul istoric de predicții (creat la
    prima rulare, SEPARAT per ligă — vezi config.prediction_log_path_for),
    cu un timestamp — util ca să compari mai târziu predicția cu rezultatul
    real, per gameweek."""
    log_path = log_path or config.PREDICTION_LOG_PATH
    log_df = results.copy()
    log_df.insert(0, "PredictedAt", datetime.now().isoformat(timespec="seconds"))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    log_df.to_csv(log_path, mode="a", header=write_header, index=False)


def predict_player_markets(
    fixtures: pd.DataFrame | None = None,
    next_n: int = 10,
    league: str = config.DEFAULT_LEAGUE,
    recent_seasons: list[str] | None = None,
    player_seasons: list[int] | None = None,
    min_minutes: int = 180,
    matchday: int | None = None,
    source: str | None = None,
) -> pd.DataFrame:
    """
    Marcator Oricând / Pasă de gol oricând, per jucător, pentru meciurile
    viitoare — folosește scorer_model.py (Dixon-Coles + rate de jucător),
    NESCHIMBAT. `league` — la fel ca la predict_upcoming() (ignorat dacă
    `fixtures` e dat explicit).

    Funcție SEPARATĂ de predict_upcoming() — face propriile fetch-uri
    (fixture-uri + istoric + date de jucători Understat), independent de
    pipeline-ul principal LightGBM. Dacă rulezi și predict_upcoming() în
    aceeași sesiune, ai două seturi de fetch-uri de rețea, nu unul reutilizat
    — acceptabil pentru claritate/simplitate, dar de știut.

    `matchday` — cere direct etapa cu acel număr, la fel ca la
    predict_upcoming() (ignorat dacă `fixtures` e dat explicit).

    `source` — la fel ca la predict_upcoming(): "football_data_org"
    (implicit), "api_football", sau "auto" (ignorat dacă `fixtures` e dat
    explicit).

    `player_seasons` e în formatul soccerdata (ani de start, ex. [2025, 2026]),
    DIFERIT de `recent_seasons` (format football-data.co.uk, ex. ["2526","2627"])
    — implicit doar sezonul curent din config.SOCCERDATA_SEASONS (fetch-ul
    de jucători e mult mai greu decât cel de echipe; dă explicit mai multe
    sezoane dacă vrei, cu timeout-ul mărit corespunzător tu însuți).

    Returnează un tabel LUNG (un rând per meci+jucător), sortat descrescător
    după prob_goal_or_assist. Dacă Understat nu întoarce date de jucători
    (vezi warning-ul din fetch_understat_player_match_stats pentru cauză —
    posibil un nume de coloană schimbat, verifică mesajul), ridică o eroare
    clară în loc să întoarcă un tabel gol fără explicație.
    """
    recent_seasons = recent_seasons or config.TRAIN_SEASONS[-2:]
    # Doar sezonul curent implicit (nu ultimele 2, ca la meciuri/Dixon-Coles) —
    # fetch-ul de jucători e mult mai greu decât cel de echipe (vezi
    # fetch_understat_player_match_stats), iar forma recentă contează oricum
    # mai mult pentru "cine ar marca acum" decât un sezon întreg în plus.
    # Dă explicit player_seasons=[...] dacă vrei mai mult istoric.
    player_seasons = player_seasons or config.SOCCERDATA_SEASONS[-1:]

    if fixtures is None:
        source_label = source or config.FIXTURES_SOURCE
        if matchday is not None:
            logger.info("Aduc meciurile din etapa %d (sursă=%s)...", matchday, source_label)
        else:
            logger.info("Aduc meciurile viitoare (sursă=%s, next=%d)...", source_label, next_n)
        fixtures = fetch_upcoming_fixtures(next_n=next_n, league=league, matchday=matchday, source=source)
    if fixtures.empty:
        raise RuntimeError("Niciun meci găsit — vezi log-urile de mai sus.")

    logger.info("Aduc istoricul recent (%s) pentru Dixon-Coles...", recent_seasons)
    raw = build_raw_dataset(seasons=recent_seasons, league=league, fetch_elo=False, fetch_xg=False)

    logger.info("Aduc date de jucători (Understat, sezoane %s)...", player_seasons)
    player_log = fetch_understat_player_match_stats(seasons=player_seasons, league=league)
    if player_log.empty:
        raise RuntimeError(
            "Nu am date de jucători de la Understat (vezi warning-ul de mai sus pentru cauza "
            "exactă) — nu pot calcula marcatori/pasatori. Restul predicțiilor (predict_upcoming) "
            "nu sunt afectate, sunt independente de asta."
        )

    dc_input = raw["matches"][["Date", "HomeTeamCanon", "AwayTeamCanon", "FTHG", "FTAG"]].rename(
        columns={"HomeTeamCanon": "HomeTeam", "AwayTeamCanon": "AwayTeam"}
    )
    dc_params = fit_dixon_coles(dc_input)
    avg_lambdas = team_avg_lambda(dc_input)

    all_rows = []
    for _, fx in fixtures.iterrows():
        market = match_player_probabilities(
            fx["HomeTeamCanon"], fx["AwayTeamCanon"], dc_params, player_log, avg_lambdas,
            min_minutes=min_minutes,
        )
        if market.empty:
            logger.warning(
                "Niciun jucător cu rată de încredere pentru %s vs %s -- omit acest meci din tabel.",
                fx["HomeTeamCanon"], fx["AwayTeamCanon"],
            )
            continue
        market.insert(0, "AwayTeam", fx.get("AwayTeam", fx["AwayTeamCanon"]))
        market.insert(0, "HomeTeam", fx.get("HomeTeam", fx["HomeTeamCanon"]))
        market.insert(0, "Date", fx["Date"])
        all_rows.append(market)

    if not all_rows:
        return pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam", "Player", "Team",
                                      "prob_score_1plus", "prob_score_2plus",
                                      "prob_assist_1plus", "prob_goal_or_assist"])
    return pd.concat(all_rows, ignore_index=True)


def generate_betting_recommendations(
    results: pd.DataFrame,
    player_results: pd.DataFrame | None = None,
    min_edge: float = config.VALUE_BET_MIN_EDGE,
    min_confidence: float = 0.65,
) -> pd.DataFrame:
    """
    Recomandări pe mai multe piețe, dintr-un `results` deja generat de
    predict_upcoming() (opțional și `player_results` de la
    predict_player_markets()). NU e sfat financiar — probabilitățile vin
    dintr-un model antrenat pe date istorice limitate; tratează-le ca un
    input, nu ca un verdict.

    DOUĂ tipuri de recomandări, marcate distinct în coloana `Tip` — NU le
    amesteca în cap, sunt calitativ diferite:

    - "VALOARE" — DOAR pentru 1X2, DOAR dacă `results` are
      ImpliedProbHome/Draw/Away (ai dat `odds_csv` la predict_upcoming).
      Edge = probabilitatea modelului minus probabilitatea implicită din
      COTE REALE — aici chiar compari cu piața, e genul de semnal pe care
      backtesting.py îl caută la antrenare.
    - "ÎNCREDERE MODEL" — pentru tot restul (Peste/Sub goluri, BTTS, scor
      exact, marcator/pasator). Acest proiect NU are cote reale de piață
      pentru piețele astea, deci NU e "valoare" în sensul propriu — nu știi
      dacă o casă de pariuri oferă o cotă mai bună sau mai proastă decât
      ar trebui. E doar "modelul e foarte încrezător", un punct de plecare,
      nu un semnal de valoare dovedit împotriva pieței.

    `min_edge` — prag pentru recomandările de tip VALOARE (implicit din
    config.VALUE_BET_MIN_EDGE, la fel ca la backtesting.py).
    `min_confidence` — prag de probabilitate pentru recomandările de tip
    ÎNCREDERE MODEL (implicit 65%).
    """
    rows = []
    has_odds = {"ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway"}.issubset(results.columns)

    for _, row in results.iterrows():
        match_label = f"{row['HomeTeam']} vs {row['AwayTeam']}"

        if has_odds and pd.notna(row.get("ImpliedProbHome")):
            for prob_col, implied_col, pick_label in [
                ("ProbHome", "ImpliedProbHome", f"{row['HomeTeam']} câștigă"),
                ("ProbDraw", "ImpliedProbDraw", "Egal"),
                ("ProbAway", "ImpliedProbAway", f"{row['AwayTeam']} câștigă"),
            ]:
                edge = row[prob_col] - row[implied_col]
                if edge >= min_edge:
                    rows.append({
                        "Meci": match_label, "Piață": "1X2", "Pariu": pick_label,
                        "ProbabilitateModel": row[prob_col], "ProbabilitatePiață": row[implied_col],
                        "Edge": edge, "Tip": "VALOARE",
                    })

        for prob_col, pick_label in [
            ("ProbOver1.5", "Peste 1.5 goluri"), ("ProbOver2.5", "Peste 2.5 goluri"),
            ("ProbOver3.5", "Peste 3.5 goluri"), ("ProbBTTS", "Ambele echipe marchează"),
        ]:
            prob = row.get(prob_col)
            if pd.notna(prob) and prob >= min_confidence:
                rows.append({
                    "Meci": match_label, "Piață": "Goluri", "Pariu": pick_label,
                    "ProbabilitateModel": prob, "ProbabilitatePiață": None,
                    "Edge": None, "Tip": "ÎNCREDERE MODEL",
                })

    if player_results is not None and not player_results.empty:
        for _, row in player_results.iterrows():
            match_label = f"{row['HomeTeam']} vs {row['AwayTeam']}"
            for prob_col, pick_label in [
                ("prob_score_1plus", f"{row['Player']} marchează"),
                ("prob_assist_1plus", f"{row['Player']} pasează decisiv"),
            ]:
                prob = row.get(prob_col)
                if pd.notna(prob) and prob >= min_confidence:
                    rows.append({
                        "Meci": match_label, "Piață": "Marcator/Pasator", "Pariu": pick_label,
                        "ProbabilitateModel": prob, "ProbabilitatePiață": None,
                        "Edge": None, "Tip": "ÎNCREDERE MODEL",
                    })

    if not rows:
        return pd.DataFrame(columns=["Meci", "Piață", "Pariu", "ProbabilitateModel",
                                      "ProbabilitatePiață", "Edge", "Tip"])

    out = pd.DataFrame(rows)
    out["Tip"] = pd.Categorical(out["Tip"], categories=["VALOARE", "ÎNCREDERE MODEL"], ordered=True)
    out["_sort_key"] = out["Edge"].fillna(out["ProbabilitateModel"]).astype(float)
    out = out.sort_values(["Tip", "_sort_key"], ascending=[True, False]).drop(columns="_sort_key").reset_index(drop=True)
    return out


def export_predictions(results: pd.DataFrame, filename: str = "predictii.csv") -> str:
    """
    Salvează `results` (output-ul lui predict_upcoming()) într-un CSV cu o
    coloană `ActualScore` — deja completată automat pentru meciurile pe
    care football-data.org le-a întors ca FINISHED (vezi predict_upcoming),
    goală pentru restul. Completeaz-o manual, format "2-1", pentru
    meciurile fără scor automat, apoi dă fișierul salvat la
    evaluate_predictions() ca să afli acuratețea.

    Pe Colab, declanșează automat descărcarea în browser
    (google.colab.files.download) — pe orice alt mediu, doar salvează
    local, iei fișierul de unde rulezi.
    """
    out = results.copy()
    if "ActualScore" not in out.columns:
        out["ActualScore"] = None
    out.to_csv(filename, index=False)

    try:
        from google.colab import files
        files.download(filename)
        logger.info("Descărcare declanșată: %s", filename)
    except ImportError:
        logger.info("Nu rulezi pe Colab — fișierul e salvat local la %s.", filename)
    return filename


def evaluate_predictions(csv_path: str, actual_score_col: str = "ActualScore") -> dict:
    """
    Citește un CSV exportat de export_predictions() (și completat manual cu
    scoruri reale, coloana ActualScore, format "2-1" sau "2:1") și
    calculează acuratețea — DOAR pe rândurile cu scor completat; restul
    sunt ignorate, nu numărate ca greșeli.

    Calculează:
      - result_accuracy: % din rezultatele H/D/A ghicite corect
      - exact_score_accuracy: % din scorurile exacte ghicite corect
      - brier_score / log_loss: dacă ProbHome/ProbDraw/ProbAway sunt în
        fișier — aceleași formule ca evaluation.py, ca reper de comparat
        cu ce vezi acolo la antrenare.
    """
    df = pd.read_csv(csv_path)
    if actual_score_col not in df.columns:
        raise ValueError(f"Nu găsesc coloana '{actual_score_col}' în {csv_path}.")

    has_score = df[actual_score_col].notna() & (df[actual_score_col].astype(str).str.strip() != "")
    scored = df[has_score].copy()
    if scored.empty:
        raise ValueError(
            f"Nicio linie din {csv_path} nu are '{actual_score_col}' completat — "
            'completează scorurile reale (format "2-1") înainte de a evalua.'
        )

    def _parse_result(score_str):
        try:
            h, a = str(score_str).strip().replace(":", "-").split("-")
            h, a = int(h), int(a)
        except (ValueError, AttributeError):
            return None
        return "H" if h > a else ("A" if h < a else "D")

    scored["ActualResult"] = scored[actual_score_col].apply(_parse_result)
    invalid = scored["ActualResult"].isna()
    if invalid.any():
        logger.warning(
            "%d rânduri au '%s' într-un format neînțeles (aștept \"2-1\"), le ignor: %s",
            invalid.sum(), actual_score_col, scored.loc[invalid, actual_score_col].tolist(),
        )
        scored = scored[~invalid]

    n = len(scored)
    result_correct = int((scored["PredictedResult"] == scored["ActualResult"]).sum())
    scored_str = scored[actual_score_col].astype(str).str.strip().str.replace(":", "-", regex=False)
    predicted_str = scored["PredictedScore"].astype(str).str.strip()
    score_correct = int((predicted_str == scored_str).sum())

    metrics = {
        "n_evaluated": n,
        "result_accuracy": result_correct / n,
        "exact_score_accuracy": score_correct / n,
    }

    print(f"Evaluat pe {n} meciuri cu scor completat (din {len(df)} rânduri în fișier):")
    print(f"  Rezultat corect (H/D/A): {metrics['result_accuracy']:.1%} ({result_correct}/{n})")
    print(f"  Scor exact corect:       {metrics['exact_score_accuracy']:.1%} ({score_correct}/{n})")

    if {"ProbHome", "ProbDraw", "ProbAway"}.issubset(scored.columns):
        classes = ["H", "D", "A"]
        proba = scored[["ProbHome", "ProbDraw", "ProbAway"]].to_numpy()
        y_true = scored["ActualResult"].to_numpy()
        metrics["brier_score"] = multiclass_brier_score(y_true, proba, classes)
        # sklearn.log_loss presupune ordinea ALFABETICĂ a coloanelor
        # INDIFERENT de argumentul `labels` (doar etichetează clasele la
        # output, nu remapează coloanele) -- reordonăm explicit, la fel ca
        # evaluation.py, ca să nu calculăm log-loss-ul pe coloane greșite.
        alpha_classes = sorted(classes)  # ["A", "D", "H"]
        proba_alpha = proba[:, [classes.index(c) for c in alpha_classes]]
        metrics["log_loss"] = float(log_loss(y_true, proba_alpha, labels=alpha_classes))
        print(f"  Brier score:             {metrics['brier_score']:.4f}")
        print(f"  Log-loss:                {metrics['log_loss']:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Prezice meciurile viitoare cu modelul deja antrenat.")
    parser.add_argument("--next", type=int, default=10, help="Câte meciuri viitoare să prezică (implicit 10).")
    parser.add_argument(
        "--league", type=str, default=config.DEFAULT_LEAGUE, choices=list(config.LEAGUES.keys()),
        help="Liga (implicit PL = Premier League). Alte coduri: PD (La Liga), SA (Serie A), "
             "BL1 (Bundesliga), FL1 (Ligue 1) — vezi config.LEAGUES.",
    )
    parser.add_argument(
        "--matchday", type=int, default=None,
        help="Cere direct etapa cu acest număr (ex. 3), în loc de --next. Dacă etapa e deja "
             "jucată, predicția e retrospectivă (Status va fi FINISHED, nu SCHEDULED).",
    )
    parser.add_argument(
        "--source", type=str, default=None, choices=["football_data_org", "api_football", "auto"],
        help="Sursa pentru fixture-uri viitoare (implicit config.FIXTURES_SOURCE = football_data_org). "
             "'auto' încearcă football_data_org, iar dacă eșuează trece automat la api_football.",
    )
    parser.add_argument(
        "--seasons", nargs="+", default=None,
        help="Sezoane recente pt. context de formă/H2H (implicit ultimele 2 din config.TRAIN_SEASONS).",
    )
    parser.add_argument(
        "--odds", type=str, default=None,
        help="CSV opțional cu cote curente: coloane Date,HomeTeamCanon,AwayTeamCanon,AvgH,AvgD,AvgA (sau B365H/D/A).",
    )
    parser.add_argument(
        "--players", action="store_true",
        help="Afișează și marcatori/pasatori oricând per jucător (Understat + scorer_model.py).",
    )
    parser.add_argument(
        "--export", type=str, default=None,
        help="Salvează predicțiile într-un CSV la calea dată (declanșează descărcare pe Colab) "
             "cu o coloană ActualScore de completat manual — vezi evaluate_predictions().",
    )
    parser.add_argument(
        "--evaluate", type=str, default=None,
        help="În loc să prezică, citește un CSV deja exportat (cu ActualScore completat) și "
             "calculează acuratețea — vezi evaluate_predictions().",
    )
    parser.add_argument(
        "--recommend", action="store_true",
        help="Afișează recomandări de pariat (VALOARE la 1X2 dacă ai --odds, ÎNCREDERE MODEL "
             "pentru restul piețelor) — vezi generate_betting_recommendations(). Nu e sfat "
             "financiar.",
    )
    args = parser.parse_args()

    if args.evaluate:
        evaluate_predictions(args.evaluate)
        return

    results = predict_upcoming(
        next_n=args.next, league=args.league, recent_seasons=args.seasons,
        odds_csv=args.odds, matchday=args.matchday, source=args.source,
    )
    pd.set_option("display.width", 120)
    print(results.to_string(index=False))

    player_results = None
    if args.players or args.recommend:
        print("\n--- Marcator / pasator oricând ---")
        player_results = predict_player_markets(
            next_n=args.next, league=args.league, recent_seasons=args.seasons,
            matchday=args.matchday, source=args.source,
        )
        print(player_results.round(3).to_string(index=False))

    if args.recommend:
        print("\n--- Recomandări (NU e sfat financiar) ---")
        recs = generate_betting_recommendations(results, player_results)
        if recs.empty:
            print("Niciun pariu peste pragurile implicite (min_edge/min_confidence) în acest tabel.")
        else:
            print(recs.to_string(index=False))

    if args.export:
        export_predictions(results, filename=args.export)


if __name__ == "__main__":
    main()
