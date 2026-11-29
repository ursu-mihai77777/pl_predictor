"""
feature_engineering.py
=======================
Toate funcțiile de aici respectă o singură regulă, nenegociabilă pentru date
sportive cronologice: o caracteristică (feature) pentru meciul de azi poate
folosi DOAR informație disponibilă STRICT ÎNAINTE de fluierul de start.
Practic, asta înseamnă `.shift(1)` înainte de orice `.rolling(...)`, și
join-uri pe "ziua anterioară" pentru Elo, niciodată pe ziua meciului.

Ordinea logică:
    meciuri (wide, o linie/meci)
        -> tabel lung echipă-meci (o linie per echipă per meci)
        -> formă rulantă (shift + rolling) pe tabelul lung, inclusiv xG
        -> H2H rulant (shift + rolling), calculat separat, pe perechi de echipe
        -> reatașate la meciuri (wide): Home_*, Away_*
        -> + Elo (join pe ziua anterioară)
        -> + probabilități implicite din cote
        -> + zile de odihnă
        -> matrice finală de features, gata pentru modeling.py
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

import config

logger = logging.getLogger("pl_predictor.feature_engineering")

FORM_STAT_COLS = ["GoalsFor", "GoalsAgainst", "ShotsFor", "ShotsOnTargetFor", "CornersFor", "Points", "xGFor", "xGAgainst"]


# ---------------------------------------------------------------------------
# 1. Meciuri (wide) -> tabel lung echipă-meci
# ---------------------------------------------------------------------------
def to_team_long(matches: pd.DataFrame) -> pd.DataFrame:
    home = matches[[
        "Date", "Season", "HomeTeamCanon", "AwayTeamCanon", "FTHG", "FTAG",
        "HS", "AS", "HST", "AST", "HC", "AC",
    ]].copy()
    home.columns = ["Date", "Season", "Team", "Opponent", "GoalsFor", "GoalsAgainst",
                    "ShotsFor", "ShotsAgainst", "ShotsOnTargetFor", "ShotsOnTargetAgainst",
                    "CornersFor", "CornersAgainst"]
    home["Venue"] = "H"

    away = matches[[
        "Date", "Season", "AwayTeamCanon", "HomeTeamCanon", "FTAG", "FTHG",
        "AS", "HS", "AST", "HST", "AC", "HC",
    ]].copy()
    away.columns = home.columns[:-1].tolist() + []
    away.columns = ["Date", "Season", "Team", "Opponent", "GoalsFor", "GoalsAgainst",
                    "ShotsFor", "ShotsAgainst", "ShotsOnTargetFor", "ShotsOnTargetAgainst",
                    "CornersFor", "CornersAgainst"]
    away["Venue"] = "A"

    long = pd.concat([home, away], ignore_index=True).sort_values(["Team", "Date"]).reset_index(drop=True)
    long["Points"] = np.select(
        [long["GoalsFor"] > long["GoalsAgainst"], long["GoalsFor"] == long["GoalsAgainst"]],
        [3, 1], default=0,
    )
    return long


def merge_xg_into_team_long(
    team_long: pd.DataFrame,
    xg_understat: pd.DataFrame,
    xg_fbref: pd.DataFrame,
    tolerance_days: int = 2,
) -> pd.DataFrame:
    """
    Atașează xG (for/against) la fiecare rând echipă-meci. Merge pe cea mai
    apropiată dată în limita `tolerance_days` per echipă (nu merge exact pe
    dată, pentru că meciuri amânate/reprogramate pot avea o dată ușor diferită
    între football-data.co.uk și Understat/FBref). Understat are prioritate;
    FBref completează doar rândurile care au rămas fără xG.
    """
    out = team_long.sort_values("Date").reset_index(drop=True)
    out["xGFor"] = np.nan
    out["xGAgainst"] = np.nan

    for src_name, src in [("understat", xg_understat), ("fbref", xg_fbref)]:
        if src is None or src.empty:
            continue
        src = src.sort_values("date").reset_index(drop=True)
        merged_any = 0
        for team, grp_idx in out.groupby("Team").groups.items():
            team_rows = out.loc[grp_idx].sort_values("Date")
            team_src = src[src["team_canon"] == team].sort_values("date")
            if team_src.empty:
                continue
            matched = pd.merge_asof(
                team_rows[["Date"]], team_src[["date", "xg", "xg_against"]],
                left_on="Date", right_on="date",
                direction="nearest", tolerance=pd.Timedelta(days=tolerance_days),
            )
            fill_mask = out.loc[team_rows.index, "xGFor"].isna() & matched["xg"].notna().values
            out.loc[team_rows.index[fill_mask.values], "xGFor"] = matched.loc[fill_mask.values, "xg"].values
            out.loc[team_rows.index[fill_mask.values], "xGAgainst"] = matched.loc[fill_mask.values, "xg_against"].values
            merged_any += int(fill_mask.values.sum())
        logger.info("xG din %s: completate %d rânduri echipă-meci suplimentare", src_name, merged_any)

    coverage = out["xGFor"].notna().mean()
    logger.info("Acoperire xG finală: %.1f%% din rândurile echipă-meci", 100 * coverage)
    return out


# ---------------------------------------------------------------------------
# 2. Formă rulantă (shift + rolling -> fără scurgere de informație)
# ---------------------------------------------------------------------------
def add_rolling_form(team_long: pd.DataFrame, window: int = config.ROLLING_FORM_WINDOW) -> pd.DataFrame:
    out = team_long.sort_values(["Team", "Date"]).reset_index(drop=True)
    for col in FORM_STAT_COLS:
        if col not in out.columns:
            continue
        out[f"Form_{col}"] = out.groupby("Team")[col].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
    # trend: formă recentă vs. formă din fereastra anterioară (aceleiași lungimi)
    out["Form_Trend"] = out.groupby("Team")["Points"].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        - s.shift(1 + window).rolling(window, min_periods=1).mean()
    ).fillna(0)
    # zile de odihnă față de meciul anterior AL ACELEIAȘI ECHIPE (orice competiție
    # nu avem, dar cel puțin campionatul îl acoperă integral din football-data.co.uk)
    out["RestDays"] = out.groupby("Team")["Date"].diff().dt.days
    return out


def get_form_columns(team_long: pd.DataFrame) -> list[str]:
    return [c for c in team_long.columns if c.startswith("Form_")] + ["RestDays"]


def merge_form_into_matches(matches: pd.DataFrame, team_long: pd.DataFrame) -> pd.DataFrame:
    form_cols = get_form_columns(team_long)
    home_form = team_long.loc[team_long["Venue"] == "H", ["Date", "Team"] + form_cols].copy()
    home_form.columns = ["Date", "HomeTeamCanon"] + [f"Home_{c}" for c in form_cols]
    away_form = team_long.loc[team_long["Venue"] == "A", ["Date", "Team"] + form_cols].copy()
    away_form.columns = ["Date", "AwayTeamCanon"] + [f"Away_{c}" for c in form_cols]

    out = matches.merge(home_form, on=["Date", "HomeTeamCanon"], how="left")
    out = out.merge(away_form, on=["Date", "AwayTeamCanon"], how="left")
    return out


# ---------------------------------------------------------------------------
# 3. Cap la cap (H2H) — rulant, per pereche de echipe, fără scurgere
# ---------------------------------------------------------------------------
def compute_h2h_features(matches: pd.DataFrame, lookback: int = config.H2H_LOOKBACK_MATCHES) -> pd.DataFrame:
    home_persp = matches[["Date", "HomeTeamCanon", "AwayTeamCanon", "FTHG", "FTAG"]].copy()
    home_persp.columns = ["Date", "Team", "Opponent", "GoalsFor", "GoalsAgainst"]
    away_persp = matches[["Date", "AwayTeamCanon", "HomeTeamCanon", "FTAG", "FTHG"]].copy()
    away_persp.columns = ["Date", "Team", "Opponent", "GoalsFor", "GoalsAgainst"]

    long = pd.concat([home_persp, away_persp], ignore_index=True).sort_values(["Team", "Opponent", "Date"]).reset_index(drop=True)
    long["Points"] = np.select(
        [long["GoalsFor"] > long["GoalsAgainst"], long["GoalsFor"] == long["GoalsAgainst"]],
        [3, 1], default=0,
    )
    grp = long.groupby(["Team", "Opponent"], sort=False)

    # câte confruntări directe STRICT ANTERIOARE există deja (0 la prima întâlnire)
    long["H2H_PriorMeetings"] = grp.cumcount()
    long["H2H_WinRate"] = grp["Points"].transform(
        lambda s: s.shift(1).rolling(lookback, min_periods=1).apply(lambda w: np.mean(w == 3), raw=True)
    )
    goal_diff = long["GoalsFor"] - long["GoalsAgainst"]
    long["H2H_AvgGoalDiff"] = goal_diff.groupby([long["Team"], long["Opponent"]]).transform(
        lambda s: s.shift(1).rolling(lookback, min_periods=1).mean()
    )

    h2h_cols = ["H2H_PriorMeetings", "H2H_WinRate", "H2H_AvgGoalDiff"]
    lookup = long[["Date", "Team", "Opponent"] + h2h_cols].rename(
        columns={"Team": "HomeTeamCanon", "Opponent": "AwayTeamCanon"}
    )
    out = matches.merge(lookup, on=["Date", "HomeTeamCanon", "AwayTeamCanon"], how="left")
    out[h2h_cols] = out[h2h_cols].fillna({"H2H_PriorMeetings": 0, "H2H_WinRate": 0.5, "H2H_AvgGoalDiff": 0.0})
    return out


# ---------------------------------------------------------------------------
# 4. Elo — join pe ziua anterioară meciului
# ---------------------------------------------------------------------------
def attach_elo_features(matches: pd.DataFrame, elo_long: pd.DataFrame, lag_days: int = config.ELO_LOOKUP_LAG_DAYS) -> pd.DataFrame:
    out = matches.copy()
    out["_lookup_date"] = out["Date"] - pd.Timedelta(days=lag_days)

    # Deduplicăm PE CHEIE (lookup_date, team_canon) înainte de merge, nu
    # doar pe rândul întreg — dacă elo_long vine din concatenarea a două
    # fetch-uri separate (istoric + "Elo specific pentru fixture-urile
    # viitoare", vezi inference.py) care se suprapun pe aceeași dată pentru
    # aceeași echipă cu o valoare ușor diferită, un .drop_duplicates() pe
    # rândul întreg NU le-ar prinde -- rămân două rânduri cu aceeași cheie,
    # merge-ul devine unu-la-mai-multe, DUPLICĂ rânduri din `out`, și strică
    # alinierea indexului mai departe în build_inference_features (exact
    # eroarea "Unalignable boolean Series" raportată). Păstrăm ultima
    # apariție (probabil cea mai recentă/relevantă dacă sunt două surse).
    elo_long = elo_long.drop_duplicates(subset=["lookup_date", "team_canon"], keep="last")

    elo_home = elo_long.rename(columns={"lookup_date": "_lookup_date", "team_canon": "HomeTeamCanon", "elo": "HomeElo"})
    elo_away = elo_long.rename(columns={"lookup_date": "_lookup_date", "team_canon": "AwayTeamCanon", "elo": "AwayElo"})

    out = out.merge(elo_home, on=["_lookup_date", "HomeTeamCanon"], how="left")
    out = out.merge(elo_away, on=["_lookup_date", "AwayTeamCanon"], how="left")
    out["EloDiff"] = out["HomeElo"] - out["AwayElo"]
    out = out.drop(columns=["_lookup_date"])

    missing = out["HomeElo"].isna().sum() + out["AwayElo"].isna().sum()
    if missing:
        logger.warning(
            "%d valori Elo lipsă (echipe/dați nepotrivite) — vezi team_mapping "
            "dacă lipsesc sistematic pentru o echipă anume.", missing,
        )
    return out


# ---------------------------------------------------------------------------
# 5. Cote -> probabilități implicite (fără marja casei)
# ---------------------------------------------------------------------------
def add_odds_features(matches: pd.DataFrame) -> pd.DataFrame:
    out = matches.copy()
    primary, fallback = config.ODDS_COLS_PRIMARY, config.ODDS_COLS_FALLBACK

    for outcome in ["H", "D", "A"]:
        p_col, f_col = primary[outcome], fallback[outcome]
        if p_col not in out.columns:
            out[p_col] = np.nan
        if f_col not in out.columns:
            out[f_col] = np.nan
        out[f"_odds_{outcome}"] = out[p_col].fillna(out[f_col])

    inv = 1 / out[["_odds_H", "_odds_D", "_odds_A"]]
    overround = inv.sum(axis=1)
    out["ImpliedProbHome"] = inv["_odds_H"] / overround
    out["ImpliedProbDraw"] = inv["_odds_D"] / overround
    out["ImpliedProbAway"] = inv["_odds_A"] / overround
    out["Overround"] = overround - 1  # marja casei de pariuri, informativ

    out = out.drop(columns=["_odds_H", "_odds_D", "_odds_A"])
    return out


def odds_to_implied_probs(odds_h: float, odds_d: float, odds_a: float) -> tuple[float, float, float]:
    """Utilitar folosit și de backtesting.py/inference.py pentru un singur meci."""
    inv_h, inv_d, inv_a = 1 / odds_h, 1 / odds_d, 1 / odds_a
    overround = inv_h + inv_d + inv_a
    return inv_h / overround, inv_d / overround, inv_a / overround


# ---------------------------------------------------------------------------
# 6. Orchestrare — de la sursele brute la matricea finală de features
# ---------------------------------------------------------------------------
FEATURE_COLS_BASE = [
    "HomeElo", "AwayElo", "EloDiff",
    "ImpliedProbHome", "ImpliedProbDraw", "ImpliedProbAway",
    "H2H_WinRate", "H2H_AvgGoalDiff", "H2H_PriorMeetings",
]


def _select_available_feature_cols(
    df: pd.DataFrame, candidate_cols: list[str], min_coverage: float = config.FEATURE_MIN_COVERAGE,
) -> tuple[list[str], list[str]]:
    """
    Alege, DINAMIC, care coloane candidate chiar au date, în loc să presupună
    că toate sunt mereu disponibile.

    Motivul: dacă o sursă e dezactivată (`fetch_elo=False`) sau blocată la
    rulare (rate-limit/Cloudflare pe un IP de cloud, ex. Colab/Kaggle),
    coloanele ei ies 100% NaN. Dacă le-am lăsa în lista de features și am
    aplica `dropna` pe toată lista, `dropna` ar șterge TOATE rândurile (orice
    rând are cel puțin o coloană complet goală) — exact modul în care un
    dataset de mii de meciuri ajunge la 0 rânduri și Optuna crapă la
    TimeSeriesSplit. Aici eliminăm din listă doar coloana afectată, nu
    rândurile.

    O coloană parțial goală (ex. primele meciuri ale unei echipe, fără
    istoric suficient pentru formă/H2H) e cu totul altceva — aia e o
    limitare reală de "cold start", nu o sursă dezactivată, și rândurile
    respective TOT trebuie eliminate mai jos, prin dropna pe coloanele
    păstrate. `min_coverage` (implicit din config, 5%) e pragul care separă
    "sursă indisponibilă" de "cold start normal".

    Returnează (coloane_păstrate, coloane_eliminate).
    """
    kept, dropped = [], []
    for col in candidate_cols:
        coverage = df[col].notna().mean() if col in df.columns else 0.0
        if coverage < min_coverage:
            dropped.append(col)
        else:
            kept.append(col)

    if dropped:
        logger.warning(
            "Feature-uri EXCLUSE din model — sursă lipsă/dezactivată/blocată "
            "(acoperire sub %.0f%%): %s. Antrenez modelul doar pe restul "
            "feature-urilor disponibile; lista exactă se salvează în "
            "feature_columns.json ca inference.py să folosească identic ce "
            "s-a antrenat.",
            min_coverage * 100, ", ".join(dropped),
        )
    return kept, dropped


def build_feature_matrix(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str]]:
    """
    Intrare: dict-ul întors de data_ingestion.build_raw_dataset().
    Ieșire:
        X          — matricea de features (numerică, gata pentru model)
        y          — țintă, "H"/"D"/"A"
        meta       — Date, HomeTeam, AwayTeam, coloane de cote brute (pentru
                     backtesting/afișare — NU intră în X)
        FEATURE_COLS — lista ordonată de coloane din X, ce s-au folosit
                     ÎN REALITATE (poate fi mai scurtă decât teoretic, dacă
                     Elo/xG au fost dezactivate sau indisponibile) — aceeași
                     listă trebuie folosită și de modeling.py și inference.py.
    """
    matches = raw["matches"]

    team_long = to_team_long(matches)
    team_long = merge_xg_into_team_long(team_long, raw.get("xg_understat"), raw.get("xg_fbref"))
    team_long = add_rolling_form(team_long)

    enriched = merge_form_into_matches(matches, team_long)
    enriched = compute_h2h_features(enriched)
    enriched = attach_elo_features(enriched, raw["elo"])
    enriched = add_odds_features(enriched)

    form_cols = [c for c in enriched.columns if c.startswith("Home_Form_") or c.startswith("Away_Form_")]
    rest_cols = ["Home_RestDays", "Away_RestDays"]
    candidate_cols = FEATURE_COLS_BASE + form_cols + [c for c in rest_cols if c in enriched.columns]

    feature_cols, dropped_cols = _select_available_feature_cols(enriched, candidate_cols)
    if not feature_cols:
        raise RuntimeError(
            "Nicio coloană de features nu are date suficiente — toate sursele "
            "par indisponibile deodată. Verifică load_fd_couk_history (asta "
            "chiar trebuie să meargă mereu, e baza) și, dacă Elo/xG erau "
            "activate, verifică log-urile ClubElo/Understat/FBref de mai sus."
        )

    before = len(enriched)
    enriched = enriched.dropna(subset=feature_cols + ["FTR"]).sort_values("Date").reset_index(drop=True)

    if len(enriched) == 0:
        raise RuntimeError(
            f"0 meciuri rămase după curățare, deși aceste coloane au date: "
            f"{feature_cols}. Cel mai probabil team_mapping nu potrivește "
            "corect numele echipelor din football-data.co.uk cu cele din "
            "soccerdata pentru O ANUME echipă, sistematic — verifică warning-urile "
            "de mai sus pentru 'Nume necunoscut'."
        )

    logger.info(
        "Matrice de features: %d/%d meciuri păstrate | %d/%d feature-uri active%s.",
        len(enriched), before, len(feature_cols), len(candidate_cols),
        f" (excluse: {dropped_cols})" if dropped_cols else "",
    )

    X = enriched[feature_cols].astype(float)
    y = enriched["FTR"]
    meta_cols = ["Date", "HomeTeam", "AwayTeam", "HomeTeamCanon", "AwayTeamCanon", "FTHG", "FTAG"]
    meta_cols += [c for c in config.ODDS_COLS_ALL_CANDIDATES if c in enriched.columns]
    meta = enriched[meta_cols]

    return X, y, meta, feature_cols


# ---------------------------------------------------------------------------
# 7. Orchestrare — varianta de INFERENȚĂ (meciuri viitoare, fără FTR)
# ---------------------------------------------------------------------------
_INFERENCE_BASE_COLS = [
    "Date", "Season", "HomeTeamCanon", "AwayTeamCanon", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "HS", "AS", "HST", "AST", "HC", "AC",
]


def build_inference_features(
    raw: dict[str, pd.DataFrame],
    fixtures: pd.DataFrame,
    odds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Varianta de INFERENȚĂ a build_feature_matrix(): în loc de meciuri deja
    jucate cu FTR cunoscut (țintă de antrenare), primește meciuri VIITOARE
    (din data_ingestion.fetch_upcoming_fixtures) și calculează pentru ele
    EXACT aceleași feature-uri ca la antrenare — reutilizând direct
    to_team_long / merge_xg_into_team_long / add_rolling_form /
    merge_form_into_matches / compute_h2h_features / attach_elo_features /
    add_odds_features, neschimbate. build_feature_matrix nu poate fi
    refolosită direct aici: face `dropna(subset=[...,"FTR"])`, care ar
    arunca exact rândurile pe care vrem să le prezicem.

    Meciurile viitoare sunt atașate ca rânduri "placeholder" (fără scor) la
    finalul istoricului fiecărei echipe — add_rolling_form (shift + rolling,
    neschimbată) le calculează automat forma "de dinaintea" fluierului de
    start, la fel ca pentru orice meci real următor.

    Parametri
    ---------
    raw : dict cu aceeași formă ca data_ingestion.build_raw_dataset() —
        raw["matches"] TREBUIE să fie meciuri deja jucate (istoric recent e
        suficient: doar ultimele ROLLING_FORM_WINDOW/H2H_LOOKBACK_MATCHES
        meciuri ale fiecărei echipe contează efectiv).
    fixtures : DataFrame din data_ingestion.fetch_upcoming_fixtures(), cu
        cel puțin ["Date", "HomeTeamCanon", "AwayTeamCanon"].
    odds : opțional — cote curente pentru fixture-urile viitoare (aceleași
        coloane ca în config.ODDS_COLS_ALL_CANDIDATES, plus Date/
        HomeTeamCanon/AwayTeamCanon pentru a le asocia cu fixture-ul
        corect). API-Football (sursa de fixture-uri viitoare din acest
        proiect) NU oferă cote de pariere pe planul de bază, deci acestea
        trebuie furnizate separat dacă vrei ImpliedProbHome/Draw/Away
        completate pentru meciurile viitoare (una dintre feature-urile
        din FEATURE_COLS_BASE). Fără `odds`, aceste coloane rămân NaN —
        modelul LightGBM/XGBoost le tratează nativ, deci predicția tot
        rulează, doar fără semnalul de piață.

    Notă onestă: dacă `fixtures` conține DOUĂ meciuri viitoare între
    ACEEAȘI pereche de echipe (posibil doar dacă ceri un `next_n` foarte
    mare, peste tot turul retur), H2H pentru al doilea nu exclude
    rezultatul (necunoscut) al primului din fereastra de calcul — limitare
    minoră, acceptată explicit, ca să nu atingem compute_h2h_features.

    Returnează un DataFrame cu un rând per fixture viitor, incluzând toate
    coloanele intermediare (Home_Form_*, Away_Form_*, H2H_*, Elo*,
    ImpliedProb*) — vezi align_features_to_model() pentru alinierea la
    feature_columns.json înainte de model.predict_proba().
    """
    historical = raw["matches"]
    if fixtures.empty:
        raise ValueError(
            "`fixtures` e gol — nu am ce prezice. Rulează întâi "
            "data_ingestion.fetch_upcoming_fixtures()."
        )

    fixtures = fixtures.copy()
    fixtures["Date"] = pd.to_datetime(fixtures["Date"]).dt.normalize()
    if "HomeTeam" not in fixtures.columns:
        fixtures["HomeTeam"] = fixtures["HomeTeamCanon"]
    if "AwayTeam" not in fixtures.columns:
        fixtures["AwayTeam"] = fixtures["AwayTeamCanon"]

    if odds is not None and not odds.empty:
        odds = odds.copy()
        odds["Date"] = pd.to_datetime(odds["Date"]).dt.normalize()
        present_odds_cols = [c for c in config.ODDS_COLS_ALL_CANDIDATES if c in odds.columns]
        fixtures = fixtures.merge(
            odds[["Date", "HomeTeamCanon", "AwayTeamCanon"] + present_odds_cols],
            on=["Date", "HomeTeamCanon", "AwayTeamCanon"], how="left",
        )

    historical_slice = historical.reindex(columns=_INFERENCE_BASE_COLS)
    future_odds_cols = [c for c in config.ODDS_COLS_ALL_CANDIDATES if c in fixtures.columns]
    future_slice = fixtures.reindex(columns=_INFERENCE_BASE_COLS + future_odds_cols)

    # Dacă un fixture cerut (ex. o etapă deja jucată, via matchday=N) apare
    # DEJA în istoric (football-data.co.uk/.org a prins between timp
    # rezultatul real), am avea același meci de DOUĂ ori în `combined` — o
    # dată ca istoric (scor real, is_future=False) și o dată ca placeholder
    # de prezis (fără scor, is_future=True). Fără să eliminăm duplicatul,
    # to_team_long dublează rândurile acelei perechi (dată, echipă), merge-
    # urile ulterioare (formă/H2H/Elo) devin unu-la-mai-multe, iar
    # `is_future` nu se mai aliniază cu `enriched` mai jos ("Unalignable
    # boolean Series"). Păstrăm placeholder-ul (ca să-l prezicem fără
    # scurgere de date din propriul lui rezultat în forma calculată),
    # eliminăm copia din istoric.
    # O echipă NU poate juca de două ori în aceeași zi calendaristică — dacă
    # un fixture cerut (ex. o etapă deja jucată, via matchday=N) are o
    # echipă (acasă SAU oaspete) care apare DEJA în istoric pe ACEEAȘI
    # dată, e garantat aceeași informație dublată (fie exact același meci,
    # fie istoricul a prins deja rezultatul pe un flux diferit). O
    # potrivire exactă pe tripletă (dată, gazdă, oaspete) NU prinde toate
    # cazurile — dacă doar UNA din echipe coincide pe acea dată (adversarul
    # înregistrat diferă, ex. printr-o eroare de date sau o suprapunere
    # parțială), team_long tot ajunge cu DOUĂ rânduri pentru (dată, acea
    # echipă, teren), iar merge_form_into_matches (merge pe (Date,
    # TeamCanon)) devine unu-la-mai-multe -> "Unalignable boolean Series"
    # mai departe. Verificăm ambele echipe, separat, pe (Date, TeamCanon).
    future_team_dates = pd.concat([
        future_slice[["Date", "HomeTeamCanon"]].rename(columns={"HomeTeamCanon": "TeamCanon"}),
        future_slice[["Date", "AwayTeamCanon"]].rename(columns={"AwayTeamCanon": "TeamCanon"}),
    ], ignore_index=True).drop_duplicates()

    hist_home_dup = historical_slice.merge(
        future_team_dates.rename(columns={"TeamCanon": "HomeTeamCanon"}).assign(_dup=True),
        on=["Date", "HomeTeamCanon"], how="left",
    )["_dup"].fillna(False).astype(bool)
    hist_away_dup = historical_slice.merge(
        future_team_dates.rename(columns={"TeamCanon": "AwayTeamCanon"}).assign(_dup=True),
        on=["Date", "AwayTeamCanon"], how="left",
    )["_dup"].fillna(False).astype(bool)
    is_dup_in_history = (hist_home_dup | hist_away_dup).values

    n_dup = int(is_dup_in_history.sum())
    if n_dup:
        logger.info(
            "%d meci(uri) din istoric au o echipă care apare și într-un fixture cerut, pe "
            "aceeași dată (probabil o etapă deja jucată) — folosesc placeholder-ul, nu copia "
            "din istoric, ca predicția să nu-și vadă propriul rezultat.", n_dup,
        )
    historical_slice = historical_slice.loc[~is_dup_in_history].reset_index(drop=True)

    combined = pd.concat([historical_slice, future_slice], ignore_index=True, sort=False)
    combined = combined.sort_values("Date").reset_index(drop=True)
    is_future = combined["FTHG"].isna() & combined["FTAG"].isna()

    team_long = to_team_long(combined)
    team_long = merge_xg_into_team_long(team_long, raw.get("xg_understat"), raw.get("xg_fbref"))
    # Meciurile viitoare nu au scor -> to_team_long le dă automat Points=0
    # (np.select cade pe ramura implicită la comparații cu NaN). Corectăm la
    # NaN aici — .rolling(...).mean() ignoră NaN, dar NU ignoră un 0 fals —
    # ca forma unui AL DOILEA fixture viitor al aceleiași echipe din același
    # batch (ex. ceri 2 etape înainte) să nu fie "poluată" de rezultatul
    # inventat al primului.
    team_long.loc[team_long["GoalsFor"].isna(), "Points"] = np.nan
    team_long = add_rolling_form(team_long)

    enriched = merge_form_into_matches(combined, team_long)
    enriched = compute_h2h_features(enriched)
    enriched = attach_elo_features(enriched, raw["elo"])
    enriched = add_odds_features(enriched)

    # Recalculăm is_future din `enriched` însuși, nu din `combined` de mai
    # sus — dacă vreun merge din lanțul de enrichire (formă/H2H/Elo/cote) ar
    # schimba vreodată numărul de rânduri (ex. o cheie duplicată scăpată
    # altundeva), o mască boolean "învechită" din `combined` ar arunca
    # "Unalignable boolean Series" la `.loc[is_future]` mai jos — recalculul
    # aici garantează alinierea prin construcție, indiferent de cauză.
    is_future = enriched["FTHG"].isna() & enriched["FTAG"].isna()
    future_enriched = enriched.loc[is_future].sort_values("Date").reset_index(drop=True)
    if future_enriched.empty:
        raise RuntimeError(
            "Niciun rând din `fixtures` nu a supraviețuit combinării cu istoricul — "
            "verifică dacă HomeTeamCanon/AwayTeamCanon din fixtures se potrivesc cu "
            "cele din raw['matches'] (același team_mapping)."
        )
    return future_enriched


def align_features_to_model(features: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """
    "Aliniază dinamic" un tabel de features noi (ex. din
    build_inference_features) la EXACT coloanele/ordinea cu care a fost
    antrenat modelul (feature_columns.json, încărcat via
    modeling.load_feature_cols) — necesar pentru că `feature_cols`
    ÎNREGISTRATĂ la antrenare poate fi mai scurtă decât teoretic (dacă
    Elo/xG erau indisponibile atunci), sau invers, o sursă poate lipsi
    acum deși era disponibilă la antrenare.

    Coloanele lipsă devin NaN — LightGBM/XGBoost tratează NaN nativ (vezi
    modeling.py), deci NU trebuie imputat manual aici, doar aliniat setul/
    ordinea de coloane. Coloanele în plus (nefolosite la antrenare) sunt
    ignorate.
    """
    missing = [c for c in feature_cols if c not in features.columns]
    if missing:
        logger.warning(
            "Feature-uri lipsă la inferență (prezente la antrenare, absente "
            "acum): %s — modelul le va trata ca NaN.", missing,
        )
    return features.reindex(columns=feature_cols).astype(float)
