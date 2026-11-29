"""
Test de fum pentru extensia "top 5 ligi": verifică (cu date sintetice, fără
rețea) că league= se propagă corect prin config/team_mapping/feature_engineering/
modeling — pentru DOUĂ ligi diferite simultan, ca să prindă exact genul de
bug care ar apărea dacă modelul/fișierele unei ligi ar suprascrie altă ligă.
"""
import shutil
import tempfile
import logging

import numpy as np
import pandas as pd

import config
import team_mapping as tm
import feature_engineering as fe
import modeling

logging.disable(logging.CRITICAL)


def make_synthetic_matches(teams, n_rounds=40, seed=0, season="2223"):
    rng = np.random.default_rng(seed)
    n_teams = len(teams)
    strength = {t: rng.uniform(0.8, 2.2) for t in teams}
    rows = []
    start = pd.Timestamp("2022-08-01")
    for rnd in range(n_rounds):
        shuffled = teams.copy()
        rng.shuffle(shuffled)
        for i in range(0, n_teams - (n_teams % 2), 2):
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
                Season=season,
            ))
    return pd.DataFrame(rows).sort_values("Date").reset_index(drop=True)


print("=" * 70)
print("1) config.get_league / căi per-ligă nu se ciocnesc între ele")
print("=" * 70)
tmp_dir = tempfile.mkdtemp()
for code in config.LEAGUES:
    info = config.get_league(code)
    assert info["code"] == code
paths = {code: config.model_path_for(code) for code in config.LEAGUES}
assert len(set(paths.values())) == len(paths), "FAIL: două ligi au ajuns la aceeași cale de model"
print(f"OK — {len(paths)} ligi, {len(set(paths.values()))} căi de model DISTINCTE.\n")

print("=" * 70)
print("2) team_mapping: echipe reale din 2 ligi diferite (PD, SA), scopate corect")
print("=" * 70)
pd_teams = [t for t, info in tm._CANONICAL_TEAMS.items() if info["league"] == "PD"][:12]
sa_teams = [t for t, info in tm._CANONICAL_TEAMS.items() if info["league"] == "SA"][:12]
assert len(pd_teams) == 12 and len(sa_teams) == 12
# nume brute fd_couk pt fiecare, ca să simulăm ce ar veni de la sursă reală
pd_raw_names = [tm._CANONICAL_TEAMS[t]["fd_couk"] for t in pd_teams]
sa_raw_names = [tm._CANONICAL_TEAMS[t]["fd_couk"] for t in sa_teams]
for raw, expected, league in zip(pd_raw_names, pd_teams, ["PD"] * 12):
    got = tm.to_canonical(raw, "fd_couk", league=league)
    assert got == expected, f"FAIL: {raw!r} (PD) -> {got!r}, așteptat {expected!r}"
for raw, expected, league in zip(sa_raw_names, sa_teams, ["SA"] * 12):
    got = tm.to_canonical(raw, "fd_couk", league=league)
    assert got == expected, f"FAIL: {raw!r} (SA) -> {got!r}, așteptat {expected!r}"
print(f"OK — {len(pd_teams)} echipe PD + {len(sa_teams)} echipe SA, toate potrivite exact.\n")

print("=" * 70)
print("3) verify_team_coverage() — raport pe nume brute reale, ambele ligi")
print("=" * 70)
report_pd = tm.verify_team_coverage(pd_raw_names, "fd_couk", "PD")
report_sa = tm.verify_team_coverage(sa_raw_names, "fd_couk", "SA")
assert not report_pd["unmatched"] and not report_sa["unmatched"]
print(f"OK — PD: {len(report_pd['exact'])} exacte, SA: {len(report_sa['exact'])} exacte, 0 nepotrivite.\n")

print("=" * 70)
print("4) feature_engineering + modeling, PENTRU 2 LIGI, modele SEPARATE")
print("=" * 70)
results = {}
for league, teams in [("PD", pd_teams), ("SA", sa_teams)]:
    matches = make_synthetic_matches(teams, seed=hash(league) % 1000)
    empty_elo = pd.DataFrame(columns=["lookup_date", "team_canon", "elo"])
    empty_xg = pd.DataFrame(columns=["date", "team_canon", "opponent_canon", "xg", "xg_against"])
    raw = {"matches": matches, "elo": empty_elo, "xg_understat": empty_xg, "xg_fbref": empty_xg.copy()}

    X, y, meta, feature_cols = fe.build_feature_matrix(raw)
    split = int(len(X) * 0.8)
    X_train, y_train = X.iloc[:split], y.iloc[:split]

    model = modeling.train_final_model(X_train, y_train, params={"n_estimators": 50, "max_depth": 4})
    modeling.save_model(model, feature_cols, league=league,
                         model_path=config.MODEL_DIR / f"_test_model_{league}.joblib",
                         feature_cols_path=config.MODEL_DIR / f"_test_feats_{league}.json")
    results[league] = (model, feature_cols)
    print(f"  {league}: {len(X)} meciuri, {len(feature_cols)} feature-uri, model {type(model).__name__} OK")

# reîncărcăm și verificăm că fiecare ligă își păstrează PROPRIILE feature_cols
reloaded_pd = modeling.load_feature_cols(feature_cols_path=config.MODEL_DIR / "_test_feats_PD.json")
reloaded_sa = modeling.load_feature_cols(feature_cols_path=config.MODEL_DIR / "_test_feats_SA.json")
assert reloaded_pd == results["PD"][1]
assert reloaded_sa == results["SA"][1]
print("OK — cele 2 ligi au modele + feature_columns SEPARATE, reîncărcate corect, fără nicio ciocnire.\n")

# curățenie
for league in ["PD", "SA"]:
    (config.MODEL_DIR / f"_test_model_{league}.joblib").unlink(missing_ok=True)
    (config.MODEL_DIR / f"_test_feats_{league}.json").unlink(missing_ok=True)
shutil.rmtree(tmp_dir, ignore_errors=True)

print("TOATE TESTELE MULTI-LIGĂ AU TRECUT.")
