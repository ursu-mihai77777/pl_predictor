"""Date sintetice pentru testele statisticilor de meci (nu e un test): meciuri cu efecte de echipă cunoscute, în formatul `odds_data.load_matches_odds`."""
import numpy as np
import pandas as pd

MEANS = {"corners": (5.5, 4.4), "yellow": (2.0, 2.3), "red": (0.08, 0.10), "target": (4.8, 3.9), "shots": (13.5, 11.2), "fouls": (12.5, 12.0)}
R = 64.0


def nbin(rng, mean, r=R):
    return rng.negative_binomial(r, r / (r + mean))


def make_history(ids, n=2600, start="2021-08-10", end="2026-10-10", seed=5, comp="LEAGUE_ENG", team_sd=0.18):
    """`ids`: identificatorii echipelor (registru). Fiecare echipă are, pentru fiecare statistică, un efect de atac și unul de apărare (log-normal). Întoarce (frame, efecte)."""
    rng = np.random.default_rng(seed)
    k = len(ids)
    eff = {s: (np.exp(rng.normal(0, team_sd, k)), np.exp(rng.normal(0, team_sd * 0.7, k))) for s in ("corners", "yellow", "target", "shots", "fouls")}
    days = np.sort(rng.integers(0, (pd.Timestamp(end) - pd.Timestamp(start)).days, n))
    rows = []
    for dd in days:
        i, j = rng.choice(k, 2, replace=False)
        row = dict(Date=pd.Timestamp(start) + pd.Timedelta(days=int(dd)), Competition=comp, HomeId=ids[i], AwayId=ids[j])
        for s, key in (("corners", "Corners"), ("yellow", "Yellow"), ("target", "Target"), ("shots", "Shots"), ("fouls", "Fouls")):
            F, A = eff[s]
            row[f"Home{key}"] = float(nbin(rng, MEANS[s][0] * F[i] * A[j]))
            row[f"Away{key}"] = float(nbin(rng, MEANS[s][1] * F[j] * A[i]))
        row["HomeRed"], row["AwayRed"] = float(rng.poisson(MEANS["red"][0])), float(rng.poisson(MEANS["red"][1]))
        row["FTHome"], row["FTAway"] = float(rng.poisson(1.5)), float(rng.poisson(1.2))
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in ("oh", "od", "oa", "o_over", "o_under", "mh", "md", "ma", "margin", "mo"):
        df[c] = np.nan
    return df, eff
