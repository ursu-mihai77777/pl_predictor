"""
lineup_experiment.py -- cât ajută să știi cine joacă?  Backtest pe Premier League 2020-21 … 2025-26.

Întrebare: dacă știm, înainte de meci, câți dintre titularii obișnuiți ai unei echipe lipsesc din primul unsprezece (accidentați, suspendați, odihniți),
se schimbă rezultatul față de ce spun deja (a) cotele casei și (b) ratingul Elo?  Răspuns măsurat, nu presupus.

Date (gratuite, GitHub): vaastav/Fantasy-Premier-League, data/<sezon>/gws/merged_gw.csv: pentru fiecare jucător și fiecare etapă: minute, `starts` (din 2022-23),
prețul din joc (`value`, în zecimi de milion; el e o măsură a importanței jucătorului, fixată ÎNAINTE de meci).  Cotele Bet365 și Elo: setul public din
`odds_data` (Matches.csv).

Definiții (totul calculat DOAR din meciurile dinaintea celui evaluat):
  * titular obișnuit = jucător cu ≥ 60 de minute în cel puțin 3 din ultimele 5 meciuri ale echipei;
  * lipsă = titular obișnuit care NU e în primul unsprezece al meciului (`starts` = 1 din 2022-23; pentru 2020-21 și 2021-22, aproximație: ≥ 60 de minute);
  * M = suma prețurilor titularilor obișnuiți absenți / suma prețurilor tuturor titularilor obișnuiți (0 = lot complet, 0,3 = lipsește 30% din «valoarea» primului unsprezece);
    variante: M_att (atacanți + mijlocași), M_def (portar + fundași).
  * din prima parte a fiecărui sezon (etapele 1–5) nu se evaluează: lipsesc ultimele 5 meciuri.

Modele (regresie logistică multinomială, rezultat 1X2): [ref] doar cotele fără marjă (log-rapoarte); [ref + lot] aceleași + M_gazde, M_oaspeți.
La fel cu Elo în loc de cote.  Evaluare: validare încrucișată «un sezon lăsat deoparte» (antrenare pe celelalte, test pe cel lăsat), log-loss mediu și
diferența pe aceleași meciuri cu interval de încredere (bootstrap pe meciuri), plus testul raportului de verosimilități pe tot setul.
Rulezi: python lineup_experiment.py [--out lineup_experiment.json]
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.linear_model import LogisticRegression

import odds_data as od

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
GW_URL = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/{s}/gws/merged_gw.csv"
# nume FPL -> nume din setul de cote
NAME_MAP = {"Man Utd": "Man United", "Spurs": "Tottenham", "Nott'm Forest": "Nott'm Forest", "Sheffield Utd": "Sheffield United"}
MIN_REG_MIN, N_LAST, N_REG = 60, 5, 3
FIRST_EVAL_ROUND = 6
STARTS_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]      # sezoane în care FPL are coloana reală `starts`


def fetch_season(s: str, cache: Path) -> pd.DataFrame:
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / f"gw_{s}.csv"
    if not f.exists():
        with urllib.request.urlopen(GW_URL.format(s=s), timeout=120) as r:
            f.write_bytes(r.read())
    d = pd.read_csv(f, low_memory=False, on_bad_lines="skip")
    d["season"] = s
    return d


def team_match_table(d: pd.DataFrame) -> pd.DataFrame:
    """Un rând pe (echipă, meci): dată, gazdă?, scor, listă de jucători cu minute / titular / poziție / preț."""
    d = d.copy()
    d["date"] = pd.to_datetime(d["kickoff_time"], utc=True).dt.tz_localize(None).dt.normalize()
    d["starts"] = d["starts"] if "starts" in d.columns else np.nan
    # etapele duble: un jucător poate avea 2 rânduri într-o etapă, cu `fixture` diferit: grupăm pe (fixture, echipă)
    rows = []
    for (fx, team), g in d.groupby(["fixture", "team"], sort=False):
        r0 = g.iloc[0]
        rows.append(dict(fixture=fx, team=team, date=r0["date"], was_home=bool(r0["was_home"]), season=r0["season"], GW=int(r0["GW"]),
                         gf=int(r0["team_h_score"] if r0["was_home"] else r0["team_a_score"]), ga=int(r0["team_a_score"] if r0["was_home"] else r0["team_h_score"]),
                         players=list(zip(g["element"], g["minutes"], g["starts"], g["position"], g["value"]))))
    t = pd.DataFrame(rows).sort_values(["team", "date"]).reset_index(drop=True)
    return t


def add_missing_shares(t: pd.DataFrame, n_last: int = N_LAST, n_reg: int = N_REG, use_starts: bool = False) -> pd.DataFrame:
    """M (ponderat cu prețul), M_cnt (fără preț: absenți / titulari obișnuiți), M_att, M_def pentru fiecare (echipă, meci), doar din meciurile ANTERIOARE
    ale aceleiași echipe, în același sezon.  `use_starts`: titular = `starts` = 1 (disponibil din 2022-23); altfel: ≥ 60 de minute."""
    cols = ("M", "M_cnt", "M_att", "M_def", "n_reg", "n_missing")
    out = {k: [] for k in cols}
    idx = []
    for (team, season), g in t.groupby(["team", "season"], sort=False):
        g = g.sort_values("date")
        hist: list[set[int]] = []                          # multimea titularilor din meciurile anterioare
        for i, r in g.iterrows():
            idx.append(i)
            plist = r["players"]
            if use_starts:
                started = {p for p, _, st, _, _ in plist if st == 1}
            else:
                started = {p for p, mnt, _, _, _ in plist if mnt >= MIN_REG_MIN}
            if len(hist) < n_last:
                for k in cols:
                    out[k].append(np.nan if k in ("M", "M_cnt", "M_att", "M_def") else 0)
            else:
                cnt: dict[int, int] = {}
                for h in hist[-n_last:]:
                    for p in h:
                        cnt[p] = cnt.get(p, 0) + 1
                price = {p: v for p, _, _, _, v in plist}
                pos = {p: ps for p, _, _, ps, _ in plist}
                reg = {p for p, c in cnt.items() if c >= n_reg and p in price}
                tot = sum(price[p] for p in reg) or np.nan
                miss = [p for p in reg if p not in started]
                out["M"].append(sum(price[p] for p in miss) / tot)
                out["M_cnt"].append(len(miss) / len(reg) if reg else np.nan)
                out["M_att"].append(sum(price[p] for p in miss if pos[p] in ("MID", "FWD")) / tot)
                out["M_def"].append(sum(price[p] for p in miss if pos[p] in ("GK", "GKP", "DEF")) / tot)
                out["n_reg"].append(len(reg)); out["n_missing"].append(len(miss))
            hist.append(started)
    res = pd.DataFrame(out, index=idx).sort_index()
    return pd.concat([t.drop(columns=["players"]), res], axis=1)


def build_matches(cache: Path, n_last: int = N_LAST, n_reg: int = N_REG, use_starts: bool = False, seasons: list[str] | None = None) -> pd.DataFrame:
    parts = [add_missing_shares(team_match_table(fetch_season(s, cache)), n_last, n_reg, use_starts) for s in (seasons or SEASONS)]
    tm = pd.concat(parts, ignore_index=True)
    tm["team"] = tm["team"].replace(NAME_MAP)
    h = tm[tm.was_home].rename(columns=lambda c: c + "_h" if c not in ("fixture", "season", "date", "GW") else c)
    a = tm[~tm.was_home].rename(columns=lambda c: c + "_a" if c not in ("fixture", "season", "date", "GW") else c)
    m = h.merge(a[["season", "fixture", "team_a", "M_a", "M_cnt_a", "M_att_a", "M_def_a", "n_reg_a", "n_missing_a"]], on=["season", "fixture"])
    m = m.rename(columns={"team_h": "HomeTeam", "team_a": "AwayTeam"})
    return m


def load_odds_elo(cache: Path) -> pd.DataFrame:
    p = od.fetch_matches_odds(str(cache))
    raw = pd.read_csv(p, usecols=["Division", "MatchDate", "HomeTeam", "AwayTeam", "FTHome", "FTAway", "OddHome", "OddDraw", "OddAway", "HomeElo", "AwayElo"])
    raw = raw[raw["Division"] == "E0"].copy()
    raw["date"] = pd.to_datetime(raw["MatchDate"])
    return raw


def join(m: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    # cheia: echipa gazdă + oaspete + data (kickoff UTC vs data locală: acceptăm ±1 zi)
    out = []
    for dd in (0, -1, 1):
        mm = m.copy(); mm["date_k"] = mm["date"] + pd.Timedelta(days=dd)
        out.append(mm.merge(o, left_on=["HomeTeam", "AwayTeam", "date_k"], right_on=["HomeTeam", "AwayTeam", "date"], suffixes=("", "_o")))
    j = pd.concat(out).drop_duplicates(subset=["season", "fixture"])
    return j


def design(j: pd.DataFrame, base: str, lot: bool, split: bool = False, col: str = "M") -> np.ndarray:
    if base == "market":
        P = od.devig(j[["OddHome", "OddDraw", "OddAway"]].to_numpy(float), "power")
        X = np.c_[np.log(P[:, 0] / P[:, 1]), np.log(P[:, 2] / P[:, 1])]
    else:
        X = np.c_[(j["HomeElo"] - j["AwayElo"]) / 100.0]
    if lot:
        if split:
            X = np.c_[X, j["M_att_h"], j["M_def_h"], j["M_att_a"], j["M_def_a"]]
        else:
            X = np.c_[X, j[col + "_h"], j[col + "_a"]]
    return X


def outcome(j: pd.DataFrame) -> np.ndarray:
    return np.where(j["gf_h"] > j["ga_h"], 0, np.where(j["gf_h"] == j["ga_h"], 1, 2))


def fit_ll(X: np.ndarray, y: np.ndarray, Xt: np.ndarray, yt: np.ndarray) -> np.ndarray:
    clf = LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
    P = np.clip(clf.predict_proba(Xt), 1e-9, 1)
    lab = list(clf.classes_)
    return -np.log(P[np.arange(len(yt)), [lab.index(v) for v in yt]])


def cv_compare(j: pd.DataFrame, base: str, split: bool, seed: int = 0, col: str = "M") -> dict:
    y = outcome(j)
    seasons = j["season"].to_numpy()
    X0, X1 = design(j, base, False), design(j, base, True, split, col)
    l0 = np.empty(len(j)); l1 = np.empty(len(j))
    for s in sorted(set(seasons)):
        te = seasons == s
        l0[te] = fit_ll(X0[~te], y[~te], X0[te], y[te])
        l1[te] = fit_ll(X1[~te], y[~te], X1[te], y[te])
    d = l1 - l0
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    # raportul de verosimilități pe tot setul
    def nll(X):
        clf = LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
        P = np.clip(clf.predict_proba(X), 1e-9, 1)
        return -np.log(P[np.arange(len(y)), [list(clf.classes_).index(v) for v in y]]).sum(), clf
    n0, _ = nll(X0); n1, c1 = nll(X1)
    df = (X1.shape[1] - X0.shape[1]) * 2
    lrt = 2 * (n0 - n1)
    return dict(n=int(len(j)), ll_without=float(l0.mean()), ll_with=float(l1.mean()), delta=float(d.mean()), delta_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                lrt=float(lrt), lrt_df=int(df), lrt_p=float(chi2.sf(lrt, df)), coef=np.round(c1.coef_[:, X0.shape[1]:], 3).tolist())


def _report(res: dict, key: str, label: str, r: dict) -> None:
    res[key] = r
    print(f"[{label}, n={r['n']}] log-loss fără lot {r['ll_without']:.5f}, cu lot {r['ll_with']:.5f}, Δ {r['delta']:+.5f} "
          f"IC95 [{r['delta_ci95'][0]:+.5f}, {r['delta_ci95'][1]:+.5f}]; LRT p={r['lrt_p']:.4f} (df {r['lrt_df']}); coef {r['coef']}")


def prepare(m: pd.DataFrame, o: pd.DataFrame) -> pd.DataFrame:
    j = join(m, o)
    need = ["M_h", "M_a", "M_cnt_h", "M_cnt_a", "M_att_h", "M_def_h", "M_att_a", "M_def_a", "HomeElo", "AwayElo", "OddHome", "OddDraw", "OddAway"]
    return j[(j["GW"] >= FIRST_EVAL_ROUND) & j[need].notna().all(axis=1)].reset_index(drop=True)


def main():
    """Analiza CORECTĂ: doar sezoanele cu `starts` real (2022-23 …), «titular» = `starts` = 1.
    CONTROL (scurgere de informație, NU se folosește): «titular» = ≥ 60 de minute JUCATE ÎN MECIUL EVALUAT — minutele depind de ce s-a întâmplat în meci
    (accidentat în minutul 20, cartonaș roșu, schimbat când scorul era decis), deci «lipsa» încorporează rezultatul.  Se arată doar ca avertisment."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=str(Path.home() / "pl_predictor_data" / "lineup_cache"))
    a = ap.parse_args()
    cache = Path(a.cache)
    o = load_odds_elo(cache)
    res: dict = {}
    for tag, use_starts, seasons in (("corect", True, STARTS_SEASONS), ("control_scurgere", False, STARTS_SEASONS)):
        m = build_matches(cache, use_starts=use_starts, seasons=seasons)
        j = prepare(m, o)
        print(f"\n=== {'ANALIZA CORECTĂ (`starts` real)' if use_starts else 'CONTROL CU SCURGERE (minute ≥ 60 în meciul evaluat) — NU SE FOLOSEȘTE'} ===")
        print(f"meciuri FPL: {len(m)}; evaluabile (etapa ≥ {FIRST_EVAL_ROUND}, cu {N_LAST} meciuri anterioare, cu cote): {len(j)}")
        print("M mediu gazde/oaspeți:", round(j.M_h.mean(), 3), round(j.M_a.mean(), 3), "| absenți mediu:", round(j.n_missing_h.mean(), 2), round(j.n_missing_a.mean(), 2))
        for base in ("market", "elo"):
            for split in (False, True):
                _report(res, f"{tag}_{base}{'_att_def' if split else ''}", f"{tag} {base}{' +att/def' if split else ''}", cv_compare(j, base, split))
            if use_starts:                               # variante de definiție (doar pe analiza corectă)
                for nl, nr in ((8, 5), (3, 2)):
                    jv = prepare(build_matches(cache, n_last=nl, n_reg=nr, use_starts=True, seasons=STARTS_SEASONS), o)
                    _report(res, f"{tag}_{base}_last{nl}_reg{nr}", f"{tag} {base} last{nl}/reg≥{nr}", cv_compare(jv, base, False))
                _report(res, f"{tag}_{base}_cnt", f"{tag} {base} (număr, fără preț)", cv_compare(j, base, False, col="M_cnt"))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print("scris", a.out)


if __name__ == "__main__":
    main()
