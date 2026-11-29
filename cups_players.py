"""
cups_players.py
===============
Estimare "cine marchează" pentru un meci, din datele de marcatori din openfootball.

Ce știe și ce NU știe (important să fie clar):
  * știe: cine a marcat în fiecare meci din campionatele ENG/ESP/ITA/GER/FRA din sezonul 2025-26
    (și parțial GRE/SCO/TUR 2026-27). NU are minute jucate, titulari, accidentări, suspendări,
    transferuri. Un jucător plecat vara sau accidentat apare totuși în listă, dacă a marcat recent.
  * pentru cluburile fără date de marcatori (Benfica, Ajax, Galatasaray etc.) NU produce nimic --
    mai bine "nu știu" decât un tabel inventat.

Metoda (simplă, deliberat):
    P(jucătorul marchează) = 1 - exp(-λ_echipă * cota_jucătorului)
unde λ_echipă = golurile așteptate ale echipei în acel meci (din modelul Poisson), iar
cota_jucătorului = golurile lui recente (cu pondere descrescătoare în timp, fără autogoluri)
împărțite la golurile recente ale echipei (+ k goluri "necunoscute", ca să nu dea 100% unui
jucător cu 1 gol în 1 meci). Absențele pe care le știi TU (CSV/GUI) scot jucătorul și redistribuie
golurile celorlalți -- asta e o ipoteză de bun-simț, NU e validată pe date.

`backtest_players()` măsoară exact cât de bune sunt aceste probabilități pe un sezon real.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OG_SHARE = 0.03            # ~3% din goluri sunt autogoluri (nu aparțin niciunui marcator din listă)
DEFAULT_HALF_LIFE = 180.0  # zile (ales pe fereastra 2025-11..2026-02, confirmat pe 2026-02..06: vezi README)
DEFAULT_SHRINK_K = 6.0
MIN_TEAM_MATCHES = 3       # sub atât nu avem suficient istoric pentru o cotă


def has_scorer_data(home_scorers, away_scorers, fthg, ftag) -> bool:
    """Meciul are marcatorii înregistrați COMPLET (numărul lor = scorul). Fără asta nu putem folosi meciul
    (altfel un meci fără date ar arăta ca '0 goluri marcate de echipă')."""
    try:
        return len(home_scorers) == int(fthg) and len(away_scorers) == int(ftag)
    except (TypeError, ValueError):
        return False


class PlayerModel:
    def __init__(self, matches: pd.DataFrame, half_life_days: float = DEFAULT_HALF_LIFE,
                 shrink_k: float = DEFAULT_SHRINK_K) -> None:
        self.half_life = half_life_days
        self.k = shrink_k
        self.goals: dict[str, dict[str, list]] = {}       # club -> player -> [(date, kind)]
        self.team_dates: dict[str, list] = {}             # club -> [date] meciuri cu marcatori înregistrați
        self.team_goal_flags: dict[str, list] = {}        # club -> [(date, set(jucători care au marcat))]
        played = matches[matches["Played"] & ~matches["Cancelled"]].sort_values("Date", kind="stable")
        # Un meci 0-0 are listele de marcatori goale ȘI când sursa nu are marcatori deloc. Ca să nu confundăm "n-a marcat
        # nimeni" cu "nu avem date", folosim un meci doar dacă (competiție, sezon) are măcar un marcator înregistrat.
        covered = {(r.Competition, r.Season) for r in played.itertuples(index=False)
                   if (len(r.HomeScorers) + len(r.AwayScorers)) > 0
                   and has_scorer_data(r.HomeScorers, r.AwayScorers, r.FTHG, r.FTAG)}
        for r in played.itertuples(index=False):
            if (r.Competition, r.Season) not in covered:
                continue
            if not has_scorer_data(r.HomeScorers, r.AwayScorers, r.FTHG, r.FTAG):
                continue
            for club, scorers in ((r.HomeId, r.HomeScorers), (r.AwayId, r.AwayScorers)):
                self.team_dates.setdefault(club, []).append(r.Date)
                scored = set()
                for s in scorers:
                    if s.get("kind") == "og":
                        continue                           # autogolul NU e gol al jucătorului
                    self.goals.setdefault(club, {}).setdefault(s["player"], []).append((r.Date, s.get("kind", "goal")))
                    scored.add(s["player"])
                self.team_goal_flags.setdefault(club, []).append((r.Date, scored))

    # ------------------------------------------------------------------
    def has_data(self, club: str, date: pd.Timestamp | None = None) -> bool:
        ds = self.team_dates.get(club, [])
        if date is not None:
            ds = [d for d in ds if d < date]
        return len(ds) >= MIN_TEAM_MATCHES

    def last_data_date(self, club: str):
        ds = self.team_dates.get(club)
        return max(ds) if ds else None

    def scorer_table(self, club: str, date: pd.Timestamp, lam_team: float, absent=(), top: int = 6, weights: dict | None = None) -> pd.DataFrame:
        """Tabel cu cei mai probabili marcatori ai echipei `club` la un meci din `date`, unde echipa are `lam_team`
        goluri așteptate. Folosește DOAR meciuri anterioare lui `date`.  `weights` = {jucător: multiplicator} (ex. 0,3 pentru o rezervă anunțată):
        golurile echipei se redistribuie ca la absenți, deci suma cotelor rămâne aceeași; fără `weights` rezultatul e identic cu cel de dinainte."""
        cols = ["Player", "P_score", "Goals_w", "Share", "Last5_scored", "Pen_taker", "TotalGoals"]
        if not self.has_data(club, date):
            return pd.DataFrame(columns=cols)
        absent_l = {a.strip().lower() for a in absent}
        hl = self.half_life
        wfun = (lambda d: 0.5 ** ((date - d).days / hl)) if np.isfinite(hl) else (lambda d: 1.0)
        per_player = {}
        for p, lst in self.goals.get(club, {}).items():
            gw = sum(wfun(d) for d, _k in lst if d < date)
            if gw > 0:
                per_player[p] = gw
        total_all = sum(per_player.values())
        avail = {p: g for p, g in per_player.items() if p.lower() not in absent_l}
        if weights:
            avail = {p: g * float(weights.get(p, 1.0)) for p, g in avail.items()}
        total_av = sum(avail.values())
        if total_av <= 0:
            return pd.DataFrame(columns=cols)
        # golurile echipei ne-atribuite jucătorilor disponibili (inclusiv ce au dat cei absenți) se redistribuie
        # proporțional -> cotele celor prezenți cresc; k = masă "necunoscută".
        scale = total_all / total_av if total_av > 0 else 1.0
        denom = total_all + self.k
        last5 = [flags for d, flags in self.team_goal_flags.get(club, []) if d < date][-5:]
        lam_nonog = lam_team * (1.0 - OG_SHARE)
        rows = []
        for p, gw in avail.items():
            share = (gw * scale) / denom
            prob = 1.0 - np.exp(-lam_nonog * share)
            pens = sum(1 for d, k in self.goals[club][p] if k == "pen" and d < date)
            rows.append(dict(Player=p, P_score=float(prob), Goals_w=float(gw), Share=float(share),
                             Last5_scored=int(sum(1 for fl in last5 if p in fl)),
                             Pen_taker=bool(pens >= 1), TotalGoals=int(sum(1 for d, _k in self.goals[club][p] if d < date))))
        df = pd.DataFrame(rows).sort_values("P_score", ascending=False).head(top).reset_index(drop=True)
        return df


# ---------------------------------------------------------------------------
# Backtest: cât de bune sunt probabilitățile "jucătorul X marchează"?
# ---------------------------------------------------------------------------
def backtest_players(matches: pd.DataFrame, feat: pd.DataFrame, goal_model, start: str, end: str,
                     half_life_days: float = DEFAULT_HALF_LIFE, shrink_k: float = DEFAULT_SHRINK_K,
                     min_team_matches: int = 8) -> dict:
    """Pentru fiecare echipă-meci din [start, end) din campionate cu marcatori: construiește tabelul din meciurile
    ANTERIOARE (fără scurgeri), folosește λ-ul echipei din `goal_model` (antrenat înainte de `start`), apoi compară
    cu cine a marcat de fapt. Întoarce metrici + tabel de fiabilitate."""
    pm_all = PlayerModel(matches, half_life_days, shrink_k)
    played = matches[matches["Played"] & ~matches["Cancelled"]]
    sel = played[(played["Date"] >= pd.Timestamp(start)) & (played["Date"] < pd.Timestamp(end))
                 & played["Competition"].str.startswith("LEAGUE_")]
    sel = sel[[has_scorer_data(h, a, x, y) for h, a, x, y in zip(sel.HomeScorers, sel.AwayScorers, sel.FTHG, sel.FTAG)]]
    key = feat.set_index(["Date", "HomeId", "AwayId"])
    lam_cache = {}
    cand_p, cand_y = [], []
    top1_hit, top1_p, top3_any, top3_pexp = [], [], [], []
    n_scorers_total = n_scorers_in_cands = 0
    for r in sel.itertuples(index=False):
        k = (r.Date, r.HomeId, r.AwayId)
        if k not in key.index:
            continue
        if k not in lam_cache:
            row = key.loc[[k]].reset_index()
            lam_cache[k] = [float(x[0]) for x in goal_model.expected_goals(row)]
        lam_h, lam_a = lam_cache[k]
        for club, lam, scorers in ((r.HomeId, lam_h, r.HomeScorers), (r.AwayId, lam_a, r.AwayScorers)):
            if sum(1 for d in pm_all.team_dates.get(club, []) if d < r.Date) < min_team_matches:
                continue
            tab = pm_all.scorer_table(club, r.Date, lam, top=50)
            if tab.empty:
                continue
            actual = {s["player"] for s in scorers if s.get("kind") != "og"}
            n_scorers_total += len(actual)
            n_scorers_in_cands += len(actual & set(tab["Player"]))
            y = tab["Player"].isin(actual).to_numpy().astype(float)
            cand_p.extend(tab["P_score"].tolist())
            cand_y.extend(y.tolist())
            top1_hit.append(y[0]); top1_p.append(tab["P_score"].iloc[0])
            t3 = tab.head(3)
            top3_any.append(float(y[:3].max())); top3_pexp.append(1.0 - float(np.prod(1.0 - t3["P_score"].to_numpy())))
    p = np.clip(np.array(cand_p), 1e-6, 1 - 1e-6)
    y = np.array(cand_y)
    base_rate = float(y.mean())
    ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    ll_base = float(-(y * np.log(base_rate) + (1 - y) * np.log(1 - base_rate)).mean())
    rel = []
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, 1.01)]:
        mk = (p >= lo) & (p < hi)
        if mk.sum():
            rel.append(dict(bucket=f"{lo:.1f}-{min(hi, 1):.1f}", n=int(mk.sum()), predicted=float(p[mk].mean()), actual=float(y[mk].mean())))
    return dict(
        team_matches=len(top1_hit), candidates=int(len(p)),
        top1_hit_rate=float(np.mean(top1_hit)), top1_predicted=float(np.mean(top1_p)),
        top3_any_hit_rate=float(np.mean(top3_any)), top3_any_predicted=float(np.mean(top3_pexp)),
        coverage_of_actual_scorers=float(n_scorers_in_cands / max(n_scorers_total, 1)),
        logloss=ll, logloss_constant_baseline=ll_base, mean_p=float(p.mean()), actual_rate=base_rate,
        reliability=rel, half_life=half_life_days, shrink_k=shrink_k,
    )
