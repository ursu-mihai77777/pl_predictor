"""
cups_exotics.py -- evenimente «neobișnuite» (Peste 3.5 goluri, 0-0, victorie la 2+ goluri diferență, victorie fără gol primit,
combinate...) calculate din matricea de scor Poisson/Dixon-Coles a fiecărui meci, plus backtest-ul lor.

Toate piețele sunt DOAR sume peste celule ale aceleiași matrice (cea din care vin și «Peste/Sub 2.5» și «ambele marchează»), deci
sunt consistente între ele. Nu sunt calibrate pe cote: probabilitatea lor a fost verificată doar contra frecvenței reale a
evenimentului (walk-forward, vezi `evaluate_exotics`), nu contra pieței.

Atenție: probabilitățile 1X2 afișate în interfață sunt un amestec (75% regresie logistică + 25% Poisson); piețele de aici vin doar
din partea Poisson/Dixon-Coles, deci cele legate de rezultat (victorie la 2+, victorie fără gol primit) pot diferi cu câteva puncte
de procentele 1X2 de sus.

Funcții pure: le folosesc și interfața (cups_gui) și backtest-ul (_check_real_cups_data.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import cups_model as cm

MAX_GOALS = 8                      # matricea e 9x9 (0..8 goluri pe echipă); restul probabilității e neglijabil și renormalizat


def _t(h, a):
    return h + a


# id -> (grup, etichetă, funcția evenimentului pe (goluri_gazde, goluri_oaspeți), fără «banalele» Peste/Sub 2.5 și BTTS)
_DEFS: list[tuple[str, str, str, object]] = [
    ("under_0.5", "Goluri în meci", "Sub 0.5 goluri (0-0)", lambda h, a: _t(h, a) == 0),
    ("under_1.5", "Goluri în meci", "Sub 1.5 goluri (cel mult 1)", lambda h, a: _t(h, a) <= 1),
    ("over_3.5", "Goluri în meci", "Peste 3.5 goluri (4 sau mai multe)", lambda h, a: _t(h, a) >= 4),
    ("over_4.5", "Goluri în meci", "Peste 4.5 goluri (5 sau mai multe)", lambda h, a: _t(h, a) >= 5),
    ("over_5.5", "Goluri în meci", "Peste 5.5 goluri (6 sau mai multe)", lambda h, a: _t(h, a) >= 6),
    ("odd_total", "Goluri în meci", "Număr impar de goluri", lambda h, a: _t(h, a) % 2 == 1),
    ("even_total", "Goluri în meci", "Număr par de goluri (inclusiv 0)", lambda h, a: _t(h, a) % 2 == 0),
    ("home_2plus", "Pe echipă", "Gazdele marchează 2 sau mai multe", lambda h, a: h >= 2),
    ("home_3plus", "Pe echipă", "Gazdele marchează 3 sau mai multe", lambda h, a: h >= 3),
    ("away_2plus", "Pe echipă", "Oaspeții marchează 2 sau mai multe", lambda h, a: a >= 2),
    ("away_3plus", "Pe echipă", "Oaspeții marchează 3 sau mai multe", lambda h, a: a >= 3),
    ("home_cs", "Pe echipă", "Gazdele nu primesc gol", lambda h, a: a == 0),
    ("away_cs", "Pe echipă", "Oaspeții nu primesc gol", lambda h, a: h == 0),
    ("home_wtn", "Rezultat", "Gazdele câștigă fără gol primit", lambda h, a: (h > a) & (a == 0)),
    ("away_wtn", "Rezultat", "Oaspeții câștigă fără gol primit", lambda h, a: (a > h) & (h == 0)),
    ("home_by2", "Rezultat", "Gazdele câștigă la 2+ goluri diferență", lambda h, a: h - a >= 2),
    ("home_by3", "Rezultat", "Gazdele câștigă la 3+ goluri diferență", lambda h, a: h - a >= 3),
    ("away_by2", "Rezultat", "Oaspeții câștigă la 2+ goluri diferență", lambda h, a: a - h >= 2),
    ("away_by3", "Rezultat", "Oaspeții câștigă la 3+ goluri diferență", lambda h, a: a - h >= 3),
    ("draw_goals", "Rezultat", "Egal cu goluri (1-1, 2-2...)", lambda h, a: (h == a) & (h >= 1)),
    ("home_win_btts", "Combinate", "Gazdele câștigă și ambele marchează", lambda h, a: (h > a) & (a >= 1)),
    ("away_win_btts", "Combinate", "Oaspeții câștigă și ambele marchează", lambda h, a: (a > h) & (h >= 1)),
    ("draw_over25", "Combinate", "Egal cu peste 2.5 goluri (2-2 sau mai mult)", lambda h, a: (h == a) & (_t(h, a) >= 3)),
    ("btts_over35", "Combinate", "Ambele marchează și peste 3.5 goluri", lambda h, a: (h >= 1) & (a >= 1) & (_t(h, a) >= 4)),
    ("home_win_under25", "Combinate", "Gazdele câștigă și sub 2.5 goluri (1-0, 2-0)", lambda h, a: (h > a) & (_t(h, a) <= 2)),
    ("away_win_under25", "Combinate", "Oaspeții câștigă și sub 2.5 goluri (0-1, 0-2)", lambda h, a: (a > h) & (_t(h, a) <= 2)),
    ("home_win_over25", "Combinate", "Gazdele câștigă și peste 2.5 goluri", lambda h, a: (h > a) & (_t(h, a) >= 3)),
    ("away_win_over25", "Combinate", "Oaspeții câștigă și peste 2.5 goluri", lambda h, a: (a > h) & (_t(h, a) >= 3)),
]
MARKET_IDS = [d[0] for d in _DEFS]
MARKET_GROUP = {d[0]: d[1] for d in _DEFS}
MARKET_LABEL = {d[0]: d[2] for d in _DEFS}
_FN = {d[0]: d[3] for d in _DEFS}

_GH, _GA = np.meshgrid(np.arange(MAX_GOALS + 1), np.arange(MAX_GOALS + 1), indexing="ij")
MASKS = np.stack([np.asarray(_FN[k](_GH, _GA), dtype=float).ravel() for k in MARKET_IDS], axis=1)       # (81, n_piețe)


def label_text(mid: str, home: str | None = None, away: str | None = None) -> str:
    """Eticheta pieței; cu numele echipelor: «Gazdele (Arsenal)» / «Oaspeții (Chelsea)» (acordul verbului rămâne corect)."""
    lab = MARKET_LABEL[mid]
    if home:
        lab = lab.replace("Gazdele", f"Gazdele ({home})")
    if away:
        lab = lab.replace("Oaspeții", f"Oaspeții ({away})")
    return lab


def exotic_probs_batch(mats: list[pd.DataFrame]) -> np.ndarray:
    """(n_meciuri, n_piețe): probabilitatea fiecărui eveniment, din matricele de scor."""
    arr = np.stack([m.to_numpy() for m in mats], axis=0).reshape(len(mats), -1)
    return arr @ MASKS


def exotic_probs(matrix: pd.DataFrame) -> dict[str, float]:
    return dict(zip(MARKET_IDS, (float(x) for x in exotic_probs_batch([matrix])[0])))


def total_distribution(matrix: pd.DataFrame) -> list[float]:
    """P(exact 0, 1, 2, 3, 4, 5+ goluri în meci)."""
    m = matrix.to_numpy()
    n = m.shape[0]
    tot = np.add.outer(np.arange(n), np.arange(n))
    return [float(m[tot == k].sum()) for k in range(5)] + [float(m[tot >= 5].sum())]


def top_scores(matrix: pd.DataFrame, k: int = 5) -> list[tuple[int, int, float]]:
    """Cele mai probabile `k` scoruri exacte: (goluri gazde, goluri oaspeți, probabilitate)."""
    m = matrix.to_numpy()
    idx = np.argsort(-m, axis=None)[:k]
    return [(int(i // m.shape[1]), int(i % m.shape[1]), float(m.flat[i])) for i in idx]


def event_flags(hg: np.ndarray, ag: np.ndarray) -> np.ndarray:
    """(n_meciuri, n_piețe) boolean: ce s-a întâmplat de fapt, pe scorurile reale."""
    hg, ag = np.asarray(hg, int), np.asarray(ag, int)
    return np.stack([np.asarray(_FN[k](hg, ag), dtype=bool) for k in MARKET_IDS], axis=1)


# ---------------------------------------------------------------------------
# Alegerea «celor mai ciudate» evenimente pentru un meci
# ---------------------------------------------------------------------------
NOTABLE_MIN_P = 0.05          # sub 5% sunt evenimente prea rare ca să le recomand (rata de bază și calibrarea sunt zgomot)
NOTABLE_MIN_LIFT = 1.25       # probabilitatea modelului față de frecvența obișnuită a evenimentului în competiție
# perechi complementare/aproape identice: nu le arăt pe amândouă în top (ex. impar/par, victorii la 2+ și la 3+)
_NEAR_DUP = [{"odd_total", "even_total"}, {"home_by2", "home_by3"}, {"away_by2", "away_by3"}, {"home_2plus", "home_3plus"},
             {"away_2plus", "away_3plus"}, {"over_3.5", "over_4.5", "over_5.5"}, {"under_0.5", "under_1.5"}]


def notable_events(probs: dict[str, float], base: dict[str, float] | None, k: int = 5) -> list[dict]:
    """Primele `k` evenimente în ordinea «cât de mult mai probabile decât de obicei» (probabilitate / frecvența obișnuită),
    cu probabilitate de cel puțin 5% și un raport de cel puțin 1.25, fără dubluri apropiate. Fără `base` (rezumat lipsă): listă goală."""
    if not base:
        return []
    cand = []
    for mid, p in probs.items():
        b = base.get(mid)
        if b and b > 0 and p >= NOTABLE_MIN_P and p / b >= NOTABLE_MIN_LIFT:
            cand.append(dict(id=mid, prob=float(p), base=float(b), lift=float(p / b)))
    cand.sort(key=lambda d: -d["lift"] * np.sqrt(d["prob"]))      # raportul contează, dar un eveniment de 5% nu bate unul de 30% cu raport puțin mai mic
    out: list[dict] = []
    for c in cand:
        if any(c["id"] in grp and any(o["id"] in grp for o in out) for grp in _NEAR_DUP):
            continue
        out.append(c)
        if len(out) == k:
            break
    return out


# ---------------------------------------------------------------------------
# Backtest walk-forward
# ---------------------------------------------------------------------------
def exotic_frame(feat: pd.DataFrame, test_seasons: list[str], comps: tuple) -> dict:
    """Pentru fiecare meci de test (model antrenat doar pe trecutul sezonului): probabilitatea fiecărui eveniment, ce s-a întâmplat
    de fapt, frecvența evenimentului în antrenare (referința «de obicei») și scorul exact real + top 5 scoruri prezise."""
    P, Y, B, S, TOP = [], [], [], [], []
    for s in test_seasons:
        test = feat[feat["Competition"].isin(comps) & (feat["Season"] == s)]
        if test.empty:
            continue
        train = feat[feat["Date"] < test["Date"].min()]
        if len(train) < 200:
            continue
        gm = cm.fit_goal_model(train)
        mats = gm.matrices(test, max_goals=MAX_GOALS)
        P.append(exotic_probs_batch(mats))
        Y.append(event_flags(test["FTHG"].to_numpy(), test["FTAG"].to_numpy()))
        tr = train[train["Competition"].isin(comps)]
        if tr.empty:        # primul sezon al competiției (EL 2020-21, ECL 2021-22): nu există istoric propriu; referință = cupele (sau tot antrenamentul)
            tr = train[~train["Competition"].str.startswith("LEAGUE_")]
            tr = tr if len(tr) else train
        base = event_flags(tr["FTHG"].to_numpy(), tr["FTAG"].to_numpy()).mean(axis=0) if len(tr) else np.full(len(MARKET_IDS), np.nan)
        B.append(np.tile(base, (len(test), 1)))
        S.append(test["Season"].to_numpy())
        for m, hg, ag in zip(mats, test["FTHG"], test["FTAG"]):
            top = top_scores(m, 5)
            TOP.append((sum(t[2] for t in top[:1]), sum(t[2] for t in top[:3]), sum(t[2] for t in top),
                        int(top[0][:2] == (int(hg), int(ag))), int((int(hg), int(ag)) in [t[:2] for t in top[:3]]), int((int(hg), int(ag)) in [t[:2] for t in top])))
    if not P:
        return {}
    return dict(P=np.vstack(P), Y=np.vstack(Y), B=np.vstack(B), season=np.concatenate(S), top=np.array(TOP, float))


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate_exotics(fr: dict, n_boot: int = 500, seed: int = 0) -> dict:
    """Pe fiecare piață: frecvența reală, probabilitatea medie dată de model, log-loss față de «mereu frecvența obișnuită»,
    IC 95% al câștigului și tabel de calibrare (probabilitate prezisă -> frecvență reală) pe 5 intervale cu același număr de meciuri."""
    P, Y, B = fr["P"], fr["Y"].astype(float), fr["B"]
    n = len(P)
    rng = np.random.default_rng(seed)
    idx_boot = [rng.integers(0, n, n) for _ in range(n_boot)]
    out = dict(n=int(n), markets={})
    for j, mid in enumerate(MARKET_IDS):
        p, y, b = P[:, j], Y[:, j], B[:, j]
        l_m, l_b = _ll(y, p), _ll(y, b)
        gain = l_b - l_m
        gains = np.array([gain[i].mean() for i in idx_boot])
        edges = np.unique(np.quantile(p, np.linspace(0, 1, 6)))
        bins = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mk = (p >= lo) & ((p < hi) if hi < edges[-1] else (p <= hi))
            if mk.sum() >= 20:
                bins.append(dict(lo=float(lo), hi=float(hi), n=int(mk.sum()), avg_pred=float(p[mk].mean()), actual=float(y[mk].mean())))
        out["markets"][mid] = dict(
            base_rate=float(np.nanmean(b)), actual_rate=float(y.mean()), mean_pred=float(p.mean()),
            ll_model=float(l_m.mean()), ll_base=float(l_b.mean()), gain=float(gain.mean()),
            gain_ci95=[float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))], bins=bins)
    # evenimentele pe care modelul le crede mai probabile decât de obicei (exact cele pe care le recomandă `notable_events`)
    flag = (P >= NOTABLE_MIN_P) & (P / np.where(B > 0, B, np.nan) >= NOTABLE_MIN_LIFT)
    out["flagged"] = dict(n=int(flag.sum()), mean_pred=float(P[flag].mean()) if flag.any() else None,
                          actual=float(Y[flag].mean()) if flag.any() else None, mean_base=float(B[flag].mean()) if flag.any() else None)
    t = fr["top"]
    out["exact_score"] = dict(top1_pred=float(t[:, 0].mean()), top1_hit=float(t[:, 3].mean()), top3_pred=float(t[:, 1].mean()), top3_hit=float(t[:, 4].mean()),
                              top5_pred=float(t[:, 2].mean()), top5_hit=float(t[:, 5].mean()))
    return out


def evaluate_notable(fr: dict, k: int = 5) -> dict:
    """Validează exact selecția pe care o face interfața (`notable_events`): pentru fiecare meci, primele `k` evenimente «mai probabile decât
    de obicei»; la fiecare rang: câte au fost, ce probabilitate medie le dădea modelul, cât au ieșit de fapt și cât ar fi ieșit «de obicei»."""
    P, Y, B = fr["P"], fr["Y"], fr["B"]
    stats = [dict(n=0, pred=0.0, hit=0.0, base=0.0) for _ in range(k)]
    any_ok = 0
    all_hits_top3 = []
    for i in range(len(P)):
        probs = dict(zip(MARKET_IDS, P[i]))
        base = dict(zip(MARKET_IDS, B[i]))
        nt = notable_events(probs, base, k)
        any_ok += bool(nt)
        for r, e in enumerate(nt):
            j = MARKET_IDS.index(e["id"])
            st = stats[r]
            st["n"] += 1
            st["pred"] += e["prob"]
            st["hit"] += float(Y[i, j])
            st["base"] += e["base"]
        if len(nt) >= 3:
            all_hits_top3.append(sum(float(Y[i, MARKET_IDS.index(e["id"])]) for e in nt[:3]))
    ranks = [dict(rank=r + 1, n=s_["n"], avg_prob=s_["pred"] / s_["n"], actual=s_["hit"] / s_["n"], usual=s_["base"] / s_["n"]) for r, s_ in enumerate(stats) if s_["n"]]
    tot_n = sum(s_["n"] for s_ in stats)
    return dict(share_matches_with_any=any_ok / len(P), ranks=ranks,
                overall=dict(n=tot_n, avg_prob=sum(s_["pred"] for s_ in stats) / tot_n if tot_n else None,
                             actual=sum(s_["hit"] for s_ in stats) / tot_n if tot_n else None, usual=sum(s_["base"] for s_ in stats) / tot_n if tot_n else None),
                top3_avg_events_hit=float(np.mean(all_hits_top3)) if all_hits_top3 else None)


def base_rates(ev: dict) -> dict[str, float]:
    """Frecvența obișnuită a fiecărui eveniment în acea categorie de competiții (din backtest), pentru `notable_events`."""
    return {k: v["actual_rate"] for k, v in ev["markets"].items()}


def signal_tier(ev_market: dict | None) -> str:
    """Cât de mult știe modelul despre acest eveniment peste «frecvența obișnuită» (câștig de log-loss, walk-forward):
    `none` (sub 0.004 sau IC 95% care include 0: probabilitatea e practic frecvența obișnuită), `weak` (sub 0.02), `good`."""
    if not ev_market:
        return "unknown"
    g, lo = ev_market["gain"], ev_market["gain_ci95"][0]
    if g != g or lo != lo:                    # NaN
        return "unknown"
    if g < 0.004 or lo <= 0:
        return "none"
    return "weak" if g < 0.02 else "good"


def calibrated_actual(ev_market: dict | None, p: float) -> dict | None:
    """Intervalul de calibrare care conține `p` (sau cel mai apropiat): ce s-a întâmplat în backtest la probabilități de acest ordin."""
    if not ev_market or not ev_market.get("bins"):
        return None
    bins = ev_market["bins"]
    for b in bins:
        if b["lo"] <= p <= b["hi"]:
            return b
    return min(bins, key=lambda b: min(abs(p - b["lo"]), abs(p - b["hi"])))
