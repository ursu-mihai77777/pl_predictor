"""
odds_gap.py -- ce se întâmplă când modelul NU e de acord cu casa de pariuri («gap»): are modelul dreptate sau piața?

Întrebarea practică: dacă la Betano/Bet365 cota unui rezultat e mai mare decât cota corectă după model, merită pariul?
Răspunsul se măsoară pe meciuri reale, cu cotele Bet365 de dinaintea meciului (aceleași date ca în odds_benchmark.py), în două perioade:
  * «alegere» (sezoanele ≤ `split`): aici se uită regulile și se fixează pragurile;
  * «verdict» (sezoanele de după, nevăzute la alegere): doar aici se judecă.

Ce conține rezultatul (`gap_analysis`):
  1. `x12`: pentru fiecare rezultat 1/X/2 al fiecărui meci, diferența g = p_model − p_piață (piața = cota fără marjă), în 7 intervale; pentru fiecare:
     câte pariuri, probabilitatea medie model / piață, cât a ieșit de fapt, profit pe unitate de miză la cota casei (ROI) cu interval bootstrap 95%.
  2. `reg`: regresie logistică  ieșit ~ a + b1·logit(piață) + b2·(logit(model) − logit(piață)).  b2 = 0: diferența nu adaugă nimic;
     b2 > 0: modelul știe ceva în plus; b2 < 0: când modelul se abate de la piață, are mai des dreptate piața decât modelul. IC bootstrap pe meciuri.
  3. `odds_bands`: ROI doar după cota casei (fără model): există părtinire sistematică a casei (favorit–outsider)?
  4. `rules`: câteva reguli fixate înainte («neașteptate»: cotă ≥ 4 și modelul peste piață; «sigure»: probabilitate mare), fiecare în ambele perioade.
  5. `ou`: la fel pentru Peste/Sub 2.5 goluri (singura altă piață cu cote istorice).
  6. `adjusted`: probabilitatea «corectată» (a, b1, b2 învățate DOAR pe perioada de alegere) aplicată pe verdict: diferența de log-loss față de piață
     și ROI-ul pariurilor cu probabilitate corectată × cotă ≥ prag.
Fără cote istorice pentru Europa/Conference League, pentru goluri 3,5, ambele marchează etc.: acolo nu se poate măsura nimic de acest fel.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import odds_data as od

GAP_BINS = (-1.0, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 1.0)                 # (a, b]
GAP_LABELS = ("≤ −10 pp", "−10…−5 pp", "−5…−2 pp", "±2 pp", "+2…+5 pp", "+5…+10 pp", "≥ +10 pp")
ODDS_BANDS = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 1000.0)                           # [a, b)
ODDS_LABELS = ("sub 1,5", "1,5–2", "2–3", "3–5", "5–10", "10 sau mai mult")
BOOT = 2000
BOOT_REG = 300
MIN_CELL = 30
SEED = 11


def _lg(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _logit_fit(X: np.ndarray, y: np.ndarray, it: int = 30) -> np.ndarray:
    """Regresie logistică prin Newton (fără biblioteci externe)."""
    b = np.zeros(X.shape[1])
    for _ in range(it):
        p = 1.0 / (1.0 + np.exp(-(X @ b)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b = b + step
        if np.abs(step).max() < 1e-8:
            break
    return b


def _boot_mean(x: np.ndarray, rng: np.random.Generator, B: int | None = None) -> list[float]:
    """IC bootstrap 95% pentru medie; în bucăți, ca să nu ocupe sute de MB."""
    B = B or BOOT
    x = np.asarray(x, float)
    n = len(x)
    out, step = [], 250
    for s in range(0, B, step):
        k = min(step, B - s)
        out.append(x[rng.integers(0, n, size=(k, n))].mean(axis=1))
    m = np.concatenate(out)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _cell(g: pd.DataFrame, rng: np.random.Generator) -> dict | None:
    """Un grup de pariuri (rânduri cu pm, pk, odds, hit, profit) -> cifre rotunjite; None dacă sunt prea puține."""
    n = int(len(g))
    if n < MIN_CELL:
        return None
    ci = _boot_mean(g["profit"].to_numpy(), rng)
    return dict(n=n, pm=round(float(g["pm"].mean()), 4), pk=round(float(g["pk"].mean()), 4), act=round(float(g["hit"].mean()), 4),
                roi=round(float(g["profit"].mean()), 4), ci=[round(ci[0], 4), round(ci[1], 4)], odds=round(float(g["odds"].mean()), 3))


def _selections(d: pd.DataFrame, method: str, split: str) -> pd.DataFrame:
    """Un rând pentru fiecare (meci, rezultat 1/X/2)."""
    n = len(d)
    O = d[["oh", "od", "oa"]].to_numpy(float)
    Pk = od.devig(O, method)
    Pm = d[["pH", "pD", "pA"]].to_numpy(float)
    y = np.where(d["FTHG"].to_numpy() > d["FTAG"].to_numpy(), 0, np.where(d["FTHG"].to_numpy() == d["FTAG"].to_numpy(), 1, 2))
    verdict = (d["Season"].astype(str) > split).to_numpy()
    parts = []
    for j, name in enumerate(("1", "X", "2")):
        parts.append(pd.DataFrame(dict(mid=np.arange(n), sel=name, pm=Pm[:, j], pk=Pk[:, j], odds=O[:, j], hit=(y == j).astype(float),
                                       profit=np.where(y == j, O[:, j] - 1.0, -1.0), verdict=verdict)))
    L = pd.concat(parts, ignore_index=True)
    L["gap"] = L["pm"] - L["pk"]
    return L


def _regression(L: pd.DataFrame, n_matches: int, rng: np.random.Generator, B: int | None = None) -> dict:
    """b1, b2 și IC bootstrap (pe meciuri) pentru b2; `L` = rândurile unei perioade (cele 3 rezultate ale fiecărui meci)."""
    B = B or BOOT_REG
    mids = np.unique(L["mid"].to_numpy())
    if len(mids) < 200:
        return dict(n=int(len(mids)), b1=None, b2=None, ci2=None)
    g = {m: ix for m, ix in L.groupby("mid").indices.items()}
    arr = {c: L[c].to_numpy() for c in ("pk", "pm", "hit")}

    def fit(sel_mids: np.ndarray) -> np.ndarray:
        ix = np.concatenate([g[m] for m in sel_mids])
        pk, pm = arr["pk"][ix], arr["pm"][ix]
        X = np.column_stack([np.ones(len(ix)), _lg(pk), _lg(pm) - _lg(pk)])
        return _logit_fit(X, arr["hit"][ix])
    b0 = fit(mids)
    bs = np.array([fit(rng.choice(mids, len(mids))) for _ in range(B)])
    lo, hi = np.percentile(bs[:, 2], [2.5, 97.5])
    return dict(n=int(len(mids)), b1=round(float(b0[1]), 3), b2=round(float(b0[2]), 3), ci2=[round(float(lo), 3), round(float(hi), 3)])


def _ou_frame(d: pd.DataFrame, split: str) -> pd.DataFrame:
    g = d.dropna(subset=["o_over", "o_under", "mo", "pO25"]).copy()
    g["over"] = ((g["FTHG"] + g["FTAG"]) >= 3).astype(float)
    g["verdict"] = (g["Season"].astype(str) > split).to_numpy()
    return g


def gap_analysis(df: pd.DataFrame, split: str = "2019-20", method: str = "power") -> dict:
    """`df`: ieșirea lui `odds_data.attach` (probabilitățile modelului pH,pD,pA,pO25 + cotele oh,od,oa,o_over,o_under + mo = piața Peste 2.5 fără marjă)."""
    d = df.dropna(subset=["oh", "od", "oa"]).reset_index(drop=True)
    d = d.assign(Season=d["Season"].astype(str))
    sel_n, ver_n = int((d["Season"] <= split).sum()), int((d["Season"] > split).sum())
    if sel_n < 300 or ver_n < 300:
        return dict(error=f"prea puține meciuri cu cote (alegere {sel_n}, verdict {ver_n}; minim 300 fiecare)")
    rng = np.random.default_rng(SEED)
    L = _selections(d, method, split)
    Ls, Lv = L[~L["verdict"]], L[L["verdict"]]
    out = dict(method=method, split=split, n_select=sel_n, n_test=ver_n, bins=list(GAP_BINS), labels=list(GAP_LABELS))

    def by_gap(part: pd.DataFrame) -> list:
        b = pd.cut(part["gap"], list(GAP_BINS), labels=False)
        return [_cell(part[b == i], rng) for i in range(len(GAP_LABELS))]
    out["x12"] = dict(select=by_gap(Ls), verdict=by_gap(Lv))
    out["reg"] = dict(select=_regression(Ls, sel_n, rng), verdict=_regression(Lv, ver_n, rng))

    def by_odds(part: pd.DataFrame) -> list:
        return [_cell(part[(part["odds"] >= a) & (part["odds"] < b)], rng) for a, b in zip(ODDS_BANDS[:-1], ODDS_BANDS[1:])]
    out["odds_bands"] = dict(labels=list(ODDS_LABELS), bounds=list(ODDS_BANDS), select=by_odds(Ls), verdict=by_odds(Lv))

    rules = {
        "neasteptat_4": lambda g: g[(g["odds"] >= 4) & (g["gap"] >= 0.0)],                 # cotă mare, modelul ≥ piață
        "neasteptat_4_gap4": lambda g: g[(g["odds"] >= 4) & (g["gap"] >= 0.04)],           # cotă mare, modelul cu ≥ 4 pp peste piață
        "sigur_model_70": lambda g: g[g["pm"] >= 0.70],
        "sigur_piata_70": lambda g: g[g["pk"] >= 0.70],
        "sigur_model_80": lambda g: g[g["pm"] >= 0.80],
        "model_sub_piata_5": lambda g: g[g["gap"] <= -0.05],                               # invers: modelul mult sub piață
    }
    out["rules"] = {k: dict(select=_cell(f(Ls), rng), verdict=_cell(f(Lv), rng)) for k, f in rules.items()}

    # --- Peste/Sub 2.5 ---
    g = _ou_frame(d, split)
    ou = {}
    if len(g) >= 600 and g["verdict"].sum() >= 300 and (~g["verdict"]).sum() >= 300:
        def ou_rows(gg: pd.DataFrame, side: str) -> pd.DataFrame:
            if side == "over":
                r = pd.DataFrame(dict(pm=gg["pO25"].to_numpy(), pk=gg["mo"].to_numpy(), odds=gg["o_over"].to_numpy(), hit=gg["over"].to_numpy()))
            else:
                r = pd.DataFrame(dict(pm=1 - gg["pO25"].to_numpy(), pk=1 - gg["mo"].to_numpy(), odds=gg["o_under"].to_numpy(), hit=1 - gg["over"].to_numpy()))
            r["profit"] = np.where(r["hit"] == 1, r["odds"] - 1.0, -1.0)
            r["gap"] = r["pm"] - r["pk"]
            return r
        for side in ("over", "under"):
            for thr in (0.0, 0.03, 0.06):
                key = f"{side}_{int(thr * 100)}"
                ou[key] = dict(select=_cell(ou_rows(g[~g["verdict"]], side).pipe(lambda r: r[r["gap"] >= thr] if thr else r), rng),
                               verdict=_cell(ou_rows(g[g["verdict"]], side).pipe(lambda r: r[r["gap"] >= thr] if thr else r), rng))
        regs = {}
        for per, gg in (("select", g[~g["verdict"]]), ("verdict", g[g["verdict"]])):
            pm_, pk_, h_ = gg["pO25"].to_numpy(), gg["mo"].to_numpy(), gg["over"].to_numpy()

            def f(ix):
                return _logit_fit(np.column_stack([np.ones(len(ix)), _lg(pk_[ix]), _lg(pm_[ix]) - _lg(pk_[ix])]), h_[ix])
            ix0 = np.arange(len(gg))
            b0 = f(ix0)
            bs = np.array([f(rng.integers(0, len(gg), len(gg))) for _ in range(BOOT_REG)])
            lo, hi = np.percentile(bs[:, 2], [2.5, 97.5])
            regs[per] = dict(n=int(len(gg)), b1=round(float(b0[1]), 3), b2=round(float(b0[2]), 3), ci2=[round(float(lo), 3), round(float(hi), 3)])
        ou["reg"] = regs
    out["ou"] = ou or None

    # --- probabilitate «corectată»: învățată pe alegere, aplicată pe verdict ---
    def design(part: pd.DataFrame) -> np.ndarray:
        return np.column_stack([np.ones(len(part)), _lg(part["pk"].to_numpy()), _lg(part["pm"].to_numpy()) - _lg(part["pk"].to_numpy())])
    coef = _logit_fit(design(Ls), Ls["hit"].to_numpy())
    padj = 1.0 / (1.0 + np.exp(-(design(Lv) @ coef)))
    Lv = Lv.assign(padj=padj)

    def ll(p, h):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -(h * np.log(p) + (1 - h) * np.log(1 - p))
    d_ll = pd.Series(ll(Lv["padj"].to_numpy(), Lv["hit"].to_numpy()) - ll(Lv["pk"].to_numpy(), Lv["hit"].to_numpy())).groupby(Lv["mid"].to_numpy()).sum().to_numpy()
    ci = _boot_mean(d_ll, rng)
    adj = dict(coef=[round(float(c), 4) for c in coef], d_ll=dict(mean=round(float(d_ll.mean()), 5), ci=[round(ci[0], 5), round(ci[1], 5)]), roi={})
    for thr in (1.00, 1.03, 1.05):
        sub = Lv[Lv["padj"] * Lv["odds"] >= thr]
        adj["roi"][f"{thr:.2f}"] = _cell(sub, rng)
    out["adjusted"] = adj
    return out


def bucket_index(gap: float) -> int:
    """Intervalul (a, b] al diferenței model − piață; aceeași regulă ca în pagină."""
    for i in range(len(GAP_LABELS)):
        if GAP_BINS[i] < gap <= GAP_BINS[i + 1]:
            return i
    return 0 if gap <= GAP_BINS[0] else len(GAP_LABELS) - 1
