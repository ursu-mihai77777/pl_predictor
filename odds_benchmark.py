"""
odds_benchmark.py -- cât de bun e modelul față de cotele casei (Bet365), pe meciuri reale din top 5 campionate.

Ce măsoară (toate cu predicții «ca din trecut»: modelul e antrenat doar pe meciurile dinaintea sezonului testat):
  1. Acuratețe, log-loss, RPS și Brier pentru model, piață (cote fără marjă) și un AMESTEC model+piață (medie geometrică ponderată).
  2. Aceeași comparație la Peste/Sub 2.5 goluri.
  3. «Profit»: dacă pariai cu miză fixă după anumite reguli, la cotele Bet365 de dinaintea meciului (fără limitări de cont, fără comisioane).
  4. «Gap»: ce se întâmplă când modelul diferă de piață (odds_gap.py): ROI pe intervale de diferență, regresie, Peste/Sub 2.5, probabilitate corectată.
Alegerile (metoda de scoatere a marjei, ponderea amestecului) se fac DOAR pe sezoanele de dinainte de `split`; verdictul e doar pe sezoanele de după,
nevăzute la alegere, cu interval de încredere bootstrap pe diferențe pe același meci (pereche).

Rulare (în Colab sau local; descarcă singur fișierul cu cote, vezi odds_data.py):
    !python odds_benchmark.py --out odds_benchmark.json
Fără rețea (doar ce e în cache): `--offline`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import odds_data as od
import odds_gap as og

BOOT = 2000
EPS = 1e-12


# ---------------------------------------------------------------------------
# metrici pe meci
# ---------------------------------------------------------------------------
def outcome_index(hg, ag) -> np.ndarray:
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))


def losses_1x2(P: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Pe fiecare meci: log-loss, Brier, RPS (ordinea 1 < X < 2), nimerit (favoritul a ieșit)."""
    P = np.clip(np.asarray(P, float), EPS, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    Y = np.eye(3)[y]
    cp, cy = np.cumsum(P, axis=1)[:, :2], np.cumsum(Y, axis=1)[:, :2]
    return dict(ll=-np.log(P[np.arange(len(y)), y]), brier=((P - Y) ** 2).sum(axis=1), rps=0.5 * ((cp - cy) ** 2).sum(axis=1), hit=(P.argmax(axis=1) == y).astype(float))


def losses_binary(p: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return dict(ll=-(y * np.log(p) + (1 - y) * np.log(1 - p)), brier=(p - y) ** 2, hit=((p > 0.5) == (y > 0.5)).astype(float))


def pool_1x2(pm: np.ndarray, pk: np.ndarray, w: float) -> np.ndarray:
    """Amestec log-liniar: p ∝ pm^w · pk^(1-w). w=1 → model, w=0 → piață."""
    z = w * np.log(np.clip(pm, EPS, 1)) + (1 - w) * np.log(np.clip(pk, EPS, 1))
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def pool_binary(pm: np.ndarray, pk: np.ndarray, w: float) -> np.ndarray:
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return 1.0 / (1.0 + np.exp(-(w * lg(pm) + (1 - w) * lg(pk))))


def boot_ci(d: np.ndarray, seed: int = 0) -> list[float]:
    """Interval bootstrap 95% pentru media unei diferențe pe același meci."""
    rng = np.random.default_rng(seed)
    n = len(d)
    if n == 0:
        return [float("nan"), float("nan")]
    idx = rng.integers(0, n, size=(BOOT, n))
    m = d[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _mean(l: dict[str, np.ndarray]) -> dict[str, float]:
    return {k: round(float(v.mean()), 5) for k, v in l.items()}


def _delta(a: dict[str, np.ndarray], b: dict[str, np.ndarray], key: str) -> dict:
    d = a[key] - b[key]
    ci = boot_ci(d)
    return dict(mean=round(float(d.mean()), 5), ci=[round(ci[0], 5), round(ci[1], 5)])


# ---------------------------------------------------------------------------
# comparații
# ---------------------------------------------------------------------------
def choose_devig(sel: pd.DataFrame) -> str:
    """Metoda de scoatere a marjei cu log-loss mai mic pe sezoanele de ALEGERE (nu de verdict)."""
    y = outcome_index(sel["FTHG"], sel["FTAG"])
    odds = sel[["oh", "od", "oa"]].to_numpy()
    best, best_ll = "proportional", 1e9
    for m in ("proportional", "power"):
        ll = losses_1x2(od.devig(odds, m), y)["ll"].mean()
        if ll < best_ll:
            best, best_ll = m, ll
    return best


def choose_weight(pm: np.ndarray, pk: np.ndarray, y: np.ndarray, binary: bool = False) -> float:
    grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    best, best_ll = 0.0, 1e9
    for w in grid:
        ll = (losses_binary(pool_binary(pm, pk, w), y)["ll"] if binary else losses_1x2(pool_1x2(pm, pk, w), y)["ll"]).mean()
        if ll < best_ll:
            best, best_ll = float(w), ll
    return best


def compare_1x2(df: pd.DataFrame, split: str) -> dict:
    """`df`: meciuri cu probabilitățile modelului (pH, pD, pA), cotele (oh, od, oa), rezultatul (FTHG, FTAG) și `Season`."""
    d = df.dropna(subset=["oh", "od", "oa"]).copy()
    sel, tst = d[d["Season"] <= split], d[d["Season"] > split]
    if len(sel) < 300 or len(tst) < 300:
        return dict(error=f"prea puține meciuri cu cote (alegere {len(sel)}, verdict {len(tst)}; minim 300 fiecare)")
    method = choose_devig(sel)
    mk = lambda x: od.devig(x[["oh", "od", "oa"]].to_numpy(), method)
    ys, yt = outcome_index(sel["FTHG"], sel["FTAG"]), outcome_index(tst["FTHG"], tst["FTAG"])
    pm_s, pm_t = sel[["pH", "pD", "pA"]].to_numpy(), tst[["pH", "pD", "pA"]].to_numpy()
    pk_s, pk_t = mk(sel), mk(tst)
    w = choose_weight(pm_s, pk_s, ys)
    L = dict(model=losses_1x2(pm_t, yt), market=losses_1x2(pk_t, yt), blend=losses_1x2(pool_1x2(pm_t, pk_t, w), yt))
    out = dict(n_select=int(len(sel)), n_test=int(len(tst)), split=split, devig=method, blend_weight_model=w,
               seasons_test=sorted(tst["Season"].unique()), margin_mean=round(float(tst[["oh", "od", "oa"]].pipe(lambda x: od.overround(x.to_numpy())).mean()), 4),
               metrics={k: _mean(v) for k, v in L.items()},
               delta_model_minus_market={k: _delta(L["model"], L["market"], k) for k in ("ll", "rps", "brier", "hit")},
               delta_blend_minus_market={k: _delta(L["blend"], L["market"], k) for k in ("ll", "rps", "brier", "hit")},
               delta_blend_minus_model={k: _delta(L["blend"], L["model"], k) for k in ("ll", "rps", "brier", "hit")})
    per = {}
    for comp, g in tst.groupby("Competition"):
        yy = outcome_index(g["FTHG"], g["FTAG"])
        a, b = losses_1x2(g[["pH", "pD", "pA"]].to_numpy(), yy), losses_1x2(mk(g), yy)
        per[comp] = dict(n=int(len(g)), model_hit=round(float(a["hit"].mean()), 4), market_hit=round(float(b["hit"].mean()), 4),
                         model_ll=round(float(a["ll"].mean()), 4), market_ll=round(float(b["ll"].mean()), 4))
    out["per_competition"] = per
    return out


def compare_ou(df: pd.DataFrame, split: str) -> dict:
    d = df.dropna(subset=["mo", "pO25"]).copy()
    sel, tst = d[d["Season"] <= split], d[d["Season"] > split]
    if len(sel) < 300 or len(tst) < 300:
        return dict(error=f"prea puține meciuri cu cote Peste/Sub (alegere {len(sel)}, verdict {len(tst)})")
    ys = ((sel["FTHG"] + sel["FTAG"]) > 2.5).to_numpy(float)
    yt = ((tst["FTHG"] + tst["FTAG"]) > 2.5).to_numpy(float)
    w = choose_weight(sel["pO25"].to_numpy(), sel["mo"].to_numpy(), ys, binary=True)
    pm, pk = tst["pO25"].to_numpy(), tst["mo"].to_numpy()
    L = dict(model=losses_binary(pm, yt), market=losses_binary(pk, yt), blend=losses_binary(pool_binary(pm, pk, w), yt))
    return dict(n_select=int(len(sel)), n_test=int(len(tst)), blend_weight_model=w, metrics={k: _mean(v) for k, v in L.items()},
                delta_model_minus_market={k: _delta(L["model"], L["market"], k) for k in ("ll", "brier")},
                delta_blend_minus_market={k: _delta(L["blend"], L["market"], k) for k in ("ll", "brier")},
                delta_blend_minus_model={k: _delta(L["blend"], L["model"], k) for k in ("ll", "brier")})


def roi_rules(df: pd.DataFrame, split: str, method: str = "proportional", w: float | None = None) -> dict:
    """Profit cu miză fixă (1 unitate) la cotele Bet365 de dinaintea meciului, doar pe sezoanele de verdict. Reguli fixe, stabilite înainte:
    * `favorit_piață`: pariezi mereu favoritul pieței (referința: pierderea așteptată = marja casei);
    * `favorit_model`: pariezi rezultatul cel mai probabil după model;
    * `valoare_5%`: pariezi orice rezultat la care probabilitatea modelului × cota ≥ 1,05 (și probabilitatea ≥ 35%, ca să nu pariezi pe rarități);
    * `valoare_5%_amestec`: la fel, cu probabilitatea amestecului model+piață (ponderea aleasă pe sezoanele de alegere)."""
    d = df.dropna(subset=["oh", "od", "oa"]).copy()
    tst = d[d["Season"] > split]
    if len(tst) < 300:
        return dict(error="prea puține meciuri")
    y = outcome_index(tst["FTHG"], tst["FTAG"])
    O = tst[["oh", "od", "oa"]].to_numpy()
    Pm = tst[["pH", "pD", "pA"]].to_numpy()
    Pk = od.devig(O, method)
    res = {}

    def roi(mask: np.ndarray) -> dict:
        """Un pariu = (meci, rezultat) la care `mask` e adevărat; profit = cota − 1 dacă iese, −1 dacă nu."""
        n = int(mask.sum())
        if n < 30:
            return dict(n_bets=n, roi=None, ci=None, hit=None)
        pb = np.where(y[:, None] == np.arange(3)[None, :], O - 1.0, -1.0)[mask]
        rng = np.random.default_rng(1)
        means = pb[rng.integers(0, n, size=(BOOT, n))].mean(axis=1)
        return dict(n_bets=n, roi=round(float(pb.mean()), 4), ci=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
                    hit=round(float((pb > 0).mean()), 4))

    def one_hot_at(P: np.ndarray) -> np.ndarray:
        m = np.zeros_like(P, dtype=bool)
        m[np.arange(len(P)), P.argmax(axis=1)] = True
        return m
    res["favorit_piata"] = roi(one_hot_at(Pk))
    res["favorit_model"] = roi(one_hot_at(Pm))
    res["valoare_5"] = roi((Pm * O >= 1.05) & (Pm >= 0.35))
    if w is not None:
        Pb = pool_1x2(Pm, Pk, w)
        res["valoare_5_amestec"] = roi((Pb * O >= 1.05) & (Pb >= 0.35))
    res["n_matches"] = int(len(tst))
    return res


def compare_rows(Pm: np.ndarray, Pk: np.ndarray, y: np.ndarray) -> dict:
    """Model vs piață pe aceleași meciuri (probabilități 1X2 în coloanele H, X, 2; `y` = 0/1/2). Pentru ferestre mici (pagină, registru real):
    fără alegeri, doar cifre + diferență de log-loss cu interval bootstrap (dacă n ≥ 30). Un n mic spune puțin: cifra sare mult."""
    n = int(len(y))
    if n == 0:
        return dict(n=0)
    a, b = losses_1x2(np.asarray(Pm, float), np.asarray(y)), losses_1x2(np.asarray(Pk, float), np.asarray(y))
    out = dict(n=n, model=_mean(a), market=_mean(b))
    d = a["ll"] - b["ll"]
    out["d_ll"] = dict(mean=round(float(d.mean()), 5), ci=([round(v, 5) for v in boot_ci(d)] if n >= 30 else None))
    return out


def trim_benchmark(res: dict | None) -> dict | None:
    """Din ieșirea completă a lui `run` păstrează numai ce afișează pagina (cifre agregate, fără meciuri)."""
    if not res or "error" in (res.get("x12") or {"error": 1}):
        return None
    x, o, r = res["x12"], res.get("over25") or {}, res.get("roi") or {}
    out = dict(n_test=x["n_test"], n_select=x["n_select"], seasons=[x["seasons_test"][0], x["seasons_test"][-1]], split=x["split"], devig=x["devig"],
               blend_w=x["blend_weight_model"], margin=x["margin_mean"], model=x["metrics"]["model"], market=x["metrics"]["market"],
               d_ll=x["delta_model_minus_market"]["ll"], d_rps=x["delta_model_minus_market"]["rps"], d_hit=x["delta_model_minus_market"]["hit"],
               coverage=(res.get("coverage") or {}).get("share"), ou=None, roi=None, source=res.get("odds_source"))
    if o and "error" not in o:
        out["ou"] = dict(n_test=o["n_test"], blend_w=o["blend_weight_model"], model=o["metrics"]["model"], market=o["metrics"]["market"], d_ll=o["delta_model_minus_market"]["ll"])
    if r and "error" not in r:
        out["roi"] = {k: v for k, v in r.items() if isinstance(v, dict)}
    gp = res.get("gap")
    out["gap"] = gp if gp and "error" not in gp else None
    return out


def load_benchmark(path=None) -> dict | None:
    """Citește odds_benchmark.json (ieșirea lui `main`) și o reduce pentru pagină; None dacă nu există sau nu se poate citi."""
    p = Path(path) if path else Path(__file__).resolve().parent / "odds_benchmark.json"
    try:
        return trim_benchmark(json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def forward_vs_market(ev: pd.DataFrame, log: pd.DataFrame, method: str = "power") -> dict:
    """Predicțiile REALE (ante-meci) din registru față de piață, pe meciurile care au și rezultat și cote în jurnalul de cote.
    `ev`: ieșirea lui `cups_history.resolve` (coloane mid, kind, done, res, r_h, r_d, r_a = probabilitățile BRUTE ale modelului). Cota folosită = ultimul rând al meciului în jurnal."""
    fw = ev[(ev["kind"] == "forward") & ev["done"]]
    if fw.empty or log.empty:
        return dict(n=0, pending_odds=int(len(fw)))
    last = log.sort_values("made_at").groupby("mid").tail(1).set_index("mid")
    fw = fw[fw["mid"].isin(last.index)]
    if fw.empty:
        return dict(n=0, pending_odds=0)
    O = last.loc[fw["mid"], ["oh", "od", "oa"]].to_numpy(float)
    Pk = od.devig(O, method)
    y = fw["res"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    return compare_rows(fw[["r_h", "r_d", "r_a"]].to_numpy(float), Pk, y)          # r_* = modelul BRUT; p_* poate fi deja piața (cal = 2)


def run(frame: pd.DataFrame, odds: pd.DataFrame, split: str = "2019-20") -> dict:
    """`frame`: ieșirea lui `cups_picks.market_frame` (probabilitățile modelului pe meciuri de test)."""
    df = od.attach(frame, odds)
    df["Season"] = df["Season"].astype(str)
    n_all, n_odds = len(df), int(df["oh"].notna().sum())
    by_season = {s: dict(n=int(len(g)), with_odds=int(g["oh"].notna().sum())) for s, g in df.groupby("Season")}
    one = compare_1x2(df, split)
    out = dict(coverage=dict(n_matches=n_all, with_odds=n_odds, share=round(n_odds / max(1, n_all), 4), by_season=by_season), x12=one)
    out["over25"] = compare_ou(df, split)
    if "error" not in one:
        out["roi"] = roi_rules(df, split, one["devig"], one["blend_weight_model"])
        out["gap"] = og.gap_analysis(df, split, one["devig"])
    return out


def main() -> None:
    import logging

    import config
    import cups_inference as ci
    import cups_picks as cpk

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="odds_benchmark.json")
    ap.add_argument("--split", default="2019-20", help="ultimul sezon folosit la ALEGERE (verdictul e pe cele de după)")
    ap.add_argument("--first-test-season", default="2013-14")
    ap.add_argument("--offline", action="store_true", help="folosește doar datele din cache (openfootball) și fișierul cu cote deja descărcat")
    ap.add_argument("--refresh-odds", action="store_true")
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)
    import european_cups as ec
    if a.offline:
        M, reg = ec.load_matches(first_season=2011)
        eng = ci.CupEngine(M, reg, today=pd.Timestamp.now().normalize())
    else:
        eng = ci.CupEngine.build(today=pd.Timestamp.now().normalize(), log=print)
    ci.bridge_team_mapping(eng.registry)
    print("aliasuri:", {k: v for k, v in od.link_aliases(eng.registry).items() if k == "linked"})
    path = od.fetch_matches_odds(config.BASE_DIR, refresh=a.refresh_odds)
    odds, rep = od.load_matches_odds(path, eng.registry)
    print(f"cote: {rep['rows_linked']} din {rep['rows_raw']} rânduri legate de cluburi ({rep['first']} .. {rep['last']})")
    feat = eng.feat
    comps = tuple(c for c in feat["Competition"].unique() if ci.is_league(c) and c in ci.COMPETITIONS)
    seasons = [s for s in sorted(feat["Season"].unique()) if s >= a.first_test_season]
    frame = cpk.market_frame(feat, seasons, comps)
    res = run(frame, odds, a.split)
    res["odds_source"] = dict(url=od.MATCHES_URL, rows_linked=rep["rows_linked"], first=rep["first"], last=rep["last"], unlinked_top=dict(list(rep["unlinked_names"].items())[:15]))
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("coverage",)}, ensure_ascii=False)[:400])
    x = res["x12"]
    if "error" in x:
        print(x["error"])
        return
    print(f"1X2, verdict pe {x['n_test']} meciuri din {x['seasons_test'][0]}..{x['seasons_test'][-1]} (alegeri pe {x['n_select']}: marjă {x['devig']}, pondere model {x['blend_weight_model']}):")
    for k, v in x["metrics"].items():
        print(f"  {k:12s} nimerit {v['hit']:.3f}  log-loss {v['ll']:.4f}  RPS {v['rps']:.4f}")
    print("  model − piață, log-loss:", x["delta_model_minus_market"]["ll"], "| amestec − piață:", x["delta_blend_minus_market"]["ll"])
    print(f"scris {a.out}")


if __name__ == "__main__":
    main()
