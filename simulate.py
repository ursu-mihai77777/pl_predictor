"""
simulate.py -- simulări Monte Carlo ale clasamentelor: faza de ligă UEFA (Champions / Europa / Conference League) și campionatele.

Ce face: ia meciurile deja jucate (puncte, golaveraj, goluri marcate de acum) și, pentru fiecare meci rămas, matricea de scor a modelului
(P(gazdele marchează i, oaspeții j); acolo unde există cote, matricea e deja re-ponderată pe piață, vezi `market_base.py`); trage un scor pentru
fiecare meci rămas, calculează clasamentul final și repetă de `n_sims` ori. Din repetări ies: P(să termine pe locul k) pentru fiecare echipă, puncte
așteptate (cu interval 80%), apoi probabilitățile care contează (primele 8 / baraj / eliminat; titlu / primele 4 / retrogradare).

Ce NU face (și pagina spune asta):
  * nu e validat istoric: nu am verificat cât de bine ies probabilitățile unor astfel de simulări față de clasamentele reale. Testele dovedesc doar că
    mecanismul e corect (cazuri calculabile de mână, enumerare exactă pe exemple mici), nu că previziunea e bună;
  * ratingurile echipelor sunt cele de azi, înghețate: nu se schimbă în timpul sezonului simulat; nu știe accidentări, transferuri, rotații, motivație;
  * meciurile se trag independent unul de altul (fără corelații între meciuri, fără «forma» care evoluează);
  * departajarea: puncte, golaveraj, goluri marcate, apoi sorț (regulile reale au și meciuri directe, goluri în deplasare, victorii etc.);
  * eroarea de simulare: cu 20 000 de repetări, o probabilitate are eroare standard cel mult 0,35 puncte procentuale (≈ ±0,7 la 95%); asta e doar eroarea
    simulării, NU eroarea modelului.
"""
from __future__ import annotations

import numpy as np

# Formatul fiecărei competiții simulate. «uefa»: faza de ligă cu 36 de echipe, fiecare joacă `n_md` meciuri (jumătate acasă), top 8 direct, 9-24 baraj.
# «domestic»: campionat cu tur-retur; `rel` = locuri de retrogradare directă, `relpo` = locuri de baraj de retrogradare (1 în Germania / Franța), `top` = locuri
# luate în calcul pentru «primele N» (4; fără locurile suplimentare date de performanțele europene, care nu sunt modelate).
FORMATS = {
    "CL": dict(kind="uefa", n_teams=36, n_md=8, direct=8, playoff=24),
    "EL": dict(kind="uefa", n_teams=36, n_md=8, direct=8, playoff=24),
    "ECL": dict(kind="uefa", n_teams=36, n_md=6, direct=8, playoff=24),
    "LEAGUE_ENG": dict(kind="domestic", top=4, rel=3, relpo=0),
    "LEAGUE_ESP": dict(kind="domestic", top=4, rel=3, relpo=0),
    "LEAGUE_ITA": dict(kind="domestic", top=4, rel=3, relpo=0),
    "LEAGUE_GER": dict(kind="domestic", top=4, rel=2, relpo=1),
    "LEAGUE_FRA": dict(kind="domestic", top=4, rel=2, relpo=1),
}
DEFAULT_N = 20000


# ---------------------------------------------------------------------------
# Verificarea calendarului: simulăm doar ce are calendar COMPLET
# ---------------------------------------------------------------------------
def check_schedule(teams: list[str], played: list[tuple], fixtures: list[tuple], fmt: dict) -> list[str]:
    """Probleme care fac simularea nesigură (listă goală = calendar complet). `played`: (gazdă, oaspete, gh, ga); `fixtures`: (gazdă, oaspete)."""
    probs: list[str] = []
    allm = [(h, a) for h, a, *_ in played] + [(h, a) for h, a in fixtures]
    ts = set(teams)
    if any(h not in ts or a not in ts or h == a for h, a in allm):
        probs.append("meciuri cu echipe necunoscute în clasament")
    if fmt["kind"] == "uefa":
        n, md = fmt["n_teams"], fmt["n_md"]
        if len(ts) != n:
            probs.append(f"{len(ts)} echipe în date, în loc de {n}")
        if len(allm) != n * md // 2:
            probs.append(f"{len(allm)} meciuri în calendar, în loc de {n * md // 2}")
        pairs = [frozenset(x) for x in allm]
        if len(set(pairs)) != len(pairs):
            probs.append("aceeași pereche apare de două ori")
        for side, nm in ((0, "acasă"), (1, "în deplasare")):
            cnt = {t: 0 for t in ts}
            for m in allm:
                if m[side] in cnt:
                    cnt[m[side]] += 1
            bad = sorted(t for t, c in cnt.items() if c != md // 2)
            if bad:
                probs.append(f"{len(bad)} echipe nu au exact {md // 2} meciuri {nm}")
                break
    else:
        n = len(ts)
        if n < 2:
            probs.append("prea puține echipe")
        elif len(allm) != n * (n - 1) or len(set(allm)) != len(allm):
            probs.append(f"{len(allm)} meciuri în calendar, în loc de {n * (n - 1)} (tur-retur complet între {n} echipe)")
    return probs


# ---------------------------------------------------------------------------
# Simularea
# ---------------------------------------------------------------------------
def _cum(mats: list[np.ndarray]) -> tuple[np.ndarray, int]:
    """Probabilități cumulate pe celulele aplatizate (rând = goluri gazde); matricele sunt re-normalizate (suma = 1)."""
    K = mats[0].shape[0]
    out = np.empty((len(mats), K * K))
    for i, m in enumerate(mats):
        m = np.asarray(m, float)
        if m.shape != (K, K) or not np.all(np.isfinite(m)) or (m < 0).any() or m.sum() <= 0:
            raise ValueError(f"matrice de scor invalidă la meciul {i}")
        out[i] = np.cumsum((m / m.sum()).ravel())
        out[i, -1] = 1.0
    return out, K


def simulate_table(teams: list[str], played: list[tuple], fixtures: list[tuple], mats: list[np.ndarray],
                   n_sims: int = DEFAULT_N, seed: int = 0, chunk: int = 2000) -> dict:
    """Clasamentul final simulat. Întoarce {teams, pos (T×T: P(echipa t pe locul k+1)), pts_mean, pts_q (T×3: p10, p50, p90), exp_pos, now: {pts, gd, gf, gp}, left, n_sims}."""
    T = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    if len(fixtures) != len(mats):
        raise ValueError("un meci rămas = o matrice de scor")
    pts0, gd0, gf0, gp0 = (np.zeros(T) for _ in range(4))
    for h, a, gh, ga in played:
        i, j = idx[h], idx[a]
        pts0[i] += 3 * (gh > ga) + (gh == ga)
        pts0[j] += 3 * (ga > gh) + (gh == ga)
        gd0[i] += gh - ga; gd0[j] += ga - gh; gf0[i] += gh; gf0[j] += ga; gp0[i] += 1; gp0[j] += 1
    M = len(fixtures)
    left = np.zeros(T, int)
    for h, a in fixtures:
        left[idx[h]] += 1; left[idx[a]] += 1
    rng = np.random.default_rng(seed)
    pos_cnt = np.zeros((T, T), np.int64)
    pts_all = np.empty((n_sims, T), np.float32)
    if M:
        cum, K = _cum(mats)
        Hm, Am = np.zeros((M, T)), np.zeros((M, T))
        for k, (h, a) in enumerate(fixtures):
            Hm[k, idx[h]] = 1.0; Am[k, idx[a]] = 1.0
    done = 0
    while done < n_sims:
        n = min(chunk, n_sims - done)
        if M:
            u = rng.random((n, M))
            cell = np.empty((n, M), np.int64)
            for k in range(M):
                cell[:, k] = np.searchsorted(cum[k], u[:, k], side="right")
            np.minimum(cell, K * K - 1, out=cell)
            hg, ag = cell // K, cell % K
            ph = 3.0 * (hg > ag) + (hg == ag)
            pa = 3.0 * (ag > hg) + (hg == ag)
            pts = pts0 + ph @ Hm + pa @ Am
            gd = gd0 + (hg - ag) @ Hm + (ag - hg) @ Am
            gf = gf0 + hg @ Hm + ag @ Am
        else:
            pts, gd, gf = (np.tile(x, (n, 1)) for x in (pts0, gd0, gf0))
        key = pts * 1e7 + (np.clip(gd, -999, 999) + 1000) * 1e3 + np.clip(gf, 0, 999) + rng.random((n, T)) * 0.5      # puncte, golaveraj, goluri marcate, sorț
        order = np.argsort(-key, axis=1)
        pos = np.empty_like(order)
        np.put_along_axis(pos, order, np.broadcast_to(np.arange(T), order.shape), axis=1)
        for t in range(T):
            pos_cnt[t] += np.bincount(pos[:, t], minlength=T)
        pts_all[done:done + n] = pts
        done += n
    posp = pos_cnt / n_sims
    return dict(teams=list(teams), pos=posp, pts_mean=pts_all.mean(axis=0), pts_q=np.percentile(pts_all, [10, 50, 90], axis=0).T,
                exp_pos=(posp * (np.arange(T) + 1)).sum(axis=1), now=dict(pts=pts0, gd=gd0, gf=gf0, gp=gp0), left=left, n_sims=int(n_sims))


# ---------------------------------------------------------------------------
# Rezumat pentru pagină
# ---------------------------------------------------------------------------
def summarize(res: dict, fmt: dict, names: dict[str, str] | None = None) -> list[dict]:
    """Un rând pe echipă, ordonat după locul așteptat. `pos` = P(loc k+1) în zecimi de procent (întregi), ca pagina să rămână mică."""
    T = len(res["teams"])
    P = res["pos"]
    rows = []
    for t, tid in enumerate(res["teams"]):
        r = dict(id=tid, name=(names or {}).get(tid, tid), gp=int(res["now"]["gp"][t]), left=int(res["left"][t]), pts=int(res["now"]["pts"][t]), gd=int(res["now"]["gd"][t]),
                 xpts=round(float(res["pts_mean"][t]), 1), q=[int(round(float(x))) for x in res["pts_q"][t]], xpos=round(float(res["exp_pos"][t]), 2),
                 pos=[int(round(float(x) * 1000)) for x in P[t]])
        if fmt["kind"] == "uefa":
            r["top8"] = float(P[t, :fmt["direct"]].sum())
            r["po"] = float(P[t, fmt["direct"]:fmt["playoff"]].sum())
            r["out"] = float(P[t, fmt["playoff"]:].sum())
        else:
            r["title"] = float(P[t, 0])
            r["top"] = float(P[t, :fmt["top"]].sum())
            r["rel"] = float(P[t, T - fmt["rel"]:].sum()) if fmt["rel"] else 0.0
            r["relpo"] = float(P[t, T - fmt["rel"] - fmt["relpo"]:T - fmt["rel"]].sum()) if fmt["relpo"] else None
        rows.append(r)
    rows.sort(key=lambda r: (r["xpos"], -r["pts"], r["name"]))
    return rows
