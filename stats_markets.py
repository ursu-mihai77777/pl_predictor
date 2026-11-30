"""
stats_markets.py -- statistici de meci (cornere, cartonașe, suturi pe poartă, suturi, faulturi): model simplu pe echipă + probabilități pentru linii «Peste / Sub».

De ce există: pe lângă 1X2 / goluri, casele oferă piețe de statistici. Aici NU pretind că bat casa (n-am cotele lor pentru aceste piețe): modelul spune
doar cât de bine se pot prezice aceste totaluri din istoricul echipelor, față de o medie simplă a ligii (vezi `stats_experiment.py`, README 8.22).
Pagina arată DOAR piețele care au trecut testul pe istoric; restul rămân ascunse.

Model (valabil doar pentru campionatele din date: Premier League, La Liga, Serie A, Bundesliga, Ligue 1):
  * fiecare echipă are, pentru fiecare statistică, un indice «de atac» F (cât produce față de media ligii) și unul «de apărare» A (cât lasă adversarul să producă);
    ambele se estimează din meciurile trecute cu o medie ponderată exponențial (greutatea scade cu `d` la fiecare meci), trasă spre 1 cu `k` meciuri-fantomă;
  * numărul așteptat al gazdei = media gazdelor din ligă × F(gazdă) × A(oaspete); invers pentru oaspete;
  * totalul = binomială negativă (varianța e mai mare decât la Poisson) cu parametrul de dispersie `r`, ales pe sezoane vechi;
  * fără scurgere de date: predicția unui meci folosește doar meciuri de DINAINTE de ziua lui (zilele se procesează în grupuri).
Ce NU face: nu știe arbitrul, miza, vremea, lotul; nu e testat pe cupe europene (nu am statistici de acolo), deci nu se aplică acolo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# statistica -> (coloana gazdă, coloana oaspete, etichetă, linii standard)
STATS = {
    "corners": ("HomeCorners", "AwayCorners", "Cornere", (8.5, 9.5, 10.5, 11.5)),
    "cards": ("HomeCards", "AwayCards", "Cartonașe (galbene + roșii)", (2.5, 3.5, 4.5, 5.5)),
    "sot": ("HomeTarget", "AwayTarget", "Suturi pe poartă", (7.5, 8.5, 9.5, 10.5)),
    "shots": ("HomeShots", "AwayShots", "Suturi", (22.5, 24.5, 26.5)),
    "fouls": ("HomeFouls", "AwayFouls", "Faulturi", (22.5, 24.5, 26.5)),
}
DEFAULT_PARAMS = {"d": 0.95, "k": 5.0}
MU_DECAY = 0.9993               # mediile ligii: jumătate de viață ~1000 de meciuri (~2,7 sezoane)
MIN_LEAGUE_N = 60               # sub atâtea meciuri în ligă nu dau predicție
MIN_TEAM_N = 6.0                # greutatea minimă de date a unei echipe (suma greutăților) ca să primească predicție


def add_cards(df: pd.DataFrame) -> pd.DataFrame:
    """Adaugă HomeCards / AwayCards = galbene + roșii (un cartonaș roșu direct numără 1; casele diferă în regula lor)."""
    out = df.copy()
    for side in ("Home", "Away"):
        out[f"{side}Cards"] = out[f"{side}Yellow"].astype(float) + out[f"{side}Red"].astype(float)
    return out


class RateModel:
    """Starea online a unei statistici: indici F / A pe echipă + media gazdelor / oaspeților pe ligă."""

    def __init__(self, d: float = 0.95, k: float = 5.0):
        self.d, self.k = float(d), float(k)
        self.team: dict = {}        # echipă -> [numF, denF, numA, denA]
        self.league: dict = {}      # ligă -> [sumH, sumA, w, n]

    # --- citire -----------------------------------------------------------
    def _mu(self, league):
        s = self.league.get(league)
        if not s or s[3] < MIN_LEAGUE_N or s[2] <= 0:
            return None
        return s[0] / s[2], s[1] / s[2]

    def _idx(self, team):
        t = self.team.get(team)
        if t is None:
            return 1.0, 1.0, 0.0
        F = (self.k + t[0]) / (self.k + t[1])
        A = (self.k + t[2]) / (self.k + t[3])
        return F, A, t[1]

    def predict(self, league, home, away):
        """(λ gazdă, λ oaspete) sau None dacă ligii îi lipsește istoricul sau o echipă are prea puține meciuri."""
        mu = self._mu(league)
        if mu is None:
            return None
        Fh, Ah, wh = self._idx(home)
        Fa, Aa, wa = self._idx(away)
        if wh < MIN_TEAM_N or wa < MIN_TEAM_N:
            return None
        return mu[0] * Fh * Aa, mu[1] * Fa * Ah

    # --- actualizare ------------------------------------------------------
    def update(self, league, home, away, xh, xa):
        mu = self._mu(league)
        if mu is not None:
            Fh, Ah, _ = self._idx(home)
            Fa, Aa, _ = self._idx(away)
            # F al gazdei: ce a produs, împărțit la media ligii și la apărarea adversarului; A al gazdei: ce a lăsat adversarul să producă, împărțit la media ligii și la F al lui
            self._upd(home, f=xh / max(mu[0] * max(Aa, 0.3), 1e-9), a=xa / max(mu[1] * max(Fa, 0.3), 1e-9))
            self._upd(away, f=xa / max(mu[1] * max(Ah, 0.3), 1e-9), a=xh / max(mu[0] * max(Fh, 0.3), 1e-9))
        s = self.league.setdefault(league, [0.0, 0.0, 0.0, 0])
        s[0] = s[0] * MU_DECAY + xh
        s[1] = s[1] * MU_DECAY + xa
        s[2] = s[2] * MU_DECAY + 1.0
        s[3] += 1

    def _upd(self, team, f, a):
        t = self.team.setdefault(team, [0.0, 0.0, 0.0, 0.0])
        t[0] = t[0] * self.d + f
        t[1] = t[1] * self.d + 1.0
        t[2] = t[2] * self.d + a
        t[3] = t[3] * self.d + 1.0


def walk(df: pd.DataFrame, stat: str, d: float = 0.95, k: float = 5.0, league_col: str = "Division", home_col: str = "HomeTeam", away_col: str = "AwayTeam",
         date_col: str = "Date", return_model: bool = False):
    """Parcurge meciurile în ordinea datei și întoarce, pentru fiecare rând, (lam_h, lam_a, mu_h, mu_a) calculate DOAR din meciurile dinainte de ziua lui
    (cu `return_model=True` întoarce și starea finală, după toate meciurile, pentru meciurile viitoare).
    `mu_*` = media ligii (fără echipe), baza de comparație «medie simplă». Rânduri fără predicție: NaN. Ordinea rândurilor rămâne cea din `df`."""
    hc, ac = STATS[stat][0], STATS[stat][1]
    d_ = df[[date_col, league_col, home_col, away_col, hc, ac]].reset_index(drop=True)
    n = len(d_)
    out = np.full((n, 4), np.nan)
    m = RateModel(d, k)
    order = np.argsort(d_[date_col].to_numpy(), kind="stable")
    dates = d_[date_col].to_numpy()[order]
    lg, hm, aw = d_[league_col].to_numpy()[order], d_[home_col].to_numpy()[order], d_[away_col].to_numpy()[order]
    xh, xa = d_[hc].to_numpy(float)[order], d_[ac].to_numpy(float)[order]
    i = 0
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        for q in range(i, j):                        # întâi toate predicțiile zilei...
            p = m.predict(lg[q], hm[q], aw[q])
            mu = m._mu(lg[q])
            if mu is not None:
                out[order[q], 2], out[order[q], 3] = mu
            if p is not None:
                out[order[q], 0], out[order[q], 1] = p
        for q in range(i, j):                        # ...apoi actualizarea
            if np.isfinite(xh[q]) and np.isfinite(xa[q]):
                m.update(lg[q], hm[q], aw[q], xh[q], xa[q])
        i = j
    res = pd.DataFrame(out, columns=["lam_h", "lam_a", "mu_h", "mu_a"])
    return (res, m) if return_model else res


def final_model(df: pd.DataFrame, stat: str, d: float = 0.95, k: float = 5.0, league_col: str = "Competition", home_col: str = "HomeId", away_col: str = "AwayId",
                date_col: str = "Date") -> RateModel:
    """Modelul după TOATE meciurile din `df` (pentru meciurile viitoare)."""
    hc, ac = STATS[stat][0], STATS[stat][1]
    m = RateModel(d, k)
    x = df.dropna(subset=[hc, ac]).sort_values(date_col, kind="stable")
    dates = x[date_col].to_numpy()
    lg, hm, aw = x[league_col].to_numpy(), x[home_col].to_numpy(), x[away_col].to_numpy()
    xh, xa = x[hc].to_numpy(float), x[ac].to_numpy(float)
    n, i = len(x), 0
    while i < n:
        j = i
        while j < n and dates[j] == dates[i]:
            j += 1
        for q in range(i, j):
            m.update(lg[q], hm[q], aw[q], xh[q], xa[q])
        i = j
    return m


# ---------------------------------------------------------------------------
# distribuții
# ---------------------------------------------------------------------------
def nb_sf(line, mean, r):
    """P(X > line) pentru X ~ binomială negativă cu media `mean` și dispersia `r` (varianța = m + m²/r). `line` de forma x.5."""
    from scipy.stats import nbinom
    mean = np.asarray(mean, float)
    p = r / (r + mean)
    return nbinom.sf(np.floor(line), r, p)


def nb_loglik(y, mean, r) -> float:
    from scipy.stats import nbinom
    mean = np.asarray(mean, float)
    p = r / (r + mean)
    return float(nbinom.logpmf(np.asarray(y, float), r, p).sum())


def fit_dispersion(y, mean, grid=(2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 150, 250, 500)) -> float:
    """r care maximizează verosimilitatea pe datele de selecție."""
    best = max(grid, key=lambda r: nb_loglik(y, mean, r))
    return float(best)


def prob_home_more(lam_h, lam_a, r_side: float, kmax: int = 40):
    """P(gazdele > oaspeții) pentru două binomiale negative independente (folosit la «mai multe cornere / suturi»). Primește scalari sau vectori (întoarce la fel)."""
    from scipy.stats import nbinom
    lh, la = np.atleast_1d(np.asarray(lam_h, float)), np.atleast_1d(np.asarray(lam_a, float))
    ks = np.arange(kmax + 1)[None, :]
    ph = nbinom.pmf(ks, r_side, r_side / (r_side + lh[:, None]))
    pa = nbinom.pmf(ks, r_side, r_side / (r_side + la[:, None]))
    ca = np.cumsum(pa, axis=1)
    out = (ph[:, 1:] * ca[:, :-1]).sum(axis=1)
    return float(out[0]) if np.ndim(lam_h) == 0 and np.ndim(lam_a) == 0 else out


def home_more_cond(lam_h, lam_a, r_side: float):
    """P(gazdele > oaspeții) condiționat de «nu e egalitate»: P(H>A) / (P(H>A) + P(A>H))."""
    ph = prob_home_more(lam_h, lam_a, r_side)
    pa = prob_home_more(lam_a, lam_h, r_side)
    return ph / (ph + pa)


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibrator(p, y, min_n: int = 300):
    """Recalibrare logistică p' = σ(a·logit(p) + b), ajustată pe predicții trecute (nu pe test). `a` e limitat la [0.3, 1.5]. None dacă sunt prea puține date sau o singură clasă."""
    from sklearn.linear_model import LogisticRegression
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() < min_n or len(np.unique(y[ok])) < 2:
        return None
    m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p[ok])[:, None], y[ok])
    return float(np.clip(m.coef_[0][0], 0.3, 1.5)), float(m.intercept_[0])


def apply_calibrator(p, cal):
    if cal is None:
        return np.asarray(p, float)
    a, b = cal
    return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))


@dataclass
class StatPred:
    stat: str
    lam_h: float
    lam_a: float
    mean: float
    r: float

    def p_over(self, line: float) -> float:
        return float(nb_sf(line, self.mean, self.r))
