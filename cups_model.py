"""
cups_model.py
=============
Model pentru meciurile din cupele europene (Champions League acum), construit pe
tabelul de meciuri din european_cups.py.

Ce intră în predicție (exact ce ai cerut: ultimele 5, H2H, formă):
  * Elo propriu, CROSS-COMPETIȚIE: același rating se actualizează la meciurile de
    campionat și la cele de cupă, deci cluburi din țări diferite devin comparabile
    prin rezultatele din cupele europene (cum face și ClubElo).
  * Forma pe ULTIMELE 5 meciuri din TOATE competițiile (campionat + cupă): puncte,
    diferență de gol, și "performanță peste așteptări" (rezultat real minus cel
    așteptat de Elo -- diferențiază 3 puncte cu o echipă mică de 3 puncte cu una mare).
  * Head-to-head: toate întâlnirile directe din date (cupă + campionat, ultimii 8 ani),
    micșorate spre neutru când sunt puține (două întâlniri nu fac o lege).
  * Odihnă (zile de la ultimul meci), aglomerarea din ultimele 14 zile, etapa
    eliminatorie, returul unei dubluri (+ rezultatul tur), meci pe teren neutru (finala).

Două modele combinate:
  1. regresie logistică multinomială pe aceste feature-uri -> P(H), P(D), P(A);
  2. regresie Poisson pentru golurile gazdei și oaspetelui (+ corecția Dixon-Coles
     pentru scoruri mici) -> scor, Peste/Sub, BTTS, și o a doua estimare 1X2.
Amestecul și cele două modele sunt evaluate WALK-FORWARD pe sezoanele reale de
Champions League (antrenat DOAR pe trecut, testat pe sezonul următor).
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.preprocessing import StandardScaler

from poisson_model import score_matrix, market_probabilities, most_likely_score_for_outcome

logger = logging.getLogger("pl_predictor.cups_model")

OUTCOMES = ["H", "D", "A"]
NEUTRAL_PTS = 1.35        # puncte/meci medii (valoare neutră pentru forma "micșorată")
NEUTRAL_GOALS = 1.4
FORM_N = 5                # ULTIMELE 5 meciuri (cerință explicită)
FORM_WINDOW_DAYS = 120    # un meci mai vechi de atât nu mai spune nimic despre forma curentă
FORM_SHRINK_K = 2.0
H2H_YEARS = 8
H2H_SHRINK_K = 3.0


@dataclass
class EloConfig:
    # Valorile au fost alese pe grilă, pe sezoanele CL 2016-21 (validare) și CONFIRMATE pe 2021-26 (hold-out):
    # log-loss 0.921 / 0.917, față de 0.927 / 0.923 cu valorile "clasice" (K=20/30, avantaj teren 65).
    # K mic pe campionat (8) = ratingul nu sare la fiecare rezultat; regresia spre medie între sezoane a ÎNrăutățit (0.96).
    k_domestic: float = 8.0
    k_cup: float = 25.0
    home_adv: float = 85.0
    init: float = 1500.0
    init_unknown_country: float = 1400.0   # club din țară fără campionat în date: pornește mai jos
    newcomer_offset: float = -50.0         # club nou într-o țară cunoscută (promovat) vs. media țării
    season_regress: float = 0.0            # fracția cu care rating-ul revine spre media țării la început de sezon


def _is_neutral(stage: str) -> bool:
    s = (stage or "").strip().lower()
    return s in ("final", "finals, final")


def _result_value(hg: int, ag: int) -> float:
    return 1.0 if hg > ag else (0.5 if hg == ag else 0.0)


def _margin_mult(gd: int) -> float:
    gd = abs(gd)
    return 1.0 if gd <= 1 else (1.5 if gd == 2 else (11 + gd) / 8.0)


def _new_deque() -> deque:
    return deque(maxlen=12)       # funcție la nivel de modul (nu lambda) -> starea poate fi salvată cu joblib/pickle


@dataclass
class _Game:
    date: pd.Timestamp
    opp: str
    gf: int
    ga: int
    venue: str       # "H" / "A" / "N"
    comp: str
    perf: float      # rezultat real - rezultat așteptat (Elo)

    @property
    def pts(self) -> int:
        return 3 if self.gf > self.ga else (1 if self.gf == self.ga else 0)


class RatingState:
    """Starea cumulată (Elo + istoric) după ce a fost procesat un șir de meciuri."""

    def __init__(self, cfg: EloConfig | None = None) -> None:
        self.cfg = cfg or EloConfig()
        self.elo: dict[str, float] = {}
        self.games: dict[str, deque] = defaultdict(_new_deque)
        self.h2h: dict[tuple, list] = defaultdict(list)       # (id_a, id_b sortate) -> [(date, home, hg, ag, comp)]
        self.ko_legs: dict[tuple, tuple] = {}                 # (pereche, sezon) -> (date, home, hg, ag)
        self.last_date: pd.Timestamp | None = None
        self.n_matches: dict[str, int] = defaultdict(int)

    # -- rating-uri -------------------------------------------------------
    def _country_mean(self, country: str) -> float | None:
        vals = [v for k, v in self.elo.items() if k.split(":", 1)[0] == country]
        return float(np.mean(vals)) if len(vals) >= 5 else None

    def rating(self, club: str, register: bool = False) -> float:
        if club in self.elo:
            return self.elo[club]
        country = club.split(":", 1)[0]
        mean = self._country_mean(country)
        r = (mean + self.cfg.newcomer_offset) if mean is not None else (
            self.cfg.init if country in ("ENG", "ESP", "ITA", "GER", "BEL") else self.cfg.init_unknown_country)
        if register:
            self.elo[club] = r
        return r

    def regress_to_country_mean(self, frac: float) -> None:
        """La început de sezon, lotul se schimbă: trage fiecare rating spre media țării sale."""
        if frac <= 0:
            return
        by_country: dict[str, list[str]] = defaultdict(list)
        for k in self.elo:
            by_country[k.split(":", 1)[0]].append(k)
        for clubs in by_country.values():
            mean = float(np.mean([self.elo[c] for c in clubs]))
            for c in clubs:
                self.elo[c] += frac * (mean - self.elo[c])

    # -- feature-uri pentru un meci (înainte de a se juca) ------------------
    def _form(self, club: str, date: pd.Timestamp) -> dict:
        games = [g for g in self.games.get(club, ()) if (date - g.date).days <= FORM_WINDOW_DAYS and g.date < date]
        games = games[-FORM_N:]
        n = len(games)
        k = FORM_SHRINK_K
        pts = (sum(g.pts for g in games) + NEUTRAL_PTS * k) / (n + k)
        gf = (sum(g.gf for g in games) + NEUTRAL_GOALS * k) / (n + k)
        ga = (sum(g.ga for g in games) + NEUTRAL_GOALS * k) / (n + k)
        perf = sum(g.perf for g in games) / (n + k)
        last = [g for g in self.games.get(club, ()) if g.date < date]
        rest = (date - last[-1].date).days if last else 14
        cong = sum(1 for g in last if (date - g.date).days <= 14)
        return dict(pts=pts, gf=gf, ga=ga, gd=gf - ga, perf=perf, n=n, rest=min(rest, 14), cong=cong)

    def _h2h(self, home: str, away: str, date: pd.Timestamp) -> dict:
        key = tuple(sorted((home, away)))
        meetings = [m for m in self.h2h.get(key, ()) if 0 < (date - m[0]).days <= H2H_YEARS * 365]
        n = len(meetings)
        s_sum, gd_sum = 0.0, 0
        for _, h, hg, ag, _comp in meetings:
            gf, ga = (hg, ag) if h == home else (ag, hg)       # din perspectiva gazdei ACTUALE
            s_sum += _result_value(gf, ga)
            gd_sum += gf - ga
        return dict(score=(s_sum - 0.5 * n) / (n + H2H_SHRINK_K), gd=gd_sum / (n + H2H_SHRINK_K), n=n)

    def features(self, home: str, away: str, date: pd.Timestamp, stage: str = "", stage_type: str = "league",
                 season: str = "", cup: bool = True) -> dict:
        neutral = _is_neutral(stage)
        eh, ea = self.rating(home), self.rating(away)
        elo_diff = eh + (0.0 if neutral else self.cfg.home_adv) - ea
        fh, fa = self._form(home, date), self._form(away, date)
        h2h = self._h2h(home, away, date)

        leg2, leg1_gd = 0, 0.0
        if stage_type == "knockout" and not neutral:
            prev = self.ko_legs.get((tuple(sorted((home, away))), season))
            if prev is not None and 0 < (date - prev[0]).days <= 40:
                leg2 = 1
                _, ph, phg, pag = prev
                leg1_gd = float((phg - pag) if ph == home else (pag - phg))

        return dict(
            elo_home=eh, elo_away=ea, elo_diff=elo_diff,
            elo_avg=(eh + ea) / 2.0 - 1500.0,
            form_pts_diff=fh["pts"] - fa["pts"], form_gd_diff=fh["gd"] - fa["gd"],
            form_perf_diff=fh["perf"] - fa["perf"],
            hgf5=fh["gf"], hga5=fh["ga"], agf5=fa["gf"], aga5=fa["ga"],
            form_pts_home=fh["pts"], form_pts_away=fa["pts"], form_n_home=fh["n"], form_n_away=fa["n"],
            rest_home=fh["rest"], rest_away=fa["rest"], rest_diff=fh["rest"] - fa["rest"],
            cong_diff=fh["cong"] - fa["cong"],
            h2h_score=h2h["score"], h2h_gd=h2h["gd"], h2h_n=h2h["n"],
            is_ko=1 if stage_type == "knockout" else 0, leg2=leg2, leg1_gd=leg1_gd, leg2_gd=leg2 * leg1_gd,
            neutral=1 if neutral else 0, is_cup=1 if cup else 0,
        )

    # -- actualizare după un meci jucat -----------------------------------
    def update(self, home: str, away: str, date: pd.Timestamp, hg: int, ag: int, comp: str, stage: str = "",
               stage_type: str = "league", season: str = "", cup: bool = True) -> None:
        cfg = self.cfg
        neutral = _is_neutral(stage)
        eh, ea = self.rating(home, register=True), self.rating(away, register=True)
        diff = eh + (0.0 if neutral else cfg.home_adv) - ea
        exp_h = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        s_h = _result_value(hg, ag)
        k = cfg.k_cup if cup else cfg.k_domestic
        delta = k * _margin_mult(hg - ag) * (s_h - exp_h)
        self.elo[home], self.elo[away] = eh + delta, ea - delta

        self.games[home].append(_Game(date, away, hg, ag, "N" if neutral else "H", comp, s_h - exp_h))
        self.games[away].append(_Game(date, home, ag, hg, "N" if neutral else "A", comp, (1 - s_h) - (1 - exp_h)))
        self.h2h[tuple(sorted((home, away)))].append((date, home, hg, ag, comp))
        if stage_type == "knockout":
            self.ko_legs[(tuple(sorted((home, away))), season)] = (date, home, hg, ag)
        self.n_matches[home] += 1
        self.n_matches[away] += 1
        self.last_date = date


def build_feature_table(matches: pd.DataFrame, cfg: EloConfig | None = None) -> tuple[pd.DataFrame, RatingState]:
    """Parcurge meciurile JUCATE în ordine cronologică; pentru fiecare calculează feature-urile
    cu informația de DINAINTE de meci (fără scurgeri din viitor), apoi actualizează starea."""
    played = matches[matches["Played"] & ~matches["Awarded"] & ~matches["Cancelled"]].copy()
    played = played.sort_values(["Date", "Kickoff"], kind="stable").reset_index(drop=True)
    state = RatingState(cfg)
    rows = []
    prev_season = None
    for r in played.itertuples(index=False):
        if prev_season is not None and r.Season != prev_season and r.Date.month >= 7:
            state.regress_to_country_mean(state.cfg.season_regress)
        prev_season = r.Season
        cup = not str(r.Competition).startswith("LEAGUE_")      # CL (și, ulterior, EL/ECL) = cupă; LEAGUE_* = campionat
        f = state.features(r.HomeId, r.AwayId, r.Date, r.Stage, r.StageType, r.Season, cup=cup)
        hg, ag = int(r.FTHG), int(r.FTAG)
        f.update(Date=r.Date, Season=r.Season, Competition=r.Competition, Stage=r.Stage, StageType=r.StageType,
                 HomeId=r.HomeId, AwayId=r.AwayId, FTHG=hg, FTAG=ag,
                 Result="H" if hg > ag else ("A" if hg < ag else "D"))
        rows.append(f)
        state.update(r.HomeId, r.AwayId, r.Date, hg, ag, r.Competition, r.Stage, r.StageType, r.Season, cup=cup)
    return pd.DataFrame(rows), state


# ---------------------------------------------------------------------------
# Modele
# ---------------------------------------------------------------------------
OUTCOME_FEATURES = [
    "elo_diff", "form_pts_diff", "form_gd_diff", "form_perf_diff", "rest_diff", "cong_diff",
    "h2h_score", "h2h_gd", "is_ko", "leg2", "leg1_gd", "neutral",
]
GOAL_FEATURES = ["elo_diff", "elo_avg", "hgf5", "hga5", "agf5", "aga5", "is_cup", "neutral"]

# CONFIGURAȚIA FINALĂ (aleasă pe backtest walk-forward, 1372 meciuri CL reale 2016-17..2025-26; vezi README):
# forma / H2H / odihna NU îmbunătățesc măsurabil peste Elo, deci NU intră în regresia logistică;
# rămân calculate și afișate ca context. "leg2_gd" = diferența de goluri din tur, activă doar la retur.
FINAL_OUTCOME_FEATURES = ["elo_diff", "leg2_gd", "is_cup"]   # is_cup: modelul e antrenat și pe campionate (mai multe egaluri); indicatorul recalibrează egalurile pentru CL
FINAL_C = 0.3
FINAL_BLEND_W = 0.75      # pondere LR; restul = modelul Poisson/Dixon-Coles


@dataclass
class OutcomeModel:
    scaler: StandardScaler
    clf: LogisticRegression
    features: list

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        proba = self.clf.predict_proba(self.scaler.transform(X[self.features].to_numpy(float)))
        order = [list(self.clf.classes_).index(c) for c in OUTCOMES]
        return proba[:, order]


def fit_outcome_model(train: pd.DataFrame, features: list | None = None, C: float = 0.3,
                      sample_weight: np.ndarray | None = None) -> OutcomeModel:
    features = features or OUTCOME_FEATURES
    scaler = StandardScaler().fit(train[features].to_numpy(float))
    clf = LogisticRegression(C=C, max_iter=2000)
    clf.fit(scaler.transform(train[features].to_numpy(float)), train["Result"], sample_weight=sample_weight)
    return OutcomeModel(scaler, clf, features)


@dataclass
class GoalModel:
    scaler: StandardScaler
    home: PoissonRegressor
    away: PoissonRegressor
    rho: float
    features: list

    def expected_goals(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Z = self.scaler.transform(X[self.features].to_numpy(float))
        return self.home.predict(Z), self.away.predict(Z)

    def matrices(self, X: pd.DataFrame, max_goals: int = 8) -> list[pd.DataFrame]:
        lam, mu = self.expected_goals(X)
        return [score_matrix(float(l), float(m), self.rho, max_goals=max_goals) for l, m in zip(lam, mu)]

    def outcome_proba(self, X: pd.DataFrame) -> np.ndarray:
        out = []
        for m in self.matrices(X):
            mk = market_probabilities(m)
            out.append([mk["home_win"], mk["draw"], mk["away_win"]])
        return np.array(out)


def _estimate_rho(hg: np.ndarray, ag: np.ndarray, lam: np.ndarray, mu: np.ndarray) -> float:
    """Rho Dixon-Coles prin grilă 1-D pe log-verosimilitatea celor 4 scoruri mici (restul nu depinde de rho)."""
    best, best_ll = 0.0, -np.inf
    low = (hg <= 1) & (ag <= 1)
    h, a, l, m = hg[low], ag[low], lam[low], mu[low]
    for rho in np.arange(-0.25, 0.101, 0.01):
        tau = np.ones(len(h))
        tau = np.where((h == 0) & (a == 0), 1 - l * m * rho, tau)
        tau = np.where((h == 0) & (a == 1), 1 + l * rho, tau)
        tau = np.where((h == 1) & (a == 0), 1 + m * rho, tau)
        tau = np.where((h == 1) & (a == 1), 1 - rho, tau)
        if np.any(tau <= 0):
            continue
        ll = np.log(tau).sum()
        if ll > best_ll:
            best, best_ll = float(rho), ll
    return best


def fit_goal_model(train: pd.DataFrame, features: list | None = None, alpha: float = 1.0) -> GoalModel:
    features = features or GOAL_FEATURES
    scaler = StandardScaler().fit(train[features].to_numpy(float))
    Z = scaler.transform(train[features].to_numpy(float))
    home = PoissonRegressor(alpha=alpha, max_iter=1000).fit(Z, train["FTHG"])
    away = PoissonRegressor(alpha=alpha, max_iter=1000).fit(Z, train["FTAG"])
    rho = _estimate_rho(train["FTHG"].to_numpy(), train["FTAG"].to_numpy(), home.predict(Z), away.predict(Z))
    return GoalModel(scaler, home, away, rho, features)


# ---------------------------------------------------------------------------
# Metrici
# ---------------------------------------------------------------------------
def score_probs(y: pd.Series, proba: np.ndarray) -> dict:
    idx = y.map({o: i for i, o in enumerate(OUTCOMES)}).to_numpy()
    p = np.clip(proba, 1e-9, 1)
    p = p / p.sum(axis=1, keepdims=True)
    onehot = np.eye(3)[idx]
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    return dict(
        n=len(y), accuracy=float((pred == idx).mean()),
        log_loss=float(-np.log(p[np.arange(len(idx)), idx]).mean()),
        brier=float(((p - onehot) ** 2).sum(axis=1).mean()),
        acc_conf55=float((pred == idx)[conf >= 0.55].mean()) if (conf >= 0.55).any() else float("nan"),
        n_conf55=int((conf >= 0.55).sum()),
        acc_conf65=float((pred == idx)[conf >= 0.65].mean()) if (conf >= 0.65).any() else float("nan"),
        n_conf65=int((conf >= 0.65).sum()),
    )


@dataclass
class BacktestResult:
    predictions: pd.DataFrame
    by_model: dict = field(default_factory=dict)


def walk_forward(feat: pd.DataFrame, test_seasons: list[str], train_on: str = "all",
                 blend_weights: tuple = (0.0, 0.25, 0.5, 0.75, 1.0), comps: tuple = ("CL",)) -> BacktestResult:
    """Pentru fiecare sezon de test: antrenează DOAR pe meciurile dinaintea primului meci al sezonului din `comps`,
    prezice meciurile din `comps` ale sezonului (implicit CL; pentru campionate: ("LEAGUE_ENG", ...)).
    `train_on`: 'cl' (doar cupă) sau 'all' (cupă + campionate). Elo-ul din feature-uri e calculat cronologic,
    deci fiecare meci vede doar trecutul lui."""
    chunks = []
    comps = tuple(comps)
    for s in test_seasons:
        test = feat[feat["Competition"].isin(comps) & (feat["Season"] == s)]
        if test.empty:
            continue
        cutoff = test["Date"].min()
        train = feat[feat["Date"] < cutoff]
        if train_on == "cl":
            train = train[train["Competition"] == "CL"]
        if len(train) < 200:
            continue
        om = fit_outcome_model(train, features=FINAL_OUTCOME_FEATURES, C=FINAL_C)
        om_full = fit_outcome_model(train)                       # toate feature-urile (formă, H2H, odihnă...) -- pentru comparație
        gm = fit_goal_model(train)
        p_lr = om.predict_proba(test)
        p_full = om_full.predict_proba(test)
        p_dc = gm.outcome_proba(test)
        # baza: frecvențele din antrenare, pentru comparație
        in_scope = train["Competition"].isin(comps)
        freq = train[in_scope]["Result"].value_counts(normalize=True) if in_scope.any() else train["Result"].value_counts(normalize=True)
        base = np.tile([freq.get(o, 1 / 3) for o in OUTCOMES], (len(test), 1))
        # "doar Elo": un singur feature
        om_elo = fit_outcome_model(train, features=["elo_diff"])
        p_elo = om_elo.predict_proba(test)
        d = test[["Date", "Season", "Competition", "Stage", "HomeId", "AwayId", "FTHG", "FTAG", "Result"]].copy()
        for name, p in (("base", base), ("elo", p_elo), ("lr", p_lr), ("lr_full", p_full), ("dc", p_dc)):
            for j, o in enumerate(OUTCOMES):
                d[f"p_{name}_{o}"] = p[:, j]
        for w in blend_weights:
            pb = w * p_lr + (1 - w) * p_dc
            for j, o in enumerate(OUTCOMES):
                d[f"p_blend{w}_{o}"] = pb[:, j]
        lam, mu = gm.expected_goals(test)
        d["lam"], d["mu"] = lam, mu
        chunks.append(d)
    preds = pd.concat(chunks, ignore_index=True)
    names = ["base", "elo", "lr", "lr_full", "dc"] + [f"blend{w}" for w in blend_weights]
    by_model = {n: score_probs(preds["Result"], preds[[f"p_{n}_{o}" for o in OUTCOMES]].to_numpy()) for n in names}
    return BacktestResult(preds, by_model)


# ---------------------------------------------------------------------------
# Predictor final (antrenat pe tot trecutul) + predicții pentru meciuri viitoare
# ---------------------------------------------------------------------------
@dataclass
class CupPredictor:
    state: RatingState
    outcome_model: OutcomeModel
    goal_model: GoalModel
    blend_w: float                      # pondere pentru modelul logistic în amestec
    trained_until: pd.Timestamp
    registry: object = None

    def _feature_frame(self, fixtures: pd.DataFrame) -> pd.DataFrame:
        """Feature-urile fiecărui meci din `fixtures` (aceleași pentru predicții și pentru matricea de scor)."""
        rows = []
        for r in fixtures.itertuples(index=False):
            comp = getattr(r, "Competition", None)
            comp = "CL" if comp is None or (isinstance(comp, float) and pd.isna(comp)) else comp
            is_cup = not str(comp).startswith("LEAGUE_")        # campionat -> cup=False (is_cup=0, fără faze eliminatorii/tur-retur)
            stage = getattr(r, "Stage", "") or ""
            stype = (getattr(r, "StageType", None) or ("knockout" if re_ko(stage) else "league")) if is_cup else "league"
            season = getattr(r, "Season", "") or ""
            f = self.state.features(r.HomeId, r.AwayId, pd.Timestamp(r.Date), stage, stype, season, cup=is_cup)
            # turul poate fi dat manual (dacă nu e în date): Leg1GD = goluri(gazda de acum) - goluri(oaspete de acum) în tur
            leg1 = getattr(r, "Leg1GD", None)
            if is_cup and leg1 is not None and not pd.isna(leg1):
                f["leg2"], f["leg1_gd"], f["leg2_gd"] = 1, float(leg1), float(leg1)
            rows.append(f)
        return pd.DataFrame(rows)

    def score_matrices(self, fixtures: pd.DataFrame, max_goals: int = 8) -> list[pd.DataFrame]:
        """Matricea de scor (Poisson/Dixon-Coles) a fiecărui meci: celula [i, j] = P(gazdele i goluri, oaspeții j goluri).
        Exact aceeași matrice din care vin Peste/Sub și «ambele marchează» din `predict`."""
        return self.goal_model.matrices(self._feature_frame(fixtures), max_goals=max_goals)

    def predict(self, fixtures: pd.DataFrame, features: pd.DataFrame | None = None) -> pd.DataFrame:
        """`fixtures`: coloane Date, HomeId, AwayId, (opțional Stage, StageType, Season, Competition).
        `features`: opțional, feature-urile deja calculate «la data meciului» (aceeași ordine ca `fixtures`), pentru meciuri DEJA JUCATE:
        starea finală a ratingurilor ar conține rezultatele de după meci. Fără ele, se calculează din starea curentă (meciuri viitoare)."""
        X = self._feature_frame(fixtures) if features is None else features.reset_index(drop=True)
        assert len(X) == len(fixtures), "features și fixtures trebuie să aibă același număr de rânduri"
        p_lr = self.outcome_model.predict_proba(X)
        mats = self.goal_model.matrices(X)
        p_dc = np.array([[(mk := market_probabilities(m))["home_win"], mk["draw"], mk["away_win"]] for m in mats])
        p = self.blend_w * p_lr + (1 - self.blend_w) * p_dc
        p = p / p.sum(axis=1, keepdims=True)

        out = fixtures[[c for c in ("Date", "HomeId", "AwayId", "Stage") if c in fixtures.columns]].reset_index(drop=True).copy()
        out["Competition"] = (fixtures["Competition"].fillna("CL").to_numpy() if "Competition" in fixtures.columns else "CL")
        out["ProbHome"], out["ProbDraw"], out["ProbAway"] = p[:, 0], p[:, 1], p[:, 2]
        pred = p.argmax(axis=1)
        out["PredictedResult"] = [OUTCOMES[i] for i in pred]
        out["Confidence"] = p.max(axis=1)
        lam, mu = self.goal_model.expected_goals(X)
        out["ExpHomeGoals"], out["ExpAwayGoals"] = lam, mu
        scores, score_p, o15, o25, o35, btts = [], [], [], [], [], []
        for m, res in zip(mats, out["PredictedResult"]):
            h, a = most_likely_score_for_outcome(m, res)       # scorul e ales CONSISTENT cu rezultatul prezis
            scores.append(f"{h}-{a}")
            score_p.append(float(m.to_numpy()[h, a]))          # cât de probabil e EXACT acel scor (de regulă ~8-13%)
            o15.append(market_probabilities(m, 1.5)["over_1.5"])
            mk25 = market_probabilities(m, 2.5)
            o25.append(mk25["over_2.5"])
            btts.append(mk25["btts_yes"])
            o35.append(market_probabilities(m, 3.5)["over_3.5"])
        out["PredictedScore"] = scores
        out["ScoreProb"] = score_p
        out["ProbOver1.5"], out["ProbOver2.5"], out["ProbOver3.5"], out["ProbBTTS"] = o15, o25, o35, btts
        # context afișabil
        out["EloHome"], out["EloAway"] = X["elo_home"].round(0).to_numpy(), X["elo_away"].round(0).to_numpy()
        out["FormPtsHome"], out["FormPtsAway"] = X["form_pts_home"].round(2).to_numpy(), X["form_pts_away"].round(2).to_numpy()
        out["H2H_N"], out["H2H_Score"] = X["h2h_n"].to_numpy(), X["h2h_score"].round(3).to_numpy()
        out["RestHome"], out["RestAway"] = X["rest_home"].to_numpy(), X["rest_away"].to_numpy()
        out["IsLeg2"], out["Leg1GD_used"] = X["leg2"].to_numpy(), X["leg1_gd"].to_numpy()
        return out


def re_ko(stage: str) -> bool:
    import re
    return bool(re.search(r"round of|quarter|semi|final|play-?off|knockout", stage or "", re.I))


def fit_predictor(feat: pd.DataFrame, state: RatingState, train_on: str = "all", blend_w: float = FINAL_BLEND_W,
                  registry=None) -> CupPredictor:
    train = feat if train_on == "all" else feat[feat["Competition"] == "CL"]
    return CupPredictor(state, fit_outcome_model(train, features=FINAL_OUTCOME_FEATURES, C=FINAL_C),
                        fit_goal_model(train), blend_w, trained_until=feat["Date"].max(), registry=registry)


def save_predictor(pred: CupPredictor, path) -> None:
    import joblib
    joblib.dump(pred, path)


def load_predictor(path) -> CupPredictor:
    import joblib
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Rezumate text pentru interfață: ultimele 5, H2H
# ---------------------------------------------------------------------------
def last_games_summary(state: RatingState, club: str, n: int = FORM_N, before: pd.Timestamp | None = None) -> list[dict]:
    games = list(state.games.get(club, ()))
    if before is not None:
        games = [g for g in games if g.date < before]
    return [dict(date=g.date.date().isoformat(), opp=g.opp, score=f"{g.gf}-{g.ga}", venue=g.venue, comp=g.comp,
                 result="W" if g.gf > g.ga else ("D" if g.gf == g.ga else "L")) for g in games[-n:]][::-1]


def h2h_summary(state: RatingState, home: str, away: str, before: pd.Timestamp | None = None, limit: int = 6) -> dict:
    key = tuple(sorted((home, away)))
    ms = [m for m in state.h2h.get(key, ()) if before is None or m[0] < before]
    w = d = l = 0
    for _, h, hg, ag, _c in ms:
        gf, ga = (hg, ag) if h == home else (ag, hg)
        w, d, l = w + (gf > ga), d + (gf == ga), l + (gf < ga)
    recent = [dict(date=m[0].date().isoformat(), home=m[1], score=f"{m[2]}-{m[3]}", comp=m[4]) for m in ms[-limit:]][::-1]
    return dict(n=len(ms), home_w=int(w), draws=int(d), home_l=int(l), recent=recent)
