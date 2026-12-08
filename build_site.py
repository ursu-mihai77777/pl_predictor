"""
build_site.py -- generează site-ul «Tabloul zilei» (un singur fișier HTML, fără server): toate meciurile din ultimele zile și din
următoarele, cu predicții, pronostic, evenimente neobișnuite și, pentru meciurile jucate, cât a nimerit modelul.

În Colab (date proaspete: rezultate football-data.co.uk, program + rezultate football-data.org cu cheia ta):
    !python build_site.py --fdorg-key $FOOTBALL_DATA_ORG_KEY --days-back 30 --days-ahead 14
Apoi deschide `site/index.html` (sau pune folderul `site/` pe GitHub Pages / orice hosting static: nu are nevoie de server).

Fără rețea (doar ce e în cache-ul openfootball):
    python build_site.py --offline --today 2026-10-24
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import config
import cups_inference as ci
import cups_history as ch
import cups_site as cs
import euro_fetch as ef
import odds_data as od


EXPORT_CSV_NAME = "istoric_predictii.csv"        # istoricul public al predicțiilor «forward», scris lângă pagină
EURO_CSV_NAME = "europa.csv"                       # fișierul tău (în folderul de date); are prioritate peste cel livrat cu codul
SHIPPED_EURO_CSV = Path(__file__).resolve().parent / "europa_2026_27.csv"


def find_euro_csv(euro_csv="auto"):
    """`"auto"`: `<PL_PREDICTOR_DIR>/europa.csv` dacă există, altfel `europa_2026_27.csv` de lângă cod, altfel nimic. `None`/`False` = fără CSV european.
    Orice alt text = calea dată (trebuie să existe: o cale greșită e eroare, nu se ignoră pe tăcute)."""
    if euro_csv in (None, False):
        return None
    if euro_csv == "auto":
        mine = Path(config.BASE_DIR) / EURO_CSV_NAME
        return mine if mine.exists() else (SHIPPED_EURO_CSV if SHIPPED_EURO_CSV.exists() else None)
    if not Path(euro_csv).exists():
        raise FileNotFoundError(f"--euro-csv: fișierul {euro_csv} nu există")
    return Path(euro_csv)


def build(out: str = "site/index.html", days_back: int = 30, days_ahead: int = 14, today=None, fdorg_key: str | None = None,
          fd_couk: bool = True, offline: bool = False, results_csv=None, refresh: bool = False, log=print,
          history_dir="default", now=None, with_odds: bool = True, odds=None, euro_csv="auto", euro_fetch: bool = False,
          odds_api_key: str | None = None, market_base: bool = True, simulate: bool = True, sim_n: int = 20000, payload_json=None,
          availability_key: str | None = None, with_stats: bool = True) -> dict:
    """Construiește motorul, datele site-ului și scrie fișierul. Întoarce payload-ul (pentru verificări).
    `history_dir`: folderul registrului de predicții (implicit `<PL_PREDICTOR_DIR>/history`; `None` = fără istoric). La fiecare rulare se adaugă
    predicțiile pentru meciurile de jucat și se leagă cele vechi de rezultate: ca istoricul să crească, folderul trebuie să rămână între rulări
    (în Colab: pe Drive). `now`: momentul rulării în UTC (implicit: acum).
    `with_odds`: încearcă să citească cotele Bet365 de la football-data.co.uk (sezonul curent + meciurile următoare); dacă nu merge, pagina se face fără
    rândul «Piață» și `meta.market.report` spune de ce. `odds`: un tabel de cote deja citit (are prioritate; pentru teste). Fără rețea (`offline`) nu se încearcă.
    `euro_fetch`: (doar cu `euro_csv="auto"`) ține la zi `<PL_PREDICTOR_DIR>/europa.csv`: îl creează/îmbină cu fișierul livrat și, fără `offline`, completează
    scorurile și orele de la ESPN (vezi `euro_fetch.py`); orice eșec e raportat în jurnal și în pagină, iar CSV-ul rămâne cum era.
    `odds_api_key`: cheia The Odds API (plan gratuit) pentru cotele meciurilor de jucat din Champions / Europa / Conference League (vezi `odds_api.py`); fără ea, doar campionatele au cote.
    `market_base`: meciurile cu cote primesc ca probabilități pe cele ale pieței (fără marjă), cu ponderea modelului din etalon (vezi `market_base.py`); `False` = doar modelul.
    `payload_json`: dacă e dat, scrie și datele paginii ca JSON (pentru `telegram_alerts.py`; același conținut ca cel din pagină).
    `simulate`: simulări Monte Carlo ale clasamentelor (faza de ligă CL/EL/ECL + cele 5 campionate, doar cu calendar complet în date), `sim_n` repetări; vezi `simulate.py`.
    `availability_key`: cheia API-Football (plan gratuit) pentru loturile de start și absenți ai meciurilor de azi / mâine (vezi `availability.py`; nu schimbă probabilitățile 1X2).
    `with_stats`: statisticile de meci (cornere, cartonașe, suturi, faulturi) pentru meciurile de campionat: descarcă o dată Matches.csv (istoric) în folderul de date (vezi `stats_site.py`)."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
    today = pd.Timestamp(today or now).normalize()
    if history_dir == "default":
        history_dir = Path(config.BASE_DIR) / "history"
    euro_rep_fetch = None
    if euro_fetch and euro_csv == "auto":
        try:
            full = ef.update(Path(config.BASE_DIR) / EURO_CSV_NAME, SHIPPED_EURO_CSV, today=today, fetch=not offline, log=log)
        except Exception as ex:                                  # actualizarea e un bonus: pagina nu cade din cauza ei
            full = dict(path=str(Path(config.BASE_DIR) / EURO_CSV_NAME), ok=False, notes=[f"actualizarea automată a eșuat: {type(ex).__name__}: {str(ex)[:160]}"])
        for line in ef.summary_lines(full):
            log(line)
        euro_rep_fetch = ef.slim(full)
    euro_path = find_euro_csv(euro_csv)
    if offline:
        import european_cups as ec
        matches, reg = ec.load_matches(first_season=2011)
        upcoming, euro_rep = None, None
        if euro_path:
            matches, upcoming, euro_rep = ci.apply_euro_csv(matches, reg, euro_path)
        engine = ci.CupEngine(matches, reg, report=dict(euro_csv=euro_rep) if euro_rep else None, today=today)
        if upcoming is not None and len(upcoming):
            engine.upcoming = upcoming
    else:
        engine = ci.CupEngine.build(fd_couk=fd_couk, fdorg_key=fdorg_key, results_csv=results_csv, refresh=refresh, today=today, log=log,
                                    euro_csv=euro_path)
    for line in ci.fdorg_lines(engine.report):
        log(line)
    er = engine.report.get("euro_csv")
    if er:
        log(f"CSV european ({euro_path}): {er['played']} jucate, {er['upcoming']} de jucat" + "".join(
            f"; {k}: ultimul rezultat {v['last_played']}, următorul meci {v['next_date']}" for k, v in er["by_competition"].items())
            + (f"; {len(er['created'])} cluburi noi create: " + ", ".join(c["name"] for c in er["created"]) if er["created"] else "")
            + (f"; NERECUNOSCUTE (sărite): {', '.join(er['unknown_names'])}" if er["unknown_names"] else "")
            + (f"; {er['n_errors']} rânduri cu probleme: {er['errors'][0]}" if er["n_errors"] else ""))
    odds_rep = None
    if odds is None and with_odds and not offline:
        try:
            ci.bridge_team_mapping(engine.registry)
            od.link_aliases(engine.registry)
            odds, odds_rep = od.fetch_current_odds(engine.registry, today)
        except Exception as ex:                               # cotele sunt un bonus: pagina nu cade din cauza lor
            odds, odds_rep = None, dict(error=f"{type(ex).__name__}: {str(ex)[:160]}")
        log("Cote Bet365 (football-data.co.uk): " + (", ".join(f"{k}: {v}" for k, v in odds_rep.get("files", {}).items()) if "files" in odds_rep else odds_rep.get("error", "?")))
    payload = cs.build_payload(engine, today=today, days_back=days_back, days_ahead=days_ahead, history_dir=history_dir, now=now, odds=odds, odds_report=odds_rep, euro_fetch=euro_rep_fetch,
                            odds_api_key=odds_api_key if (with_odds and not offline) else None, market_base=market_base,
                            simulate=simulate, sim_n=sim_n, log=log,
                            availability_key=availability_key if (with_odds and not offline) else None,
                            stats_cache_dir=Path(config.BASE_DIR) if (with_stats and with_odds and not offline) else None)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cs.render_html(payload, standalone=True), encoding="utf-8")
    if payload_json:
        pj = Path(payload_json)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(cs.clean(payload), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    m = payload["meta"]
    log(f"Site scris în {path} ({path.stat().st_size // 1024} KB): {m['n']} meciuri ({m['n_played']} jucate, {m['n_upcoming']} de jucat, "
        f"{m['n_missing_result']} fără rezultat în date), {m['start']} .. {m['end']}.")
    h = payload.get("history")
    if h and (h.get("export") or {}).get("rows"):
        csv_path = path.with_name(EXPORT_CSV_NAME)
        csv_path.write_text(ch.export_csv_text(h["export"]), encoding="utf-8-sig")             # BOM: Excel citește corect diacriticele
        log(f"Istoric public: {len(h['export']['rows'])} predicții «forward» în {csv_path}")
    if h:
        u, lg = h["ledger"]["update"], h["ledger"]
        log(f"Istoric ({history_dir}): +{u.get('forward_new', 0)} predicții noi pentru meciuri de jucat, +{u.get('retro_new', 0)} reconstituite, "
            f"{u.get('forward_too_late', 0)} ratate (meciul începuse deja); în registru: {lg['forward_resolved']} meciuri «forward» cu rezultat, "
            f"{lg['forward_pending']} în așteptare.")
        for k, c in h["learning"]["kinds"].items():
            if c["active"]:
                log(f"  ÎNVĂȚARE ACTIVĂ ({k}): " + ", ".join(mk for mk, g in c["markets"].items() if g["passed"]))
    mk = m["market"]
    bs = mk.get("base") or {}
    if bs:
        log(f"Bază a probabilităților: " + (f"piața la {bs['n_market']} din {bs['n']} meciuri (ponderea modelului {bs['w_model']:g})" if bs["on"] else "doar modelul (--no-market-base)"))
    log(f"Piață: {mk['n_odds']} meciuri din pagină au cote" + (f"; pe {mk['window']['n']} jucate: model log-loss {mk['window']['model']['ll']:.3f} vs piață {mk['window']['market']['ll']:.3f}" if mk.get("window") else ""))
    sm_ = payload.get("sims")
    if sm_ and sm_.get("comps"):
        log("Simulări de clasament: " + ", ".join(f"{c['short']} ({c['n_left']} meciuri rămase)" for c in sm_["comps"]) + (f"; sărite: {', '.join(x['label'] for x in sm_['skipped'])}" if sm_.get("skipped") else ""))
    for f in m["freshness"]:
        if f["level"] != "ok":
            log(f"  ATENȚIE {f['label']}: ultimul rezultat {f['last']} ({f['days']} zile în urmă)" if f["last"] else f"  ATENȚIE {f['label']}: niciun rezultat în date")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="site/index.html")
    ap.add_argument("--days-back", type=int, default=30)
    ap.add_argument("--days-ahead", type=int, default=14)
    ap.add_argument("--today", default=None, help="AAAA-LL-ZZ (implicit: azi)")
    ap.add_argument("--fdorg-key", default=os.environ.get("FOOTBALL_DATA_ORG_KEY"), help="cheia football-data.org (implicit: variabila FOOTBALL_DATA_ORG_KEY)")
    ap.add_argument("--no-couk", action="store_true", help="nu descărca rezultate de la football-data.co.uk")
    ap.add_argument("--offline", action="store_true", help="doar cache-ul openfootball, fără alte surse")
    ap.add_argument("--results-csv", default=None, help="CSV propriu cu rezultate recente (vezi README)")
    ap.add_argument("--refresh", action="store_true", help="re-descarcă sezonul curent din openfootball")
    ap.add_argument("--history-dir", default="default", help="folderul registrului de predicții (implicit <PL_PREDICTOR_DIR>/history)")
    ap.add_argument("--no-history", action="store_true", help="nu citi și nu scrie registrul de predicții")
    ap.add_argument("--no-odds", action="store_true", help="nu citi cotele Bet365 de la football-data.co.uk")
    ap.add_argument("--euro-csv", default="auto", help="CSV cu Europa / Conference League (implicit: europa.csv din folderul de date, altfel europa_2026_27.csv de lângă cod)")
    ap.add_argument("--no-euro-csv", action="store_true", help="nu folosi niciun CSV european")
    ap.add_argument("--odds-api-key", default=os.environ.get("ODDS_API_KEY"), help="cheia The Odds API (implicit: variabila ODDS_API_KEY) pentru cotele din Champions / Europa / Conference League")
    ap.add_argument("--api-football-key", default=os.environ.get("API_FOOTBALL_KEY"), help="cheia API-Football (implicit: variabila API_FOOTBALL_KEY) pentru loturile de start și absenți")
    ap.add_argument("--no-market-base", action="store_true", help="nu pune cotele casei ca bază: probabilitățile rămân cele ale modelului")
    ap.add_argument("--payload-json", default=None, help="scrie datele paginii și ca JSON în acest fișier (pentru telegram_alerts.py)")
    ap.add_argument("--no-stats", action="store_true", help="nu calcula statisticile de meci (cornere, cartonașe, suturi, faulturi)")
    ap.add_argument("--no-sim", action="store_true", help="nu calcula simulările de clasament (Monte Carlo)")
    ap.add_argument("--sim-n", type=int, default=20000, help="numărul de repetări ale simulărilor (implicit 20000)")
    ap.add_argument("--no-euro-fetch", action="store_true", help="nu actualiza europa.csv (nici din fișierul livrat, nici de la ESPN)")
    a = ap.parse_args()
    build(a.out, a.days_back, a.days_ahead, a.today, a.fdorg_key, not a.no_couk, a.offline, a.results_csv, a.refresh,
          history_dir=None if a.no_history else a.history_dir, with_odds=not a.no_odds, euro_csv=None if a.no_euro_csv else a.euro_csv,
          euro_fetch=not a.no_euro_fetch, odds_api_key=a.odds_api_key, market_base=not a.no_market_base, simulate=not a.no_sim, sim_n=a.sim_n, payload_json=a.payload_json,
          availability_key=a.api_football_key, with_stats=not a.no_stats)


if __name__ == "__main__":
    main()
