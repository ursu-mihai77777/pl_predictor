"""
cups_gui.py
===========
Interfață mică, cu widgeturi ipywidgets, pentru Colab / Jupyter:

    import cups_gui
    cups_gui.launch()          # construiește motorul (date + model) și afișează interfața

Taburi:
  1. Meci            -> alegi competiția (Champions League, Europa League, Conference League sau unul din cele 5 campionate),
                        gazda, oaspetele, data (și faza, la cupe) -> REZUMAT (scor, cine câștigă, cine dă gol, pronostic),
                        apoi probabilități, goluri, ultimele 5, H2H, marcatori
  2. Listă de meciuri -> lipești mai multe meciuri (sau le iei din football-data.org) -> tabel + CSV (cu pronostic și marcatori);
                        competiția se deduce din cluburi sau o scrii pe rând
  3. Absențe          -> jucători indisponibili (știi tu, eu nu) -> scoși din lista de marcatori
  4. Date și acuratețe -> cât de proaspete sunt datele, rezultatele backtest-ului, jurnalul TĂU de predicții

Toată logica de randare e în funcții pure (`render_prediction`, `render_table`, ...), testabile fără notebook.
"""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import cups_exotics as cx
import cups_inference as ci
import cups_picks as cpk

_HERE = Path(__file__).resolve().parent

CSS = """
<style>
.cg{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.35;max-width:880px}
.cg h3{margin:.2em 0 .4em 0;font-size:1.15em}
.cg h4{margin:.9em 0 .3em 0;font-size:1em;border-bottom:1px solid #8884;padding-bottom:2px}
.cg .card{border:1px solid #8886;border-radius:10px;padding:12px 14px;margin:6px 0}
.cg .warn{border-left:4px solid #d9822b;background:#d9822b1a;padding:6px 10px;margin:6px 0;border-radius:4px}
.cg .bad{border-left:4px solid #c0392b;background:#c0392b1a;padding:6px 10px;margin:6px 0;border-radius:4px}
.cg .note{opacity:.75;font-size:.88em}
.cg .bar{display:flex;align-items:center;margin:3px 0}
.cg .bar .lab{width:150px;font-size:.92em}
.cg .bar .trk{flex:1;background:#8883;border-radius:4px;height:16px;overflow:hidden}
.cg .bar .fil{height:100%;background:#4a78c2}
.cg .bar.top .fil{background:#2e8b57}
.cg .bar .val{width:120px;text-align:right;font-variant-numeric:tabular-nums}
.cg .chip{display:inline-block;min-width:22px;text-align:center;border-radius:4px;color:#fff;padding:1px 5px;margin-right:3px;font-weight:600;font-size:.85em}
.cg .W{background:#2e8b57}.cg .D{background:#888}.cg .L{background:#c0392b}
.cg table{border-collapse:collapse;margin:4px 0}
.cg td,.cg th{border-bottom:1px solid #8884;padding:3px 9px;text-align:left;font-size:.92em}
.cg .cols{display:flex;gap:18px;flex-wrap:wrap}.cg .cols>div{flex:1;min-width:300px}
</style>
"""


def _e(x) -> str:
    return html.escape(str(x))


def _comp_label(comp: str) -> str:
    return ci.COMPETITIONS.get(comp, {}).get("label", str(comp))


def _block_for(comp: str) -> dict | None:
    """Rezumatul de backtest al competiției: `leagues` pentru campionate, `extra_cups[EL|ECL]`, iar pentru CL blocul de la rădăcină
    (compus din `models['blend0.75']`, `over25`, `btts`). None dacă lipsește."""
    s = load_backtest_summary() or {}
    try:
        if ci.is_league(comp):
            return s["leagues"]
        if comp in ("EL", "ECL"):
            return s["extra_cups"][comp]
        fin = s["models"]["blend0.75"]
        return dict(acc=fin["accuracy"], n=s["n"], seasons=s["seasons"], over25=s["over25"], btts=s["btts"], draw_rate=None)
    except Exception:
        return None


def _acc_text(comp: str) -> str:
    """'~59%' = acuratețea 1X2 din backtest pentru această competiție; '' dacă nu avem rezumatul."""
    b = _block_for(comp)
    return f"~{100 * b['acc']:.0f}%" if b else ""


def _markets_note(comp: str) -> str:
    """Peste/Sub 2.5 și «ambele marchează» față de media istorică, cu cifrele măsurate pentru ACEASTĂ competiție."""
    b = _block_for(comp)
    if not b or not b.get("over25") or not b.get("btts"):
        return "Nu am cifre de backtest pentru piețele de goluri la această competiție."
    def verdict(d):          # diferență de log-loss mai mică de 0.003 = practic la fel ca media istorică
        gain = d["base_ll"] - d["model_ll"]
        return "bate ușor media istorică" if gain >= 0.003 else "practic NU bate media istorică (nu te baza pe el)"
    o, g = b["over25"], b["btts"]
    return (f"Verificat în backtest la {_comp_label(comp)}: Peste/Sub 2.5 {verdict(o)} (log-loss {o['model_ll']:.4f} vs {o['base_ll']:.4f}; "
            f"corecte {pct(o['acc'])}); «ambele marchează» {verdict(g)} (log-loss {g['model_ll']:.4f} vs {g['base_ll']:.4f}; corecte {pct(g['acc'])}).")


def pct(p: float) -> str:
    return f"{100 * p:.1f}%"


# ---------------------------------------------------------------------------
# Randare (funcții pure)
# ---------------------------------------------------------------------------
def _bar(label: str, p: float, top: bool = False, extra: str = "") -> str:
    return (f'<div class="bar{" top" if top else ""}"><div class="lab">{_e(label)}</div>'
            f'<div class="trk"><div class="fil" style="width:{max(1.0, 100 * p):.1f}%"></div></div>'
            f'<div class="val">{pct(p)} {extra}</div></div>')


def _chips(games: list[dict], names: dict) -> str:
    if not games:
        return '<span class="note">fără meciuri în date</span>'
    out = []
    for g in games:
        tip = f"{g['date']} {g['venue']} vs {names.get(g['opp'], g['opp'])} {g['score']} ({g['comp']})"
        out.append(f'<span class="chip {g["result"]}" title="{_e(tip)}">{g["result"]}</span>')
    rows = "".join(
        f"<tr><td>{_e(g['date'])}</td><td>{_e(g['venue'])}</td><td>{_e(names.get(g['opp'], g['opp']))}</td>"
        f"<td><b>{_e(g['score'])}</b></td><td class='note'>{_e(g['comp'])}</td></tr>" for g in games)
    return "".join(out) + f"<table>{rows}</table>"


def _players_block(title: str, tab: pd.DataFrame, note: str) -> str:
    if tab is None or tab.empty:
        return f"<div><b>{_e(title)}</b><div class='note'>{_e(note)}. Nu afișez un tabel inventat.</div></div>"
    rows = "".join(
        f"<tr><td>{_e(r.Player)}{' (11 m)' if r.Pen_taker else ''}</td><td><b>{pct(r.P_score)}</b></td>"
        f"<td>{r.Last5_scored}/5</td><td>{r.TotalGoals}</td></tr>" for r in tab.itertuples(index=False))
    return (f"<div><b>{_e(title)}</b><div class='note'>{_e(note)}</div>"
            f"<table><tr><th>Jucător</th><th>P(marchează)</th><th>în ultimele 5</th><th>goluri în date</th></tr>{rows}</table></div>")


def _odds_block(row: pd.Series, odds: tuple | None, acc_txt: str = "") -> str:
    if not odds or not all(o and o > 1.0 for o in odds):
        return ""
    imp = np.array([1.0 / o for o in odds])
    fair = imp / imp.sum()
    p = np.array([row.ProbHome, row.ProbDraw, row.ProbAway])
    ev = p * np.array(odds) - 1.0
    names = ["1 (gazde)", "X (egal)", "2 (oaspeți)"]
    rows = "".join(
        f"<tr><td>{names[i]}</td><td>{odds[i]:.2f}</td><td>{pct(fair[i])}</td><td>{pct(p[i])}</td>"
        f"<td><b>{ev[i]:+.1%}</b></td></tr>" for i in range(3))
    return ("<h4>Comparație cu cotele introduse de tine</h4>"
            "<table><tr><th>Rezultat</th><th>Cotă</th><th>Probabilitate pieței (fără marjă)</th><th>Modelul</th><th>EV la cota asta</th></tr>"
            f"{rows}</table><div class='note'>Marja casei: {100 * (imp.sum() - 1):.1f}%. EV = P(model)·cotă − 1. "
            f"NU am date istorice de cote ca să verific dacă modelul bate piața; cu o acuratețe {acc_txt or 'de acest ordin'} în backtest, un EV pozitiv e de cele mai multe ori zgomot, "
            "iar piața e de obicei mai bine calibrată decât un model bazat pe Elo. Tratează asta ca informație, nu ca semnal de pariu.</div>")


def _players_backtest() -> dict | None:
    try:
        return json.loads((_HERE / "cups_players_backtest.json").read_text(encoding="utf-8"))["holdout"]
    except Exception:
        return None


def _scorer_text(sc: dict | None, team: str) -> str:
    """«Saka 34%» + ce s-a întâmplat în backtest la probabilități de același ordin (modelul e supra-încrezător sus)."""
    if not sc:
        return f"{_e(team)}: <span class='note'>fără date despre marcatori</span>"
    txt = f"{_e(team)}: <b>{_e(sc['player'])}</b> {pct(sc['prob'])}" + (" <span class='note'>(11 m)</span>" if sc.get("pen") else "")
    bt = _players_backtest()
    if bt and sc["prob"] >= 0.30:
        for b in bt.get("reliability", []):
            lo, hi = (float(x) for x in b["bucket"].split("-"))
            if lo <= sc["prob"] < hi + (1e-9 if hi >= 1.0 else 0):
                txt += (f" <span class='note'>(în backtest, la probabilități de acest ordin jucătorii au marcat doar în {pct(b['actual'])} din cazuri "
                        f"({b['n']} situații) — nu lua procentul la valoarea nominală)</span>")
                break
    return txt


def _hit_note(comp: str, key: str, prefix: str = "în backtest") -> str:
    """«în backtest, pronosticurile de acest tip au ieșit în 65.3% din 7378 de cazuri (modelul le dădea în medie 67.2%)»."""
    s = load_backtest_summary() or {}
    d = ((s.get("picks") or {}).get(ci.confidence_kind(comp)) or {}).get(key)
    if not d:
        return ""
    return (f"<span class='note'>{prefix}, pronosticurile de acest tip au ieșit în <b>{pct(d['hit'])}</b> din {d['n']} de cazuri "
            f"(modelul le dădea în medie {pct(d['avg_prob'])})</span>")


_HIT_KEY = {"1": "main_1_2", "2": "main_1_2", "1X": "main_double", "X2": "main_double", "Peste 2.5": "Peste 2.5", "Sub 2.5": "Sub 2.5", "Peste 1.5": "Peste 1.5"}


def _summary_block(rec: dict, row: pd.Series, comp: str) -> str:
    """Rezumatul de sus: scor, cine câștigă, cine dă gol, pronostic."""
    hn, an = row["Home"], row["Away"]
    w = rec["winner"]
    rows = []
    sp = rec.get("score_prob")
    rows.append(("Scor probabil", f"<b>{_e(rec['score'])}</b> <span class='note'>(cel mai probabil scor în interiorul rezultatului prezis"
                 + (f"; șansa ca meciul să se termine EXACT așa: <b>{pct(sp)}</b>" if sp else "") + ". Scorul exact se nimerește rar, oricât de bun ar fi modelul.)</span>"))
    if w["code"] == "D":
        win = f"<b>egal</b> ({pct(w['prob'])})"
    else:
        win = f"<b>{_e(w['team'])}</b> {pct(w['prob'])} <span class='note'>(egal {pct(w['p_draw'])})</span>"
    rows.append(("Cine câștigă (90 min)", win + f" <span class='note'>— încredere: {_e(w['label'])}</span>"))
    rows.append(("Cine dă gol", _scorer_text(rec["scorer_home"], hn) + "<br>" + _scorer_text(rec["scorer_away"], an)
                 + "<br><span class='note'>Cel mai probabil marcator din fiecare echipă; nu știu titularii și accidentările (tabul «Absențe»).</span>"))
    pk = []
    if rec["main"]:
        m = rec["main"]
        pk.append(f"<b>{_e(cpk.pick_text(m['code'], hn, an))}</b> — modelul: {pct(m['prob'])}<br>{_hit_note(comp, _HIT_KEY[m['code']])}")
        if rec["safer"]:
            sf = rec["safer"]
            pk.append(f"Varianta mai sigură (cotă mai mică): <b>{_e(cpk.pick_text(sf['code'], hn, an))}</b> — modelul: {pct(sf['prob'])}<br>{_hit_note(comp, 'safer_double')}")
    else:
        pk.append(f"<b>Fără pronostic 1X2 clar.</b> Niciun rezultat nu are ≥{cpk.MAIN_MIN_P:.0%} și nici dubla șansă a favoritului nu are ≥{cpk.DOUBLE_MIN_P:.0%}: "
                  "meci echilibrat. Dacă nu ai motive în plus, aici nu forța un pariu.")
    if rec["goals"]:
        gl = rec["goals"]
        pk.append(f"Goluri: <b>{_e(gl['code'])}</b> — modelul: {pct(gl['prob'])}<br>{_hit_note(comp, _HIT_KEY[gl['code']])}")
    else:
        pk.append(f"<span class='note'>Goluri: niciun pronostic (nici Peste/Sub 2.5 ≥{cpk.OU25_MIN_P:.0%}, nici Peste 1.5 ≥{cpk.O15_MIN_P:.0%}).</span>")
    v = rec.get("value")
    if v is not None:
        if v["best"]:
            b = v["best"]
            pk.append(f"Față de cotele introduse de tine: «{_e(b['code'])}» la {b['odds']:.2f} are EV <b>{b['ev']:+.1%}</b> după model (probabilitate {pct(b['prob'])}). "
                      "<span class='note'>E o diferență față de ce cred eu, nu o dovadă că piața greșește — vezi avertismentul de mai jos."
                      + (" Un EV atât de mare (peste +15%) e de obicei semn că modelul nu știe ce știe piața (accidentări, lot, motivație), nu o ocazie." if b["ev"] >= 0.15 else "")
                      + "</span>")
        else:
            pk.append(f"<span class='note'>Față de cotele introduse de tine: nicio cotă nu are EV ≥ {cpk.VALUE_MIN_EV:+.0%} cu probabilitate ≥ {cpk.VALUE_MIN_P:.0%} după model.</span>")
    rows.append(("Pronostic", "<br>".join(pk)))
    table = "<table>" + "".join(f"<tr><th style='white-space:nowrap;vertical-align:top'>{k}</th><td>{v_}</td></tr>" for k, v_ in rows) + "</table>"
    disc = ("<div class='note'>Pronosticul spune ce e cel mai probabil <b>după model</b>; nu e un pariu cu avantaj demonstrat. Nu am cote istorice pentru aceste competiții, deci nu pot arăta "
            "că modelul bate casa, iar «a ieșit în 70% din cazuri» aduce profit doar dacă cota e peste 1/0.70 = 1.43 <i>după</i> marja casei. "
            "Procentele «în backtest» sunt pe meciuri pe care modelul nu le văzuse, cu praguri fixate înainte de măsurare. Pariază doar sume pe care ți le permiți să le pierzi.</div>")
    return f'<div class="card"><b>Rezumat și pronostic</b>{table}{disc}</div>'


_SIGNAL_TEXT = {"good": "clar peste frecvența obișnuită", "weak": "ușor peste frecvența obișnuită",
                "none": "≈ frecvența obișnuită (modelul nu știe mai mult)", "unknown": ""}


def _odds_fair(p: float) -> str:
    return f"{1.0 / p:.2f}" if p > 0 else "—"


def _exotics_block(exo: dict | None, comp: str, hn: str, an: str) -> str:
    """Evenimente neobișnuite: cele 5 mai probabile decât de obicei, scoruri exacte, distribuția golurilor, tabelul complet (pliabil)."""
    if not exo:
        return ""
    S = load_backtest_summary() or {}
    ev = (S.get("exotics") or {}).get(ci.confidence_kind(comp))
    probs = exo["probs"]
    parts = ["<h4>Evenimente neobișnuite și probabilitatea lor</h4>",
             "<div class='note'>Evenimente mai rare decât 1X2 sau Peste 2.5, calculate din aceeași matrice de scor (Poisson/Dixon-Coles). Probabilitățile au fost verificate "
             "contra frecvenței reale a evenimentelor (backtest), nu contra cotelor. «Cota corectă» = 1/probabilitate, fără marja casei, care la evenimente rare e mare.</div>"]
    if not ev:
        parts.append("<div class='warn'>Rezumatul de backtest nu are secțiunea pentru evenimente neobișnuite — rulează din nou _check_real_cups_data.py; "
                     "până atunci afișez probabilitățile fără verificare și fără clasamentul «cele mai ciudate».</div>")
    else:
        nt = cx.notable_events(probs, cx.base_rates(ev), 5)
        parts.append("<div class='card'><b>Cele mai neobișnuite 5 evenimente pentru acest meci</b> "
                     "<span class='note'>(cele mai mari față de cât de des se întâmplă de obicei în această competiție; minim 5% probabilitate)</span>")
        if nt:
            rows = "".join(
                f"<tr><td>{_e(cx.label_text(e['id'], hn, an))}</td><td><b>{pct(e['prob'])}</b></td><td>{_odds_fair(e['prob'])}</td>"
                f"<td>{pct(e['base'])}</td><td>×{e['lift']:.2f}</td></tr>" for e in nt)
            parts.append("<table><tr><th>Eveniment</th><th>Probabilitate</th><th>Cotă corectă</th><th>De obicei</th><th>Raport</th></tr>" + rows + "</table>")
            o = (ev.get("notable") or {}).get("overall") or {}
            if o.get("n"):
                cmp_txt = ("mai des decât le dădea modelul" if o["actual"] > o["avg_prob"] + 0.01 else
                           ("mai rar decât le dădea modelul" if o["actual"] < o["avg_prob"] - 0.01 else "cam cât le dădea modelul"))
                parts.append(f"<div class='note'>Validare: aceeași selecție, în backtest ({o['n']} alegeri pe {ev['n']} meciuri {_e(_kind_label(comp))}): modelul le dădea în medie "
                             f"{pct(o['avg_prob'])}, au ieșit <b>{pct(o['actual'])}</b> ({_e(cmp_txt)}), iar în mod obișnuit astfel de evenimente ies în {pct(o['usual'])}. "
                             "Adică evenimentele alese chiar ies mai des decât de obicei — dar tot sub jumătate din cazuri: nu sunt «siguranțe».</div>")
        else:
            parts.append("<div class='note'>Niciun eveniment neobișnuit nu e, la acest meci, cu cel puțin 25% mai probabil decât de obicei (și peste 5%). "
                         "Meciul seamănă cu media competiției: nu am o «ciudățenie» de recomandat.</div>")
        parts.append("</div>")
    ts = exo["top_scores"]
    rows = "".join(f"<tr><td><b>{h}-{a}</b></td><td>{pct(p)}</td><td>{_odds_fair(p)}</td></tr>" for h, a, p in ts)
    es = (ev or {}).get("exact_score") or {}
    es_txt = (f" În backtest, cel mai probabil scor a ieșit în <b>{pct(es['top1_hit'])}</b> din meciuri (modelul zicea {pct(es['top1_pred'])}); primele 3 scoruri la un loc: "
              f"{pct(es['top3_hit'])} (zicea {pct(es['top3_pred'])}); primele 5: {pct(es['top5_hit'])} (zicea {pct(es['top5_pred'])}).") if es else ""
    parts.append("<h4>Cele mai probabile scoruri exacte</h4><table><tr><th>Scor (gazde-oaspeți)</th><th>Probabilitate</th><th>Cotă corectă</th></tr>" + rows + "</table>"
                 f"<div class='note'>Chiar și cel mai probabil scor ({ts[0][0]}-{ts[0][1]}) are doar {pct(ts[0][2])} șanse.{es_txt}</div>")
    labs = ["0 goluri", "1 gol", "2 goluri", "3 goluri", "4 goluri", "5 sau mai multe"]
    parts.append("<h4>Câte goluri în total</h4>" + "".join(_bar(l, p, p == max(exo["total_dist"])) for l, p in zip(labs, exo["total_dist"])))
    # tabelul complet, pliabil
    groups: dict[str, list] = {}
    for mid in cx.MARKET_IDS:
        groups.setdefault(cx.MARKET_GROUP[mid], []).append(mid)
    body = []
    for gname, mids in groups.items():
        body.append(f"<tr><th colspan='6' style='background:#8882'>{_e(gname)}</th></tr>")
        for mid in mids:
            p = probs[mid]
            mk = ((ev or {}).get("markets") or {}).get(mid)
            tier = _SIGNAL_TEXT[cx.signal_tier(mk)]
            b = cx.calibrated_actual(mk, p)
            bt = (f"{pct(b['actual'])} (la {b['n']} meciuri cu {pct(b['lo'])}–{pct(b['hi'])})" if b else "—")
            usual = pct(mk["actual_rate"]) if mk else "—"
            body.append(f"<tr><td>{_e(cx.label_text(mid, hn, an))}</td><td><b>{pct(p)}</b></td><td>{_odds_fair(p)}</td><td>{usual}</td>"
                        f"<td class='note'>{_e(tier)}</td><td class='note'>{bt}</td></tr>")
    parts.append(f"<details><summary><b>Toate cele {len(cx.MARKET_IDS)} de evenimente</b></summary>"
                 "<table><tr><th>Eveniment</th><th>Probabilitate</th><th>Cotă corectă</th><th>De obicei</th><th>Cât știe modelul</th><th>În backtest, la probabilități de acest ordin</th></tr>"
                 + "".join(body) + "</table></details>")
    parts.append("<div class='note'>Cele legate de rezultat (victorie la 2+ goluri, fără gol primit, combinate) vin doar din modelul de goluri, nu din amestecul cu regresia logistică de la 1X2, "
                 "deci pot diferi cu câteva puncte (uneori peste 5) de procentele de sus. «Cât știe modelul» compară cu a pune mereu frecvența obișnuită: la unele evenimente (număr par/impar, 0-0, egal cu goluri) "
                 "nu bate frecvența obișnuită, adică procentul e în esență norocul obișnuit al fotbalului.</div>")
    return "".join(parts)


def _kind_label(comp: str) -> str:
    return {"cup": "Champions League", "league": "din top 5 campionate", "euro2": "Europa/Conference League"}[ci.confidence_kind(comp)]


def render_prediction(engine: ci.CupEngine, row: pd.Series, ex: dict, odds: tuple | None = None) -> str:
    names = ex["names"]
    hn, an = row["Home"], row["Away"]
    pr = row.PredictedResult
    comp = str(row.get("Competition", "CL"))
    league = ci.is_league(comp)
    res_txt = {"H": f"victorie {hn}", "D": "egal", "A": f"victorie {an}"}[pr]
    parts = [CSS, '<div class="cg">']
    where = _comp_label(comp) if league else f"{_comp_label(comp)}, {row.get('Stage', '')}"
    parts.append(f"<h3>{_e(hn)} – {_e(an)} <span class='note'>({pd.Timestamp(row.Date).date()}, {_e(where)})</span></h3>")
    for w in ex["warnings"]:
        parts.append(f'<div class="warn">⚠ {_e(w)}</div>')
    rec = cpk.recommend(row, ex["players_home"], ex["players_away"], odds)
    parts.append(_summary_block(rec, row, comp))
    parts.append('<div class="card">')
    parts.append(f"<b>Predicție la 90 de minute:</b> {_e(res_txt)}, scor cel mai probabil <b>{_e(row.PredictedScore)}</b> "
                 f"<span class='note'>(ales în interiorul rezultatului prezis)</span><br>"
                 f"<span class='note'>Încredere {pct(row.Confidence)} → {_e(row.ConfidenceLabel)}</span>")
    parts.append(_bar(f"1 · {hn}", row.ProbHome, pr == "H", f"<span class='note'>cotă corectă {row.FairOddsHome:.2f}</span>"))
    parts.append(_bar("X · Egal", row.ProbDraw, pr == "D", f"<span class='note'>cotă corectă {row.FairOddsDraw:.2f}</span>"))
    parts.append(_bar(f"2 · {an}", row.ProbAway, pr == "A", f"<span class='note'>cotă corectă {row.FairOddsAway:.2f}</span>"))
    blk = _block_for(comp) or {}
    draw_txt = (f"~{100 * blk['draw_rate']:.0f}% din meciurile {_comp_label(comp)}" if blk.get("draw_rate") else
                ("o parte însemnată din meciurile de campionat" if league else "~20% din meciurile CL"))
    parts.append(f"<div class='note'>Dublă șansă: 1X {pct(row.P_1X)} · X2 {pct(row.P_X2)} · 12 {pct(row.P_12)}. "
                 f"Modelul alege foarte rar «egal» (egalul nu e aproape niciodată cel mai probabil), deși {draw_txt} se termină egal.</div>")
    if row.IsLeg2:
        parts.append(f"<div class='note'>Retur: diferența de goluri din tur (din perspectiva gazdei de acum) = {row.Leg1GD_used:+.0f}. "
                     "Predicția e pentru cele 90 de minute ale returului, nu pentru calificare. Turul influențează doar procentele 1X2; golurile așteptate, Peste/Sub, "
                     "«ambele marchează», scorul exact și evenimentele neobișnuite de mai jos nu țin cont de el.</div>")
    parts.append("</div>")

    parts.append("<h4>Goluri și piețe</h4>")
    parts.append(f"Goluri așteptate: <b>{row.ExpHomeGoals:.2f}</b> – <b>{row.ExpAwayGoals:.2f}</b> (total {row.ExpHomeGoals + row.ExpAwayGoals:.2f})<br>"
                 f"Peste 1.5: <b>{pct(row['ProbOver1.5'])}</b> · Peste 2.5: <b>{pct(row['ProbOver2.5'])}</b> · Peste 3.5: <b>{pct(row['ProbOver3.5'])}</b> · "
                 f"Ambele marchează: <b>{pct(row.ProbBTTS)}</b>")
    parts.append(f"<div class='note'>{_e(_markets_note(comp))}</div>")
    parts.append(_exotics_block(ex.get("exotics"), comp, hn, an))

    parts.append("<h4>Context (afișat pentru tine; în backtest NU a îmbunătățit predicția peste Elo)</h4>")
    parts.append(f"<div class='note'>Elo: {_e(hn)} {row.EloHome:.0f} · {_e(an)} {row.EloAway:.0f} &nbsp;|&nbsp; "
                 f"Zile de odihnă: {row.RestHome}/{row.RestAway} (max. 14) &nbsp;|&nbsp; "
                 f"Formă (puncte/meci pe ultimele 5, micșorat spre medie): {row.FormPtsHome:.2f} / {row.FormPtsAway:.2f}</div>")
    parts.append('<div class="cols">')
    parts.append(f"<div><b>Ultimele 5 — {_e(hn)}</b><br>{_chips(ex['last5_home'], names)}</div>")
    parts.append(f"<div><b>Ultimele 5 — {_e(an)}</b><br>{_chips(ex['last5_away'], names)}</div>")
    parts.append("</div>")
    h2h = ex["h2h"]
    if h2h["n"] == 0:
        parts.append("<h4>Meciuri directe (H2H)</h4><div class='note'>Nicio întâlnire directă în date.</div>")
    else:
        rec = "".join(f"<tr><td>{_e(r['date'])}</td><td>{_e(r['home_name'])}</td><td><b>{_e(r['score'])}</b></td><td class='note'>{_e(r['comp'])}</td></tr>"
                      for r in h2h["recent"])
        parts.append(f"<h4>Meciuri directe (H2H)</h4>{h2h['n']} întâlniri în date: {_e(hn)} {h2h['home_w']}V · {h2h['draws']}E · {h2h['home_l']}Î"
                     f"<table>{rec}</table>")

    parts.append("<h4>Cine ar putea marca</h4>")
    parts.append('<div class="cols">')
    parts.append(_players_block(hn, ex["players_home"], ex["players_note"][row.HomeId]))
    parts.append(_players_block(an, ex["players_away"], ex["players_note"][row.AwayId]))
    parts.append("</div>")
    parts.append("<div class='note'>Estimare din golurile recente ale jucătorilor (fără autogoluri) × golurile așteptate ale echipei. Pe sezonul 2025-26 din top-5 ligi, "
                 "primul jucător propus a marcat în ~22% din meciuri (estimat ~23%), iar cel puțin unul din primii 3 în ~42% (estimat ~43%). "
                 "NU știu titularii, accidentările, suspendările sau transferurile — completează-le în tabul «Absențe».</div>")
    parts.append(_odds_block(row, odds, _acc_text(comp)))
    parts.append("</div>")
    return "".join(parts)


def render_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df is None or df.empty:
        return "<div class='note'>(gol)</div>"
    d = df[cols] if cols else df
    return CSS + '<div class="cg">' + d.to_html(index=False, escape=True, float_format=lambda x: f"{x:.3f}", border=0) + "</div>"


def predictions_table(preds: pd.DataFrame, engine: ci.CupEngine | None = None) -> pd.DataFrame:
    """Varianta compactă pentru listă/CSV. Cu `engine`: adaugă și cine câștigă, pronosticul și marcatorii probabili."""
    t = pd.DataFrame({
        "Data": pd.to_datetime(preds["Date"]).dt.strftime("%Y-%m-%d"), "Gazde": preds["Home"], "Oaspeți": preds["Away"],
        "Competiție": [_comp_label(c) for c in preds["Competition"]] if "Competition" in preds.columns else "Champions League",
        "Faza": preds.get("Stage", ""), "1": (100 * preds["ProbHome"]).round(1), "X": (100 * preds["ProbDraw"]).round(1),
        "2": (100 * preds["ProbAway"]).round(1), "Predicție": preds["PredictedResult"].map({"H": "1", "D": "X", "A": "2"}),
        "Scor": preds["PredictedScore"], "Încredere%": (100 * preds["Confidence"]).round(1),
        "Peste2.5%": (100 * preds["ProbOver2.5"]).round(1), "GG%": (100 * preds["ProbBTTS"]).round(1),
        "xG": preds["ExpHomeGoals"].round(2).astype(str) + "–" + preds["ExpAwayGoals"].round(2).astype(str),
    })
    if "ScoreProb" in preds.columns:
        t.insert(t.columns.get_loc("Scor") + 1, "P(scor exact)%", (100 * preds["ScoreProb"]).round(1))
    if engine is not None:
        summ = load_backtest_summary() or {}
        win, pron, mh, ma, odd = [], [], [], [], []
        for _, r in preds.iterrows():
            th, ta = engine.scorer_tables(r)
            rec = cpk.recommend(r, th, ta)
            win.append({"H": r["Home"], "D": "Egal", "A": r["Away"]}[r["PredictedResult"]])
            pron.append(cpk.pick_summary(rec, r["Home"], r["Away"]))
            mh.append(f"{rec['scorer_home']['player']} ({100 * rec['scorer_home']['prob']:.0f}%)" if rec["scorer_home"] else "—")
            ma.append(f"{rec['scorer_away']['player']} ({100 * rec['scorer_away']['prob']:.0f}%)" if rec["scorer_away"] else "—")
            ev = (summ.get("exotics") or {}).get(ci.confidence_kind(str(r.get("Competition", "CL"))))
            nt = cx.notable_events(engine.exotics(r)["probs"], cx.base_rates(ev), 1) if ev else []
            odd.append(f"{cx.label_text(nt[0]['id'], r['Home'], r['Away'])}: {100 * nt[0]['prob']:.0f}% (de obicei {100 * nt[0]['base']:.0f}%)" if nt else "—")
        i = t.columns.get_loc("Scor") + (2 if "P(scor exact)%" in t.columns else 1)
        for k, (name, vals) in enumerate((("Câștigă", win), ("Pronostic", pron), ("Marcator gazde", mh), ("Marcator oaspeți", ma))):
            t.insert(i + k, name, vals)
        t["Eveniment neobișnuit"] = odd
    return t


_SCORE_RE = re.compile(r"^\d+\s*-\s*\d+$")
AUTO_COMPETITION = "auto"


def _looks_like_stage(tok: str) -> bool:
    return tok.lower().startswith(("league", "matchday")) or ci.stage_type_for(tok) == "knockout"


def parse_fixture_lines(engine: ci.CupEngine, text: str, default_competition: str = AUTO_COMPETITION) -> tuple[pd.DataFrame, list[str]]:
    """Linii: `2026-10-21; Real Madrid; Arsenal[; competiție][; faza][; scor tur]` (separator ; sau |).
    După primele trei câmpuri, restul pot veni în orice ordine și se recunosc singure:
      * competiție: «Premier League», «PL», «La Liga», «Serie A», «Bundesliga», «Ligue 1», «CL»…
      * fază (doar CL): «Round of 16», «Quarter-finals», «League phase»…
      * scorul turului din perspectiva gazdei de ACUM, ex. `0-2` (a pierdut turul cu 0-2) — doar CL, la retur.
    Fără competiție pe rând se folosește `default_competition`; cu `auto`, se deduce din cluburi (aceeași țară => campionatul
    țării, țări diferite => Champions League). Un club care nu aparține țării campionatului ales e eroare, nu ghicit."""
    rows, errors = [], []
    for ln, line in enumerate((text or "").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.replace("|", ";").split(";")]
        if len(parts) < 3:
            errors.append(f"rând {ln}: trebuie 'data; gazde; oaspeți' — «{line}»")
            continue
        try:
            when = pd.Timestamp(parts[0])
        except Exception:
            errors.append(f"rând {ln}: dată invalidă «{parts[0]}» (folosește AAAA-LL-ZZ)")
            continue
        h, hs = engine.resolve_name(parts[1])
        a, as_ = engine.resolve_name(parts[2])
        bad = False
        for nm, cid, sug in ((parts[1], h, hs), (parts[2], a, as_)):
            if cid is None:
                errors.append(f"rând {ln}: nu găsesc clubul «{nm}»" + (f" — poate: {', '.join(sug)}" if sug else ""))
                bad = True
        if bad:
            continue
        comp, stage, leg1 = None, None, np.nan
        for tok in (t for t in parts[3:] if t):
            c = ci.competition_from_text(tok)
            if c:
                if comp is not None and comp != c:
                    errors.append(f"rând {ln}: două competiții diferite pe același rând («{_comp_label(comp)}» și «{_comp_label(c)}»)")
                    bad = True
                comp = c
            elif _SCORE_RE.match(tok):
                x, y = tok.replace(" ", "").split("-")
                leg1 = float(int(x) - int(y))
            elif _looks_like_stage(tok) and stage is None:
                stage = tok
            else:
                errors.append(f"rând {ln}: nu înțeleg «{tok}» (aștept competiție, fază sau scorul turului de forma 0-2)")
                bad = True
        if bad:
            continue
        explicit = comp is not None
        if comp is None and default_competition != AUTO_COMPETITION:
            comp, explicit = default_competition, True
        inferred_note = ""
        if comp is None:
            comp, inferred_note = engine.infer_competition(h, a, stage)
            if comp is None:
                errors.append(f"rând {ln}: {inferred_note}; scrie competiția pe rând sau folosește alt meci")
                continue
        if ci.is_league(comp):
            ctry = ci.COMPETITIONS[comp]["country"]
            wrong = [nm for nm, cid in ((parts[1], h), (parts[2], a)) if cid.split(":")[0] != ctry]
            if wrong:
                errors.append(f"rând {ln}: {', '.join(wrong)} nu joacă în {_comp_label(comp)} ({ctry}) — alege altă competiție sau alt club")
                continue
            stage_txt, stype, leg1 = "Matchday", "league", np.nan
        else:
            stage = stage or "League phase"
            stage_txt = "League, Matchday" if stage.lower().startswith("league") else stage
            stype = ci.stage_type_for(stage_txt)
        rows.append(dict(Date=when, Competition=comp, HomeId=h, AwayId=a, Stage=stage_txt, StageType=stype, Leg1GD=leg1,
                         CompInferred=not explicit))
    return pd.DataFrame(rows), errors


def load_backtest_summary() -> dict | None:
    p = _HERE / "cups_backtest_summary.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _league_accuracy_block(lg: dict | None) -> str:
    """Tabelele pentru cele 5 campionate, din secțiunea `leagues` a cups_backtest_summary.json."""
    if not lg:
        return ("<div class='warn'>Rezumatul de backtest nu are secțiunea pentru campionate — rulează din nou _check_real_cups_data.py "
                "(până atunci nu afișez cifre pentru campionate).</div>")
    parts = [f"<h4>Backtest walk-forward pe cele 5 campionate ({_e(lg['seasons'])}, {lg['n']} meciuri)</h4>"
             "<div class='note'>Același model ca la Champions League, aceeași metodă (fiecare sezon prezis doar din meciurile dinaintea lui). "
             "Campionatele sunt mai greu de prezis decât CL: diferențele de forță dintre echipe sunt mai mici, iar egalurile sunt ~1 din 4 meciuri.</div>",
             "<table><tr><th>Model</th><th>Acuratețe 1X2</th><th>Log-loss (mai mic = mai bine)</th></tr>"
             f"<tr><td>Baza: mereu gazdele</td><td>{pct(lg['base_acc'])}</td><td>{lg['base_log_loss']:.3f}</td></tr>"
             f"<tr><td><b>Modelul final</b></td><td><b>{pct(lg['acc'])}</b> (95%: {pct(lg['acc_ci95'][0])}–{pct(lg['acc_ci95'][1])})</td>"
             f"<td>{lg['log_loss']:.3f}</td></tr></table>"]
    pc = lg.get("per_competition") or {}
    if pc:
        rows = "".join(f"<tr><td>{_e(_comp_label(k))}</td><td>{v['n']}</td><td>{pct(v['acc'])}</td><td>{pct(v['base_acc'])}</td></tr>" for k, v in pc.items())
        parts.append("<table><tr><th>Campionat</th><th>Meciuri</th><th>Acuratețe model</th><th>Acuratețe bază</th></tr>" + rows + "</table>")
    cal = lg.get("calibration") or []
    if cal:
        rows = "".join(f"<tr><td>{_e(c['bucket'])}</td><td>{c['n']}</td><td>{pct(c['avg_conf'])}</td><td><b>{pct(c['hit'])}</b></td></tr>" for c in cal)
        parts.append("<table><tr><th>Încrederea modelului</th><th>Meciuri</th><th>Încredere medie</th><th>Corecte în realitate</th></tr>" + rows + "</table>")
    ou, bt = lg.get("over25") or {}, lg.get("btts") or {}
    if ou and bt:
        parts.append(f"<div class='note'>Peste/Sub 2.5: acuratețe {pct(ou['acc'])} (alegând mereu varianta mai frecventă: {pct(ou['base_acc'])}); log-loss {ou['model_ll']:.4f} vs {ou['base_ll']:.4f} la media istorică. "
                     f"Ambele marchează: acuratețe {pct(bt['acc'])} (bază {pct(bt['base_acc'])}), log-loss {bt['model_ll']:.4f} vs {bt['base_ll']:.4f} — practic nicio îmbunătățire.</div>")
    share = lg.get("predicted_class_share") or {}
    if share:
        parts.append(f"<div class='note'>Limite: modelul prezice «egal» în {pct(share.get('D', 0))} din cazuri (reale: {pct(lg.get('draw_rate', 0))}) — nu va nimeri niciodată un egal ca predicție 1X2, "
                     "ci doar îți arată cât de aproape sunt echipele (vezi dubla șansă). Forma pe ultimele 5, H2H și odihna nu au crescut acuratețea peste Elo nici la campionate.</div>")
    return "".join(parts)


def _extra_cup_block(comp: str, d: dict | None) -> str:
    """Europa / Conference League: rezumatul de backtest + ce NU știm (datele se opresc în 2024-25)."""
    label = _comp_label(comp)
    if not d:
        return f"<div class='warn'>Rezumatul de backtest nu are secțiunea pentru {_e(label)} — rulează din nou _check_real_cups_data.py.</div>"
    parts = [f"<h4>Backtest walk-forward pe {_e(label)} ({_e(d['seasons'])}, {d['n']} meciuri)</h4>",
             "<div class='note'>Mult mai greu de prezis decât Champions League: mai multe cluburi fără campionat în datele mele, diferențe mici de forță, "
             "iar openfootball are Europa/Conference League doar până în 2024-25 (nu există sursă gratuită verificată pentru rezultatele recente).</div>",
             "<table><tr><th>Model</th><th>Acuratețe 1X2</th><th>Log-loss (mai mic = mai bine)</th></tr>"
             f"<tr><td>Baza: mereu gazdele</td><td>{pct(d['base_acc'])}</td><td>{d['base_log_loss']:.3f}</td></tr>"
             f"<tr><td><b>Modelul final</b></td><td><b>{pct(d['acc'])}</b> (95%: {pct(d['acc_ci95'][0])}–{pct(d['acc_ci95'][1])})</td><td>{d['log_loss']:.3f}</td></tr></table>"]
    ps = "".join(f"<tr><td>{_e(k)}</td><td>{v['n']}</td><td>{pct(v['acc'])}</td><td>{pct(v['base_acc'])}</td></tr>" for k, v in (d.get("per_season") or {}).items())
    if ps:
        parts.append("<table><tr><th>Sezon</th><th>Meciuri</th><th>Acuratețe model</th><th>Acuratețe bază</th></tr>" + ps + "</table>")
    bh = d.get("by_history") or {}
    if bh:
        lab = {"both": "Ambele cluburi cu campionat în date", "one": "Doar un club cu campionat în date", "none": "Niciunul cu campionat în date"}
        rows = "".join(f"<tr><td>{lab[k]}</td><td>{bh[k]['n']}</td><td>{pct(bh[k]['acc'])}</td><td>{pct(bh[k]['base_acc'])}</td></tr>" for k in ("both", "one", "none") if k in bh)
        parts.append("<table><tr><th>Tip de meci</th><th>Meciuri</th><th>Acuratețe model</th><th>Acuratețe bază</th></tr>" + rows + "</table>")
    parts.append(f"<div class='note'>{_e(_markets_note(comp))}</div>")
    return "".join(parts)


def render_accuracy_tab(engine: ci.CupEngine) -> str:
    s = load_backtest_summary()
    parts = [CSS, '<div class="cg">']
    fr = engine.data_freshness().rename(columns={"Competition": "Competiție", "Date": "Ultimul meci", "Zile_in_urma": "Zile în urmă"})
    fr["Ultimul meci"] = fr["Ultimul meci"].dt.strftime("%Y-%m-%d")
    parts.append("<h4>Cât de proaspete sunt datele</h4>" + fr.to_html(index=False, border=0))
    cl_age = int(engine.data_freshness().set_index("Competition").loc["CL", "Zile_in_urma"]) if "CL" in set(fr["Competiție"]) else None
    if cl_age is not None and cl_age > 14:
        parts.append(f'<div class="bad">Ultimul meci CL din date e de acum {cl_age} zile. Dacă sezonul CL e în desfășurare, ratingurile NU includ meciurile mai noi: '
                     "adaugă-le (cheie football-data.org sau CSV propriu) și apasă «Reîncarcă datele». Fără asta, predicțiile folosesc forța de la finalul datelor.</div>")
    fdf = engine.data_freshness()
    stale = [f"{_comp_label(r.Competition)} ({int(r.Zile_in_urma)} zile)" for r in fdf.itertuples(index=False)
             if r.Competition in ci.TOP5_KEYS and r.Zile_in_urma > 21]
    if stale:
        parts.append('<div class="bad">Ultimul meci din ' + _e(", ".join(stale)) + " e mai vechi de 3 săptămâni. Dacă sezonul e în desfășurare (nu e vară / pauză de iarnă), "
                     "ratingurile NU includ meciurile mai noi: lasă bifat football-data.co.uk sau dă cheia football-data.org / un CSV și apasă «Reîncarcă datele».</div>")
    if s:
        m = s["models"]
        fin = m.get("blend0.75", {})
        base = m.get("base", {})
        parts.append(f"<h4>Backtest walk-forward pe Champions League reală ({_e(s['seasons'])}, {s['n']} meciuri)</h4>"
                     "<div class='note'>Fiecare sezon e prezis de un model antrenat DOAR pe meciurile dinaintea lui. Nu e acuratețe «promisă», e ce s-a întâmplat în trecut.</div>"
                     "<table><tr><th>Model</th><th>Acuratețe 1X2</th><th>Log-loss (mai mic = mai bine)</th><th>Acuratețe la încredere ≥65%</th></tr>"
                     f"<tr><td>Baza: mereu gazdele</td><td>{pct(base.get('accuracy', 0))}</td><td>{base.get('log_loss', 0):.3f}</td><td>—</td></tr>"
                     f"<tr><td><b>Modelul final</b></td><td><b>{pct(fin.get('accuracy', 0))}</b> (95%: {pct(s['acc_ci95'][0])}–{pct(s['acc_ci95'][1])})</td>"
                     f"<td>{fin.get('log_loss', 0):.3f}</td><td>{pct(fin.get('acc_conf65', 0))} pe {fin.get('n_conf65', 0)} meciuri</td></tr></table>")
        ps = "".join(f"<tr><td>{_e(k)}</td><td>{v['n']}</td><td>{pct(v['acc'])}</td><td>{pct(v['base_acc'])}</td></tr>" for k, v in s["per_season"].items())
        parts.append("<table><tr><th>Sezon</th><th>Meciuri</th><th>Acuratețe model</th><th>Acuratețe bază</th></tr>" + ps + "</table>")
        bh = s.get("by_history")
        if bh:
            lab = {"both": "Ambele cluburi cu campionat în date (marile meciuri tipice)", "one": "Doar un club cu campionat în date",
                   "none": "Niciunul cu campionat în date — fără valoare demonstrată"}
            rows = "".join(f"<tr><td>{lab[k]}</td><td>{bh[k]['n']}</td><td>{pct(bh[k]['acc'])}</td><td>{pct(bh[k]['base_acc'])}</td></tr>" for k in ("both", "one", "none") if k in bh)
            parts.append("<table><tr><th>Tip de meci</th><th>Meciuri</th><th>Acuratețe model</th><th>Acuratețe bază</th></tr>" + rows + "</table>")
        parts.append("<div class='note'>Limite: modelul aproape nu prezice niciodată egal (în backtest sub 1% din predicții, deși ~20% din meciuri sunt egaluri), "
                     f"deci un procent de ~{100 * fin.get('accuracy', 0):.0f}% nu poate urca mult peste asta doar din 1X2. Forma pe ultimele 5, H2H și odihna nu au crescut acuratețea peste Elo.</div>")
        parts.append(_league_accuracy_block(s.get("leagues")))
        for ck in ("EL", "ECL"):
            parts.append(_extra_cup_block(ck, (s.get("extra_cups") or {}).get(ck)))
    else:
        parts.append("<div class='warn'>Nu găsesc cups_backtest_summary.json — rulează _check_real_cups_data.py ca să-l generezi.</div>")
    parts.append("</div>")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Interfața
# ---------------------------------------------------------------------------
def build_ui(state: dict, log_path: str, rebuild=None):
    """`state['engine']` e motorul curent. `rebuild(fd_couk, key, csv_text)` -> motor nou (opțional)."""
    import ipywidgets as w

    eng: ci.CupEngine = state["engine"]
    comp_options = [(m["label"], k) for k, m in ci.COMPETITIONS.items()]
    labels = [c[0] for c in eng.club_choices("CL")]

    def lay(width="340px"):
        return w.Layout(width=width)

    comp = w.Dropdown(options=comp_options, value="CL", description="Competiția:", layout=lay("340px"))
    home = w.Combobox(options=labels, placeholder="Scrie ca să cauți gazda…", description="Gazde:", ensure_option=True, layout=lay("420px"))
    away = w.Combobox(options=labels, placeholder="Scrie ca să cauți oaspetele…", description="Oaspeți:", ensure_option=True, layout=lay("420px"))
    when = w.DatePicker(description="Data:", value=eng.today.date())
    stage = w.Dropdown(options=ci.STAGE_CHOICES, value="League phase", description="Faza:", layout=lay("300px"))
    leg1 = w.Checkbox(value=False, description="Este returul și știu turul (altfel îl iau din date, dacă e acolo)", indent=False, layout=lay("560px"))
    l1h = w.IntText(value=0, description="Tur: gazde de acum", layout=lay("230px"), style={"description_width": "130px"})
    l1a = w.IntText(value=0, description="oaspeți de acum", layout=lay("200px"), style={"description_width": "100px"})
    o1, ox, o2 = (w.FloatText(value=0.0, description=d, layout=lay("150px"), style={"description_width": "40px"}) for d in ("Cota 1", "Cota X", "Cota 2"))
    odds_acc = w.Accordion(children=[w.HBox([o1, ox, o2])], selected_index=None)
    odds_acc.set_title(0, "Cote (opțional)")
    btn = w.Button(description="Prezice", button_style="primary", icon="futbol-o")
    btn_log = w.Button(description="Salvează în jurnal", icon="save", tooltip="Adaugă predicția în jurnalul tău ca să-i verifici acuratețea reală")
    out1 = w.HTML(value="<div class='note'>Alege două cluburi și apasă «Prezice».</div>")
    status1 = w.HTML(value="")
    last = {"row": None}
    cup_only = [stage, leg1, l1h, l1a]          # fazele și tur/retur există doar la CL

    def refresh_choices(_=None):
        """Lista de cluburi + widgeturile de fază se potrivesc cu competiția aleasă."""
        e = state["engine"]
        opts = [c[0] for c in e.club_choices(comp.value)]
        home.value, away.value = "", ""
        home.options, away.options = opts, opts
        for wd in cup_only:
            wd.layout.display = "none" if ci.is_league(comp.value) else ""
        last["row"] = None
        out1.value = "<div class='note'>Alege două cluburi și apasă «Prezice».</div>"
        status1.value = ""

    comp.observe(refresh_choices, names="value")

    def predict_clicked(_=None):
        eng = state["engine"]
        h, hs = eng.resolve_name(home.value)
        a, as_ = eng.resolve_name(away.value)
        if h is None or a is None:
            bad = home.value if h is None else away.value
            sug = hs if h is None else as_
            out1.value = f'<div class="cg"><div class="bad">Nu găsesc clubul «{_e(bad)}». ' + (f"Poate: {_e(', '.join(sug))}." if sug else "Alege din listă.") + "</div></div>"
            return
        if h == a:
            out1.value = '<div class="cg"><div class="bad">Gazda și oaspetele sunt același club.</div></div>'
            return
        if when.value is None:
            out1.value = '<div class="cg"><div class="bad">Alege o dată.</div></div>'
            return
        if ci.is_league(comp.value):
            ctry = ci.COMPETITIONS[comp.value]["country"]
            wrong = [nm for nm, cid in ((home.value, h), (away.value, a)) if cid.split(":")[0] != ctry]
            if wrong:
                out1.value = (f'<div class="cg"><div class="bad">{_e(", ".join(wrong))} nu joacă în {_e(_comp_label(comp.value))} ({ctry}). '
                              "Schimbă competiția sau clubul.</div></div>")
                return
        g = float(l1h.value - l1a.value) if (leg1.value and not ci.is_league(comp.value)) else None
        row = eng.predict_one(h, a, pd.Timestamp(when.value), stage.value, g, competition=comp.value)
        ex = eng.explain(row)
        odds = (o1.value, ox.value, o2.value) if any(v > 0 for v in (o1.value, ox.value, o2.value)) else None
        out1.value = render_prediction(eng, row, ex, odds)
        last["row"] = row
        status1.value = ""

    def log_clicked(_=None):
        if last["row"] is None:
            status1.value = "<span class='note'>Fă întâi o predicție.</span>"
            return
        n = ci.append_to_log(pd.DataFrame([last["row"]]), log_path)
        status1.value = f"<span class='note'>Salvat în {_e(log_path)} ({n} rânduri).</span>"

    btn.on_click(predict_clicked)
    btn_log.on_click(log_clicked)
    tab1 = w.VBox([w.HTML(CSS + "<div class='cg'><b>Un singur meci</b></div>"), comp, home, away, w.HBox([when, stage]), leg1, w.HBox([l1h, l1a]),
                   odds_acc, w.HBox([btn, btn_log]), status1, out1])

    # --- tab 2: listă ---------------------------------------------------------
    list_comp = w.Dropdown(options=[("Automat (din cluburi sau de pe rând)", AUTO_COMPETITION)] + comp_options, value=AUTO_COMPETITION,
                           description="Competiția:", layout=lay("460px"))
    area = w.Textarea(placeholder="2026-10-21; Real Madrid; Arsenal\n2026-10-25; Arsenal; Chelsea; Premier League\n2027-03-10; Bayern; PSG; Round of 16; 0-2",
                      layout=w.Layout(width="100%", height="130px"))
    from_api = w.Button(description="Ia meciurile viitoare din football-data.org", icon="cloud-download",
                        disabled=state["engine"].upcoming.empty, tooltip="Activ doar dacă ai dat cheia football-data.org la «Reîncarcă datele»")
    run_list = w.Button(description="Prezice toate", button_style="primary")
    dl = w.Button(description="Salvează CSV", icon="download")
    out2 = w.HTML(value="")
    st2 = {"table": None, "preds": None}

    def api_clicked(_=None):
        up = state["engine"].upcoming
        e = state["engine"]
        # campionat: scriu numele competiției; CL: faza (competiția se deduce: țări diferite sau fază eliminatorie)
        lines = [f"{r.Date.date()}; {e.name(r.HomeId)} ({r.HomeId.split(':')[0]}); {e.name(r.AwayId)} ({r.AwayId.split(':')[0]}); "
                 f"{_comp_label(r.Competition) if ci.is_league(r.Competition) else r.Stage}"
                 for r in up.dropna(subset=['HomeId', 'AwayId']).itertuples(index=False)]
        area.value = "\n".join(lines)

    def list_clicked(_=None):
        fx, errs = parse_fixture_lines(state["engine"], area.value, list_comp.value)
        msg = "".join(f'<div class="cg"><div class="bad">{_e(e)}</div></div>' for e in errs)
        if fx.empty:
            out2.value = msg or "<div class='note'>Nimic de prezis.</div>"
            return
        n_inf = int(fx["CompInferred"].sum())
        if n_inf:
            msg += (f'<div class="cg"><div class="note">Competiția a fost dedusă din cluburi pentru {n_inf} rânduri '
                    "(aceeași țară ⇒ campionatul țării, țări diferite ⇒ Champions League) — verifică coloana «Competiție».</div></div>")
        preds = state["engine"].predict(fx)
        st2["preds"] = preds
        st2["table"] = predictions_table(preds, state["engine"])
        out2.value = msg + render_table(st2["table"])

    def dl_clicked(_=None):
        if st2["table"] is None:
            return
        path = str(Path(log_path).with_name("predictii_lista.csv"))
        st2["table"].to_csv(path, index=False)
        out2.value += f"<div class='note'>Salvat: {_e(path)}</div>"
        try:  # doar în Colab
            from google.colab import files  # type: ignore
            files.download(path)
        except Exception:
            pass

    from_api.on_click(api_clicked)
    run_list.on_click(list_clicked)
    dl.on_click(dl_clicked)
    tab2 = w.VBox([w.HTML(CSS + "<div class='cg'><b>Mai multe meciuri deodată</b><div class='note'>O linie per meci: <code>data; gazde; oaspeți[; competiția][; faza][; scor tur]</code>. "
                          "Competiția poate fi «Premier League», «La Liga», «Serie A», «Bundesliga», «Ligue 1» sau «CL»; dacă lipsește, se folosește cea aleasă mai jos "
                          "sau (la «Automat») se deduce din cluburi. Faza și scorul turului contează doar la CL; «scor tur» e din perspectiva gazdei de acum "
                          "(0-2 = a pierdut turul cu 0-2).</div></div>"),
                   list_comp, area, w.HBox([from_api, run_list, dl]), out2])

    # --- tab 3: absențe -------------------------------------------------------
    abs_area = w.Textarea(placeholder="# Club, Jucător (câte unul pe rând)\nArsenal, Bukayo SAKA\nReal Madrid, Kylian MBAPPE",
                          layout=w.Layout(width="100%", height="140px"))
    abs_btn = w.Button(description="Aplică absențele", button_style="primary")
    abs_out = w.HTML(value="")

    def abs_clicked(_=None):
        bad = state["engine"].set_absences(abs_area.value)
        n = sum(len(v) for v in state["engine"].absences.values())
        abs_out.value = (f"<div class='cg'>Aplicate: {n} jucători. Numele trebuie scrise EXACT ca în lista de marcatori (ex. «Bukayo SAKA»). "
                         "Absența nu schimbă 1X2 (modelul nu știe valoarea individuală a jucătorilor), doar lista de marcatori." +
                         "".join(f"<div class='bad'>Neînțeles: {_e(b)}</div>" for b in bad) + "</div>")

    abs_btn.on_click(abs_clicked)
    tab3 = w.VBox([w.HTML(CSS + "<div class='cg'><b>Absențe</b><div class='note'>Accidentări/suspendări pe care le știi tu (eu nu le am din nicio sursă gratuită). "
                          "Jucătorul e scos din tabelul de marcatori, iar golurile lui se redistribuie celorlalți — ipoteză de bun-simț, nevalidată.</div></div>"),
                   abs_area, abs_btn, abs_out])

    # --- tab 4: date și acuratețe --------------------------------------------
    acc_html = w.HTML(value=render_accuracy_tab(eng))
    res_btn = w.Button(description="Actualizează jurnalul cu rezultatele reale", icon="refresh")
    res_out = w.HTML(value="")
    use_couk = w.Checkbox(value=True, description="Rezultate campionate recente din football-data.co.uk (fără cheie)", indent=False, layout=lay("560px"))
    key = w.Password(description="Cheie football-data.org:", placeholder="opțional (CL + 5 campionate: rezultate recente și meciuri viitoare)", layout=lay("520px"), style={"description_width": "170px"})
    up = w.FileUpload(accept=".csv", multiple=False, description="CSV rezultate")
    reload_btn = w.Button(description="Reîncarcă datele", icon="refresh", button_style="warning")
    reload_out = w.HTML(value="")

    def res_clicked(_=None):
        if not os.path.exists(log_path):
            res_out.value = "<div class='cg note'>Jurnalul e gol — salvează predicții din tabul «Meci».</div>"
            return
        r = ci.resolve_log(log_path, state["engine"].matches)
        if r["resolved"] == 0:
            res_out.value = f"<div class='cg note'>{r['pending']} predicții încă fără rezultat în date.</div>"
        else:
            res_out.value = (f"<div class='cg'>Rezolvate: <b>{r['resolved']}</b> · în așteptare: {r['pending']}<br>Acuratețe 1X2: <b>{pct(r['accuracy'])}</b> · "
                             f"log-loss {r['log_loss']:.3f} · scor exact: {pct(r['exact_score_hits'])}"
                             f"<div class='note'>Cu puține meciuri, procentul e foarte zgomotos (±{100 * 1.0 / max(r['resolved'], 1) ** 0.5 * 0.5:.0f} pp).</div></div>")

    def reload_clicked(_=None):
        if rebuild is None:
            reload_out.value = "<div class='cg note'>Reîncărcarea nu e disponibilă în acest mod.</div>"
            return
        reload_out.value = "<div class='cg note'>Se reconstruiește… (poate dura 1–2 minute)</div>"
        csv_text = None
        if up.value:
            item = up.value[0] if isinstance(up.value, (tuple, list)) else list(up.value.values())[0]
            csv_text = bytes(item["content"]).decode("utf-8-sig") if isinstance(item, dict) else bytes(item.content).decode("utf-8-sig")
        try:
            new = rebuild(use_couk.value, key.value.strip() or None, csv_text)
        except Exception as exc:
            reload_out.value = f'<div class="cg"><div class="bad">Eroare la reîncărcare: {_e(type(exc).__name__)}: {_e(exc)}</div></div>'
            return
        state["engine"] = new
        refresh_choices()
        from_api.disabled = new.upcoming.empty
        acc_html.value = render_accuracy_tab(new)
        reload_out.value = "<div class='cg'>" + "<br>".join(_e(x) for x in ci.summarize_report(new.report)) + "</div>"

    res_btn.on_click(res_clicked)
    reload_btn.on_click(reload_clicked)
    tab4 = w.VBox([acc_html, w.HTML(CSS + "<div class='cg'><h4>Completează datele recente</h4></div>"), use_couk, key, up, reload_btn, reload_out,
                   w.HTML(CSS + "<div class='cg'><h4>Acuratețea REALĂ a predicțiilor tale</h4><div class='note'>Predicțiile salvate din tabul «Meci» sunt comparate cu rezultatele care apar în date.</div></div>"),
                   res_btn, res_out])

    tabs = w.Tab(children=[tab1, tab2, tab3, tab4])
    for i, t in enumerate(["Meci", "Listă de meciuri", "Absențe", "Date și acuratețe"]):
        tabs.set_title(i, t)
    tabs._cups = dict(comp=comp, list_comp=list_comp, home=home, away=away, when=when, stage=stage, leg1=leg1, l1h=l1h, l1a=l1a, btn=btn, btn_log=btn_log, out1=out1,
                      area=area, run_list=run_list, out2=out2, abs_area=abs_area, abs_btn=abs_btn, abs_out=abs_out, res_btn=res_btn,
                      res_out=res_out, acc_html=acc_html, odds=(o1, ox, o2), reload_btn=reload_btn, dl=dl, st2=st2, status1=status1)
    return tabs


def launch(engine: ci.CupEngine | None = None, log_path: str | None = None, fdorg_key: str | None = None,
           fd_couk: bool = True, results_csv=None):
    """Construiește (dacă nu e dat) motorul și afișează interfața. În Colab: `import cups_gui; cups_gui.launch()`."""
    from IPython.display import display

    import config
    log_path = log_path or str(config.LOG_DIR / "predictii_log.csv")

    def rebuild(use_couk, key, csv_text):
        try:                                          # rezultatele Europa / Conference League din europa.csv (același fișier ca la site)
            import build_site
            euro = build_site.find_euro_csv("auto")
        except Exception:
            euro = None
        return ci.CupEngine.build(fd_couk=use_couk, fdorg_key=key or fdorg_key, results_csv=csv_text or results_csv, refresh=True, euro_csv=euro)

    if engine is None:
        engine = rebuild(fd_couk, fdorg_key, results_csv)
    for line in ci.summarize_report(engine.report):
        print(line)
    state = {"engine": engine}
    ui = build_ui(state, log_path, rebuild=rebuild)
    ui._cups_state = state          # ui._cups_state["engine"] = motorul curent (se schimbă după «Reîncarcă datele»)
    display(ui)
    return ui
