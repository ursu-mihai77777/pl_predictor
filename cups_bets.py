"""
cups_bets.py -- «Pariuri propuse» pe zi: reguli FIXE care aleg, dintre meciurile unei zile, ce merită pus pe bilet, plus evaluarea lor.

Reguli (scrise înainte de a le măsura, nu sunt reglate ca să arate bine)
------------------------------------------------------------------------
* **Pariuri simple**: pentru fiecare meci, pronosticul cu cea mai mare probabilitate dintre «principal» și «goluri» (cups_picks); rămân cele cu
  probabilitate ≥ 60%; cele mai probabile 5 din zi.
* **Bilet**: 2 sau 3 selecții din meciuri diferite, cele mai probabile dintre pariurile simple cu probabilitate ≥ 70%; probabilitatea biletului
  = produsul probabilităților (meciuri diferite, le tratez ca independente). Fără 2 selecții eligibile: nu propun bilet.
* **Neobișnuite**: cele mai «ciudate» 2 evenimente ale zilei (cel mai mare raport față de frecvența obișnuită, ponderat cu √probabilitatea),
  câte unul pe meci, cu probabilitate ≥ 15%. Ies rar: sunt etichetate «risc mare».
* Pentru fiecare selecție: probabilitatea modelului, cota corectă (1/p) și **cota minimă** de la care ar avea valoare (1/p × 1.05, regula din
  cups_picks); cât de des a ieșit un pronostic de același fel în backtest (când există).

* **Cele 3 propuneri ale zilei** (`tiers`): reguli fixe, citite din aceleași selecții de mai sus.
    - **Sigur**: cea mai probabilă selecție simplă a zilei, dacă are probabilitate ≥ 70%.
    - **Mediu**: bilet de 2 selecții din alte meciuri decât cel «sigur», fiecare ≥ 60% (cele mai probabile două).
    - **Riscant**: cel mai neobișnuit eveniment al zilei (≥ 15%), dintr-un meci neafectat de celelalte două când se poate.
  Fiecare nivel își are rata de reușită măsurată separat (real / reconstituit, pe zile și pe săptămâni).

* **Combinații** (`combos`, README 8.21), reguli fixe, aceleași în fiecare zi; fiecare e o listă de selecții ale căror probabilități se înmulțesc (meciuri diferite),
  în afară de «același meci», unde probabilitatea comună vine din matricea de scor (cups_combos):
    - `dc2` / `dc3`: 2 sau 3 duble șanse (1X / X2, cea mai probabilă pe meci) din meciuri diferite, fiecare ≥ 75%;
    - `goals2`: 2 pronosticuri de goluri (Peste 1.5 / Peste 2.5 / Sub 2.5) din meciuri diferite, fiecare ≥ 65%;
    - `long4`: 4 selecții din meciuri diferite (pronosticul cel mai probabil al fiecărui meci), fiecare ≥ 65%;
    - `sgp`: până la 3 combinații în același meci (ex. «gazdele nu pierd + Peste 1.5»), câte una pe meci, probabilitate comună ≥ 50%;
    - `weird2`: cele 2 evenimente neobișnuite ale zilei într-un singur bilet (loterie).
  Ele NU sunt mai bune decât pariurile simple: înmulțirea probabilităților scade șansa, iar marja casei se adună la fiecare selecție.

Ce NU face
----------
Nu are cote reale: nu poate spune că o selecție «are valoare» și nu poate calcula profit. «Cota minimă» e un prag pe care îl compari TU cu
cota casei. Rata de succes a unei selecții cu probabilitatea p nu depășește p pe termen lung, iar casa își ia marja: pe un bilet cu 3 selecții
a câte 75%, șansa de a ieși tot e ~42%. Nu e o recomandație de a paria; e o listă ordonată după probabilitate.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import cups_combos as cc
import cups_exotics as cx
import cups_history as ch
import cups_inference as ci
import cups_picks as cpk

TOP_SINGLES = 5
SINGLE_MIN_P = 0.60
TICKET_MIN_P = 0.70
TICKET_MAX_LEGS = 3
ODD_N = 2
ODD_MIN_P = 0.15
TIERS = ("safe", "medium", "risky")
TIER_SAFE_MIN_P = 0.70        # «sigur»: cea mai probabilă selecție a zilei, doar dacă are cel puțin atât
TIER_MEDIUM_MIN_P = SINGLE_MIN_P   # «mediu»: fiecare din cele 2 selecții are cel puțin atât
TIER_MEDIUM_LEGS = 2
TIER_RISKY_MIN_P = ODD_MIN_P  # «riscant»: cel mai neobișnuit eveniment al zilei
# Ghid de miză din pagină. NU e o strategie de profit (nu s-a găsit avantaj față de cotele casei: README 8.15), ci un plafon al pierderii:
CLV_MIN_N = 30            # sub atâtea pariuri cu ambele cote nu spun nimic despre CLV
CLV_HALF_WIDTH = 0.01     # cât de îngust vreau intervalul CLV (±1 punct) ca să-l pot citi: de aici «câte pariuri îmi trebuie»
STAKE_PCT = 1.0          # % din bugetul tău pentru o lună, pe un pariu simplu (aceeași miză la toate)
STAKE_MAX_PER_DAY = 3    # pariuri simple pe zi, cel mult (=> cel mult 3% din buget riscat într-o zi)
COMBO_KINDS = ("dc2", "dc3", "goals2", "long4", "sgp", "weird2")
COMBO_NAME = {"dc2": "Dublă de duble șanse", "dc3": "Triplă de duble șanse", "goals2": "Dublă de goluri", "long4": "Bilet lung (4 selecții)", "sgp": "În același meci", "weird2": "Dublă de neobișnuite"}
DC_MIN_P = 0.75          # fiecare dublă șansă dintr-o combinație dc2 / dc3
GOALS_MIN_P = 0.65       # fiecare pronostic de goluri din goals2
LONG_MIN_P = 0.65        # fiecare selecție din long4
LONG_LEGS = 4
SGP_MIN_P = 0.50         # probabilitatea comună minimă a unei combinații în același meci
SGP_N = 3                # câte combinații «în același meci» pe zi

_REF_KEY = {"1": "main_1_2", "2": "main_1_2", "1X": "main_double", "X2": "main_double", "Peste 2.5": "Peste 2.5", "Peste 1.5": "Peste 1.5"}


def _rel(m: dict, code: str, is_main: bool, ref: dict | None) -> dict | None:
    """Cât de des a ieșit în backtest un pronostic de același fel, în același tip de competiție (din cups_backtest_summary.json)."""
    if not ref:
        return None
    key = _REF_KEY.get(code)
    if key is None:
        return None
    if code in ("1X", "X2") and not is_main:
        key = "safer_double"
    r = ((ref.get(ci.confidence_kind(m["id"].split("|")[1])) or {}).get("picks") or {}).get(key)
    return dict(n=int(r["n"]), hit=round(float(r["hit"]), 4)) if r else None


def _tip(m: dict, code: str, text: str, p: float, kind: str, is_main: bool, ref: dict | None, event: str | None = None) -> dict:
    return dict(mid=m["id"], date=m["date"], t=m.get("t"), comp=m["id"].split("|")[1], home=m["h"]["name"], away=m["a"]["name"], kind=kind,
                code=code, text=text, p=round(float(p), 4), fair=round(1.0 / p, 2), min_odds=round((1 + cpk.VALUE_MIN_EV) / p, 2),
                value_ok=bool(p >= cpk.VALUE_MIN_P), rel=_rel(m, code, is_main, ref) if kind == "tip" else None, event=event, hit=None)


def _tip_hit(t: dict, hg: int, ag: int) -> bool:
    if t["kind"] == "sgp":
        return cc.sgp_hit(t["code"], hg, ag)
    if t["kind"] == "odd":
        return bool(cx.event_flags(np.array([hg]), np.array([ag]))[0][cx.MARKET_IDS.index(t["event"])])
    return bool(cpk.pick_hit(t["code"], hg, ag))


def match_tip(m: dict, ref: dict | None = None) -> dict | None:
    """Cel mai probabil pronostic (principal sau goluri) al unui meci, sau None."""
    c = []
    mn, gl = m["pick"].get("main"), m["pick"].get("goals")
    if mn:
        c.append(_tip(m, mn["code"], mn["text"], mn["p"], "tip", True, ref))
    if gl:
        c.append(_tip(m, gl["code"], cpk.CODE_TEXT.get(gl["code"], gl["code"]), gl["p"], "tip", False, ref))
    return max(c, key=lambda t: t["p"]) if c else None


def _tier(name: str, legs: list[dict]) -> dict:
    """Un nivel de risc: o selecție sau un bilet. Probabilitatea = produsul (meciuri diferite, tratate ca independente)."""
    p = float(np.prod([t["p"] for t in legs]))
    return dict(tier=name, legs=[dict(t) for t in legs], p=round(p, 4), fair=round(1.0 / p, 2), min_odds=round((1 + cpk.VALUE_MIN_EV) / p, 2), hit=None,
                mode=("retro" if all(t.get("mode") == "retro" for t in legs) else "forward"))


def pick_tiers(ranked: list[dict], odd: list[dict]) -> dict:
    """`ranked`: selecțiile simple ≥ 60% ale zilei, ordonate descrescător după probabilitate; `odd`: evenimentele neobișnuite, cel mai bun întâi.
    Întoarce {safe, medium, risky}: fiecare un nivel (`_tier`) sau None dacă ziua nu are ce trebuie (nu se completează cu selecții mai slabe)."""
    safe = _tier("safe", [ranked[0]]) if ranked and ranked[0]["p"] >= TIER_SAFE_MIN_P else None
    used = {safe["legs"][0]["mid"]} if safe else set()
    pool = [t for t in ranked if t["p"] >= TIER_MEDIUM_MIN_P and t["mid"] not in used]
    medium = _tier("medium", pool[:TIER_MEDIUM_LEGS]) if len(pool) >= TIER_MEDIUM_LEGS else None
    if medium:
        used |= {l["mid"] for l in medium["legs"]}
    cand = [t for t in odd if t["p"] >= TIER_RISKY_MIN_P]
    free = [t for t in cand if t["mid"] not in used]
    risky = _tier("risky", [(free or cand)[0]]) if cand else None
    return dict(safe=safe, medium=medium, risky=risky)


def _combo(kind: str, legs: list[dict], key: str | None = None, p: float | None = None) -> dict:
    """O combinație: `legs` (selecții din meciuri diferite, sau o singură selecție «în același meci» cu `p` = probabilitatea comună din matrice)."""
    p = float(np.prod([l["p"] for l in legs])) if p is None else float(p)
    return dict(key=key or kind, kind=kind, legs=[dict(l) for l in legs], p=round(p, 4), fair=round(1.0 / p, 2), min_odds=round((1 + cpk.VALUE_MIN_EV) / p, 2), hit=None,
                mode=("retro" if all(l.get("mode") == "retro" for l in legs) else "forward"), corr=(kind == "sgp"))


def _rank(ts: list[dict]) -> list[dict]:
    return sorted(ts, key=lambda t: (-t["p"], t["comp"], t["t"] or "99:99", t["home"]))


def build_combos(use: list[tuple[dict, str]], tips: list[tuple[dict, dict]], odds_: list[dict], ref: dict | None = None) -> list[dict]:
    """Combinațiile zilei (vezi docstring-ul modulului). `use`: [(meci, 'retro'|'forward')]; `tips`: [(pronostic, meci)] ≥ 60%, cel mai probabil întâi; `odds_`: evenimentele neobișnuite alese."""
    out: list[dict] = []
    dcs, gls, sgs = [], [], []
    for m, k in use:
        dc = m.get("dc")
        if dc and len(dc) >= 2:
            code, p = ("1X", float(dc[0])) if dc[0] >= dc[1] else ("X2", float(dc[1]))
            if p >= DC_MIN_P:
                t = _tip(m, code, cpk.CODE_TEXT[code], p, "tip", False, ref)
                t["mode"] = k
                dcs.append(t)
        g = (m.get("pick") or {}).get("goals")
        if g and g["p"] >= GOALS_MIN_P:
            t = _tip(m, g["code"], cpk.CODE_TEXT.get(g["code"], g["code"]), g["p"], "tip", False, ref)
            t["mode"] = k
            gls.append(t)
        sg = m.get("sgp")
        if sg:
            code = max(sg, key=lambda c: sg[c])
            if sg[code] >= SGP_MIN_P:
                t = _tip(m, code, cc.sgp_text(code, m["h"]["name"], m["a"]["name"]), sg[code], "sgp", False, None)
                t["mode"] = k
                sgs.append(t)
    dcs, gls, sgs = _rank(dcs), _rank(gls), _rank(sgs)
    if len(dcs) >= 2:
        out.append(_combo("dc2", dcs[:2]))
    if len(dcs) >= 3:
        out.append(_combo("dc3", dcs[:3]))
    if len(gls) >= 2:
        out.append(_combo("goals2", gls[:2]))
    long_ = [t for t, _ in tips if t["p"] >= LONG_MIN_P][:LONG_LEGS]
    if len(long_) >= LONG_LEGS:
        out.append(_combo("long4", long_))
    for t in sgs[:SGP_N]:
        out.append(_combo("sgp", [t], key="sgp:" + t["mid"], p=t["p"]))
    if len(odds_) >= 2:
        out.append(_combo("weird2", odds_[:2]))
    return out


def day_bets(matches: list[dict], ref: dict | None = None, now=None) -> dict:
    """Propunerile unei zile. `matches`: meciurile zilei din payload. Meciurile jucate (`res`) dau propuneri «retro» (cu rezultat),
    cele de jucat dau «forward» doar dacă sunt încă înainte de meci (regula din cups_history); celelalte se omit."""
    now = pd.Timestamp(now) if now is not None else None
    use, skipped = [], 0
    for m in matches:
        if m.get("missing_result"):
            continue
        if m.get("res"):
            use.append((m, "retro"))
        elif now is None or ch.is_prematch(now, m["date"], m.get("t")):
            use.append((m, "forward"))
        else:
            skipped += 1
    mode = "retro" if use and all(k == "retro" for _, k in use) else "forward"
    tips = []
    for m, k in use:
        t = match_tip(m, ref)
        if t and t["p"] >= SINGLE_MIN_P:
            t["mode"] = k
            tips.append((t, m))
    tips.sort(key=lambda x: (-x[0]["p"], x[0]["comp"], x[0]["t"] or "99:99", x[0]["home"]))
    singles = [t for t, _ in tips[:TOP_SINGLES]]
    legs = [t for t, _ in tips if t["p"] >= TICKET_MIN_P][:TICKET_MAX_LEGS]
    ticket = None
    if len(legs) >= 2:
        p = float(np.prod([t["p"] for t in legs]))
        ticket = dict(legs=[dict(t) for t in legs], p=round(p, 4), fair=round(1.0 / p, 2), min_odds=round((1 + cpk.VALUE_MIN_EV) / p, 2), hit=None,
                      mode=("retro" if all(t["mode"] == "retro" for t in legs) else "forward"))
    odd = []
    for m, k in use:
        best = None
        for n in m.get("notable", []):
            if n["p"] >= ODD_MIN_P and (best is None or n["lift"] * math.sqrt(n["p"]) > best[0]):
                best = (n["lift"] * math.sqrt(n["p"]), n)
        if best:
            n = best[1]
            t = _tip(m, n["id"], n["text"], n["p"], "odd", False, None, event=n["id"])
            t["mode"], t["base"], t["lift"] = k, round(float(n["base"]), 4), round(float(n["lift"]), 3)
            odd.append((best[0], t, m))
    odd.sort(key=lambda x: -x[0])
    odds_ = [t for _, t, _ in odd[:ODD_N]]
    by_mid = {m["id"]: m for m, _ in use}
    tiers = pick_tiers([t for t, _ in tips], [t for _, t, _ in odd])
    combos = build_combos(use, tips, odds_, ref)
    for t in singles + odds_ + ([] if not ticket else ticket["legs"]) + [l for tr in tiers.values() if tr for l in tr["legs"]] + [l for c in combos for l in c["legs"]]:
        m = by_mid[t["mid"]]
        if m.get("res"):
            t["hit"] = _tip_hit(t, m["res"]["hg"], m["res"]["ag"])
    if ticket and all(l["hit"] is not None for l in ticket["legs"]):
        ticket["hit"] = all(l["hit"] for l in ticket["legs"])
    for tr in tiers.values():
        if tr and all(l["hit"] is not None for l in tr["legs"]):
            tr["hit"] = all(l["hit"] for l in tr["legs"])
    for c in combos:
        if all(l["hit"] is not None for l in c["legs"]):
            c["hit"] = all(l["hit"] for l in c["legs"])
    return dict(mode=mode, singles=singles, ticket=ticket, odd=odds_, tiers=tiers, combos=combos, skipped_started=skipped, n_matches=len(use))


def bets_by_day(matches: list[dict], ref: dict | None = None, now=None) -> dict[str, dict]:
    days: dict[str, list] = {}
    for m in matches:
        days.setdefault(m["date"], []).append(m)
    return {d: day_bets(ms, ref, now) for d, ms in sorted(days.items())}


# ---------------------------------------------------------------------------
# jurnalul propunerilor «forward» + rezumate
# ---------------------------------------------------------------------------
def _sig(b: dict) -> str:
    tiers = [[name, [[l["mid"], l["code"], round(l["p"], 4)] for l in tr["legs"]]] for name, tr in sorted((b.get("tiers") or {}).items()) if tr]
    combos = [[c["key"], [[l["mid"], l["code"], round(l["p"], 4)] for l in c["legs"]]] for c in sorted(b.get("combos") or [], key=lambda c: c["key"])]
    return json.dumps([[t["mid"], t["code"], round(t["p"], 4)] for t in b["singles"]] + [[t["mid"], t["code"], round(t["p"], 4)] for t in b["odd"]]
                      + ([[l["mid"], l["code"]] for l in b["ticket"]["legs"]] if b["ticket"] else []) + tiers + ([["combos", combos]] if combos else []))


def load_proposals(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue                      # o linie stricată nu oprește restul
    return out


def update_proposals(path, bets: dict[str, dict], now) -> int:
    """Adaugă propunerile «forward» noi sau schimbate ale zilelor (rândurile vechi rămân neatinse). Întoarce câte linii s-au adăugat."""
    prev: dict[str, str] = {}
    for r in load_proposals(path):
        prev[r["day"]] = _sig(r)
    lines = []
    for day, b in bets.items():
        if b["mode"] != "forward" or not (b["singles"] or b["odd"] or b["ticket"] or b.get("combos")):
            continue
        fwd = dict(b, singles=[t for t in b["singles"] if t.get("mode") == "forward"], odd=[t for t in b["odd"] if t.get("mode") == "forward"],
                   ticket=(b["ticket"] if b["ticket"] and b["ticket"]["mode"] == "forward" else None),
                   tiers={k: tr for k, tr in (b.get("tiers") or {}).items() if tr and tr["mode"] == "forward"},
                   combos=[c for c in (b.get("combos") or []) if c["mode"] == "forward"])
        if not (fwd["singles"] or fwd["odd"] or fwd["ticket"] or fwd["tiers"] or fwd["combos"]) or prev.get(day) == _sig(fwd):
            continue
        lines.append(json.dumps(dict(day=day, made_at=pd.Timestamp(now).strftime("%Y-%m-%dT%H:%M"), singles=fwd["singles"], ticket=fwd["ticket"], odd=fwd["odd"],
                                     tiers=fwd["tiers"], combos=fwd["combos"]), ensure_ascii=False))
    if lines:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    return len(lines)


def _stat(hits: list[bool], ps: list[float]) -> dict | None:
    if not hits:
        return None
    return dict(n=len(hits), hit=round(sum(hits) / len(hits), 4), avg_p=round(float(np.mean(ps)), 4), ci=ch.wilson(sum(hits), len(hits)))


def week_start(day: str) -> str:
    """Luni din săptămâna zilei (săptămâna ISO: luni–duminică), ca text AAAA-LL-ZZ."""
    d = pd.Timestamp(day)
    return (d - pd.Timedelta(days=int(d.dayofweek))).date().isoformat()


def evaluate(days: dict[str, dict]) -> dict:
    """Rezumat pe zile cu rezultate: `days` = {zi: bets} în care selecțiile au `hit`. Întoarce totaluri + serie pe zile + serie pe săptămâni
    (luni–duminică). `tiers` = cele 3 niveluri de risc, fiecare cu rata de reușită; la `daily` / `weekly`, `tiers[nivel]` = {n, hits}."""
    tot = dict(singles=([], []), odd=([], []), ticket=([], []))
    tier_tot = {k: ([], []) for k in TIERS}
    combo_tot = {k: ([], []) for k in COMBO_KINDS}
    series = []
    for day, b in sorted(days.items()):
        s = [t for t in b["singles"] if t.get("hit") is not None]
        o = [t for t in b["odd"] if t.get("hit") is not None]
        tk = b["ticket"] if b["ticket"] and b["ticket"].get("hit") is not None else None
        tr = {k: v for k, v in (b.get("tiers") or {}).items() if v and v.get("hit") is not None}
        for c in b.get("combos") or []:                       # combinațiile se numără separat, pe fel de combinație (nu intră în seria pe zile)
            if c.get("hit") is not None and c["kind"] in combo_tot:
                combo_tot[c["kind"]][0].append(bool(c["hit"]))
                combo_tot[c["kind"]][1].append(c["p"])
        if not (s or o or tk or tr):
            continue
        for k, v in tr.items():
            tier_tot[k][0].append(bool(v["hit"]))
            tier_tot[k][1].append(v["p"])
        for key, lst in (("singles", s), ("odd", o)):
            tot[key][0].extend(bool(t["hit"]) for t in lst)
            tot[key][1].extend(t["p"] for t in lst)
        if tk:
            tot["ticket"][0].append(bool(tk["hit"]))
            tot["ticket"][1].append(tk["p"])
        series.append(dict(d=day, singles=dict(n=len(s), hits=sum(bool(t["hit"]) for t in s)), odd=dict(n=len(o), hits=sum(bool(t["hit"]) for t in o)),
                           ticket=None if not tk else dict(legs=len(tk["legs"]), won=bool(tk["hit"]), p=tk["p"]),
                           tiers={k: dict(n=1, hits=int(bool(v["hit"])), p=v["p"]) for k, v in tr.items()}))
    weeks: dict[str, dict] = {}
    for r in series:
        w = weeks.setdefault(week_start(r["d"]), dict(w=week_start(r["d"]), singles=dict(n=0, hits=0), odd=dict(n=0, hits=0), ticket=dict(n=0, hits=0),
                                                       tiers={k: dict(n=0, hits=0, p=0.0) for k in TIERS}))
        for k in ("singles", "odd"):
            w[k]["n"] += r[k]["n"]; w[k]["hits"] += r[k]["hits"]
        if r["ticket"]:
            w["ticket"]["n"] += 1; w["ticket"]["hits"] += int(r["ticket"]["won"])
        for k, v in r["tiers"].items():
            w["tiers"][k]["n"] += 1; w["tiers"][k]["hits"] += v["hits"]; w["tiers"][k]["p"] += v["p"]
    for w in weeks.values():
        for v in w["tiers"].values():
            v["p"] = round(v["p"] / v["n"], 4) if v["n"] else None           # probabilitatea medie spusă (media pe zilele cu rezultat)
    return dict(singles=_stat(*tot["singles"]), odd=_stat(*tot["odd"]), ticket=_stat(*tot["ticket"]), tiers={k: _stat(*tier_tot[k]) for k in TIERS},
                combos={k: _stat(*combo_tot[k]) for k in COMBO_KINDS}, daily=series, weekly=[weeks[k] for k in sorted(weeks)])


def merge_proposals(props: list[dict], played: set[str]) -> dict[str, dict]:
    """Propunerea finală a fiecărei zile. Se pornește de la ultima înregistrare (cea mai nouă, făcută înainte de meciurile rămase) și se păstrează,
    din cele mai vechi, selecțiile meciurilor DEJA JUCATE: ele au dispărut din ultima înregistrare doar pentru că între timp au început,
    nu pentru că s-ar fi schimbat părerea. Selecțiile unor meciuri încă nejucate, scoase din clasament la o rulare ulterioară, nu se păstrează."""
    by_day: dict[str, list] = {}
    for r in sorted(props, key=lambda r: r["made_at"]):
        by_day.setdefault(r["day"], []).append(r)
    out = {}
    for day, recs in by_day.items():
        last = recs[-1]
        keep = {k: {t["mid"]: t for t in last[k]} for k in ("singles", "odd")}
        for r in reversed(recs[:-1]):                       # mai noi întâi: dintre versiunile aceluiași meci câștigă cea mai recentă
            for k in ("singles", "odd"):
                for t in r[k]:
                    if t["mid"] in played and t["mid"] not in keep[k]:
                        keep[k][t["mid"]] = t
        ticket = last["ticket"]
        if ticket is None:
            for r in reversed(recs[:-1]):
                if r["ticket"] and all(l["mid"] in played for l in r["ticket"]["legs"]):
                    ticket = r["ticket"]
                    break
        tiers = {}
        for name in TIERS:                                   # nivelul propus cel mai recent (toate selecțiile lui erau încă înainte de meci la acel moment)
            for r in reversed(recs):
                tr = (r.get("tiers") or {}).get(name)
                if tr:
                    tiers[name] = tr
                    break
        combos: dict[str, dict] = {}
        for r in reversed(recs):                             # fiecare combinație (după cheie): cea mai recentă propusă (la fel ca la niveluri)
            for c in r.get("combos") or []:
                combos.setdefault(c["key"], c)
        order = {k: i for i, k in enumerate(COMBO_KINDS)}
        out[day] = dict(day=day, made_at=last["made_at"], singles=sorted(keep["singles"].values(), key=lambda t: -t["p"]),
                        odd=sorted(keep["odd"].values(), key=lambda t: -t["p"]), ticket=ticket, tiers=tiers,
                        combos=sorted(combos.values(), key=lambda c: (order.get(c["kind"], 99), -c["p"], c["key"])))
    return out


def resolve_proposals(props: list[dict], results_by_mid: dict[str, tuple[int, int]]) -> dict[str, dict]:
    """Propunerile «forward» ale fiecărei zile (vezi `merge_proposals`), cu `hit` completat din rezultatele reale (ce lipsește rămâne None)."""
    out = {}
    for day, r in merge_proposals(props, set(results_by_mid)).items():
        b = dict(singles=[dict(t) for t in r["singles"]], odd=[dict(t) for t in r["odd"]], ticket=(dict(r["ticket"], legs=[dict(l) for l in r["ticket"]["legs"]]) if r["ticket"] else None),
                 tiers={k: dict(tr, legs=[dict(l) for l in tr["legs"]]) for k, tr in (r.get("tiers") or {}).items()},
                 combos=[dict(c, legs=[dict(l) for l in c["legs"]]) for c in (r.get("combos") or [])])
        for t in b["singles"] + b["odd"] + ([] if not b["ticket"] else b["ticket"]["legs"]) + [l for tr in b["tiers"].values() for l in tr["legs"]] + [l for c in b["combos"] for l in c["legs"]]:
            res = results_by_mid.get(t["mid"])
            t["hit"] = None if res is None else _tip_hit(t, *res)
        if b["ticket"]:
            b["ticket"]["hit"] = all(l["hit"] for l in b["ticket"]["legs"]) if all(l["hit"] is not None for l in b["ticket"]["legs"]) else None
        for tr in b["tiers"].values():
            tr["hit"] = all(l["hit"] for l in tr["legs"]) if all(l["hit"] is not None for l in tr["legs"]) else None
        for c in b["combos"]:
            c["hit"] = all(l["hit"] for l in c["legs"]) if all(l["hit"] is not None for l in c["legs"]) else None
        out[day] = b
    return out


def overlay_logged(bets: dict[str, dict], props: list[dict], results_by_mid: dict[str, tuple[int, int]], today: str) -> dict[str, dict]:
    """Ce arată fila «Pariuri propuse»: ce s-a propus de fapt înainte de meci (din jurnal), nu o reconstrucție.
    Zilele trecute (sau cele cu toate meciurile jucate) iau propunerea din jurnal; ziua de azi se completează cu selecțiile deja jucate, cu rezultat."""
    logged = resolve_proposals(props, results_by_mid)
    out = dict(bets)
    for day, lg in logged.items():
        cur = bets.get(day)
        if cur is None or not (lg["singles"] or lg["odd"] or lg["ticket"] or lg["tiers"] or lg["combos"]):
            continue
        lgt = lg["tiers"]
        if day < today or cur["mode"] == "retro":
            out[day] = dict(cur, mode="forward", singles=lg["singles"], odd=lg["odd"], ticket=lg["ticket"], skipped_started=0,
                            tiers={k: (lgt.get(k) or (cur.get("tiers") or {}).get(k)) for k in TIERS}, tiers_done=[],
                            combos=(lg["combos"] or cur.get("combos") or []), combos_done=[])
        else:
            have_s, have_o = {t["mid"] for t in cur["singles"]}, {t["mid"] for t in cur["odd"]}
            played_tk = lg["ticket"] if lg["ticket"] and lg["ticket"]["hit"] is not None else None
            now_t = cur.get("tiers") or {}
            done = [tr for k, tr in lgt.items() if tr["hit"] is not None and [l["mid"] for l in tr["legs"]] != [l["mid"] for l in ((now_t.get(k) or {}).get("legs") or [])]]
            now_c = {c["key"]: [l["mid"] for l in c["legs"]] for c in cur.get("combos") or []}
            cdone = [c for c in lg["combos"] if c["hit"] is not None and [l["mid"] for l in c["legs"]] != now_c.get(c["key"])]
            out[day] = dict(cur, singles=[t for t in lg["singles"] if t["hit"] is not None and t["mid"] not in have_s] + cur["singles"],
                            odd=[t for t in lg["odd"] if t["hit"] is not None and t["mid"] not in have_o] + cur["odd"], ticket=cur["ticket"] or played_tk,
                            tiers_done=done, combos_done=cdone)
    return out


# ---------------------------------------------------------------------------
# jurnalul personal: CLV (closing line value) și profit realizat
# ---------------------------------------------------------------------------
def _mean_ci(x: list[float]) -> dict | None:
    """Medie, abatere standard (ddof=1), eroare standard și interval 95% normal; None sub 2 valori."""
    n = len(x)
    if n < 2:
        return None if n == 0 else dict(n=n, mean=float(x[0]), sd=None, se=None, ci=None)
    a = np.asarray(x, float)
    sd = float(a.std(ddof=1))
    se = sd / math.sqrt(n)
    m = float(a.mean())
    return dict(n=n, mean=m, sd=sd, se=se, ci=[m - 1.96 * se, m + 1.96 * se])


def clv_stats(entries: list[dict]) -> dict:
    """`entries`: pariurile tale din jurnal, fiecare cu `p` (probabilitatea modelului), `taken` (cota luată), `closing` (cota la start, sau None)
    și `hit` (True/False, None = încă neplătit). Doar intrările cu `taken > 1` contează.
    CLV = cota luată ÷ cota de la start − 1 (>0: ai luat o cotă mai bună decât închiderea, la aceeași casă).
    Profit realizat la miză 1: cota − 1 dacă a ieșit, −1 dacă nu. «Așteptat» = media p·cotă − 1 (cât ar câștiga pariurile dacă modelul ar avea dreptate)."""
    ok = [e for e in entries if e.get("taken") and e["taken"] > 1]
    both = [e for e in ok if e.get("closing") and e["closing"] > 1]
    done = [e for e in ok if e.get("hit") is not None]
    clv = _mean_ci([e["taken"] / e["closing"] - 1 for e in both])
    prof = _mean_ci([(e["taken"] - 1) if e["hit"] else -1.0 for e in done])
    out = dict(n_taken=len(ok), n_clv=len(both), n_resolved=len(done), clv=clv, roi=prof, hits=sum(1 for e in done if e["hit"]),
               clv_pos=(sum(1 for e in both if e["taken"] > e["closing"]) / len(both)) if both else None,
               exp_roi=(float(np.mean([e["p"] * e["taken"] - 1 for e in ok])) if ok else None), min_n=CLV_MIN_N)
    out["need_n"] = int(math.ceil((1.96 * clv["sd"] / CLV_HALF_WIDTH) ** 2)) if clv and clv.get("sd") else None
    out["verdict"] = clv_verdict(out)
    return out


def clv_verdict(st: dict) -> str:
    """'few' (n < CLV_MIN_N), 'pos' (IC95 peste 0), 'neg' (IC95 sub 0), 'unclear' (IC include 0)."""
    c = st.get("clv")
    if st.get("n_clv", 0) < CLV_MIN_N or not c or not c.get("ci"):
        return "few"
    if c["ci"][0] > 0:
        return "pos"
    if c["ci"][1] < 0:
        return "neg"
    return "unclear"
