"""
email_alerts.py -- ponturile zilei pe e-mail, ÎNAINTE de meciuri (rulează în GitHub Actions / Colab după generarea paginii, ca `telegram_alerts.py`).

Trei feluri de mesaje (alegerea se face după ora UTC a rulării, ca la Telegram):
  * DIMINEAȚA (rularea de dinainte de 10:00 UTC): pariurile zilei (safe / medium / riscant, cu șansa și cota corectă), clasamentul ponturilor după șansa estimată,
    statisticile de meci propuse (cornere, cartonașe, suturi, faulturi: cu nota lor din backtest și cât a ieșit în test), toate meciurile zilei cu 1X2, avertisment de date vechi;
  * ÎNAINTE DE MECI (rulările de la 10:00 la 21:00 UTC): doar meciurile care încep în cel mult 90 de minute și n-au fost trimise încă, plus meciurile cu loturile de start
    abia confirmate (API-Football, opțional): cifre actualizate, formații, absenți, marcatori probabili, ponturile meciului;
  * SEARA (rularea de după 21:00 UTC): ce a ieșit din pariurile și statisticile propuse (selecție cu selecție, cu scorul) și bilanțul de la începutul urmăririi.

Reguli:
  * un fel de mesaj se trimite o singură dată pe zi (starea e în `state/email_state.json`; pentru «înainte de meci»: ce meci a fost deja trimis și dacă avea loturile confirmate);
  * parola, adresa expeditorului și adresele destinatarilor NU apar niciodată în jurnale, erori sau fișierul de stare (jurnalul rulărilor dintr-un depozit public e public);
  * fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD nu se trimite nimic și nu e eroare (secretele sunt opționale);
  * un mesaj care nu s-a putut trimite NU e marcat ca trimis: următoarea rulare încearcă iar;
  * datele de autentificare nu se trimit niciodată necriptat: portul 465 = SSL de la început, orice alt port = STARTTLS cerut (dacă serverul nu-l oferă, trimiterea eșuează).

Secrete (Gmail: contul trebuie să aibă verificarea în doi pași, iar EMAIL_PASSWORD e o «parolă pentru aplicații» de 16 caractere, NU parola contului):
  EMAIL_TO (una sau mai multe adrese, separate prin virgulă), EMAIL_USER, EMAIL_PASSWORD; opționale: EMAIL_HOST (implicit smtp.gmail.com), EMAIL_PORT (implicit 465), EMAIL_FROM (implicit EMAIL_USER).

Ce nu pot garanta: din mediul în care am scris codul nu ajung la niciun server SMTP real; testele rulează cu un server SMTP fals (obiect injectat) și cu un mic server SMTP local fără criptare
(doar pentru formatul mesajului). Autentificarea, TLS-ul și regulile anti-spam ale furnizorului tău (ex.: mesaje în Spam la prima trimitere) se verifică doar la prima rulare reală:
folosește `--test` (trimite un mesaj de probă) înainte să te bazezi pe alerte.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import smtplib
import ssl
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path

import telegram_alerts as ta

DEFAULT_HOST, DEFAULT_PORT = "smtp.gmail.com", 465
SSL_PORT = 465                        # pe acest port SSL începe de la prima octetă; pe oricare altul se cere STARTTLS
MORNING_BEFORE_H = 10                 # rularea de dinainte de ora 10 UTC trimite mesajul de dimineață
EVENING_FROM_H = 21                   # cea de după ora 21 UTC trimite rezultatele
PREMATCH_SOON_MIN = 90                # «înainte de meci»: meciurile care încep în cel mult atâtea minute (ora din pagină)
PREMATCH_LINEUP_MIN = 300             # …iar cele cu loturile confirmate, în cel mult atâtea
PREMATCH_GRACE_MIN = 5                # un meci care a început acum 5 minute (după ora din pagină) mai intră; peste atât, nu
RANK_TOP, RANK_MIN_P = 8, 0.60
ALL_MATCHES_CAP = 24
MIN_N_TALLY = ta.MIN_N_TALLY
KINDS = ("morning", "prematch", "evening")
ADDR_RE = re.compile(r"^[^@\s<>,;\"']+@[^@\s<>,;\"']+\.[^@\s<>,;\"']+$")
HONEST = ("Șansele sunt estimările modelului, nu garanții. În testul meu cu cote reale din campionate, piața (cotele casei, fără marjă) a fost mai precisă decât modelul: "
          "un pont «calculat» nu înseamnă un avantaj față de casa de pariuri. Nu miza bani pe care nu-ți permiți să-i pierzi; dacă jocul începe să te streseze, oprește-te.")


class EmailError(Exception):
    pass


# ---------------------------------------------------------------------------
# Setări și curățarea secretelor
# ---------------------------------------------------------------------------
def parse_recipients(raw: str | None) -> tuple[list[str], int]:
    """(adrese valide, câte au fost respinse). Separatori: virgulă, punct și virgulă, spațiu."""
    ok, bad = [], 0
    for x in re.split(r"[,;\s]+", (raw or "").strip()):
        if not x:
            continue
        if ADDR_RE.match(x):
            if x.lower() not in {y.lower() for y in ok}:
                ok.append(x)
        else:
            bad += 1
    return ok, bad


def settings_from_env(env) -> dict | None:
    """None dacă lipsește oricare dintre EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD sau nicio adresă de destinatar nu e validă."""
    to, bad = parse_recipients(env.get("EMAIL_TO"))
    user = (env.get("EMAIL_USER") or "").strip()
    pw = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", (env.get("EMAIL_PASSWORD") or "").replace("\u00a0", " ")).strip()      # copiată din pagina Google vine uneori cu spații «tari» sau invizibile
    if not (to and user and pw):
        return None
    try:
        port = int(str(env.get("EMAIL_PORT") or DEFAULT_PORT).strip())
    except ValueError:
        port = DEFAULT_PORT
    return dict(to=to, user=user, password=pw, host=(env.get("EMAIL_HOST") or DEFAULT_HOST).strip() or DEFAULT_HOST, port=port,
                sender=(env.get("EMAIL_FROM") or "").strip() or user, n_bad=bad)


def secrets_of(st: dict | None) -> list[str]:
    if not st:
        return []
    return [x for x in [st.get("password"), st.get("user"), st.get("sender"), *st.get("to", [])] if x]


def scrub(text, secrets) -> str:
    """Înlocuiește cu *** parola, adresa expeditorului și adresele destinatarilor (fără deosebire între litere mari și mici: serverele schimbă uneori scrierea)."""
    s = str(text)
    for x in sorted({y for y in (secrets or []) if y}, key=len, reverse=True):
        s = re.sub(re.escape(x), "***", s, flags=re.I)
    return s


# ---------------------------------------------------------------------------
# Mesajul ca blocuri -> text simplu + HTML
# ---------------------------------------------------------------------------
# blocuri: ("h2", t) ("h3", t) ("p", t) ("note", t) ("warn", t) ("ul", [t]) ("table", [antet], [[celule]]) ("link", etichetă, url)
def _safe_url(u) -> str | None:
    u = str(u or "").strip()
    return u if re.match(r"^https?://[^\s<>\"']+$", u) else None


def render_text(title: str, blocks: list) -> str:
    out = [title, "=" * min(len(title), 70), ""]
    for b in blocks:
        k = b[0]
        if k == "h2":
            out += ["", b[1].upper(), "-" * min(len(b[1]), 70)]
        elif k == "h3":
            out += ["", b[1]]
        elif k in ("p", "note"):
            out += [b[1], ""]
        elif k == "warn":
            out += ["ATENȚIE: " + b[1], ""]
        elif k == "ul":
            out += [f"  • {x}" for x in b[1]] + [""]
        elif k == "table":
            for i, row in enumerate(b[2], 1):
                out.append(f"  {i}. " + " · ".join(str(c) for c in row if str(c) != ""))
            out.append("")
        elif k == "link":
            u = _safe_url(b[2])
            if u:
                out += [f"{b[1]}: {u}", ""]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip() + "\n"


_CSS = ("body,.bg{background:#f3f4f6 !important}" "@media (prefers-color-scheme: dark){body,.bg{background:#111418 !important}"
        ".card{background:#1b2027 !important;color:#e6e8eb !important}.muted{color:#9aa4af !important}.rowline td,.rowline th{border-color:#303843 !important}"
        ".warn{background:#3a2d12 !important;color:#f3d9a4 !important}a{color:#6fb1ff !important}}")


def render_html(title: str, blocks: list, preheader: str = "") -> str:
    e = html.escape
    parts = []
    for b in blocks:
        k = b[0]
        if k == "h2":
            parts.append(f'<h2 style="font-size:17px;margin:26px 0 8px;padding-top:6px;border-top:1px solid #e3e6ea">{e(b[1])}</h2>')
        elif k == "h3":
            parts.append(f'<h3 style="font-size:15px;margin:16px 0 4px">{e(b[1])}</h3>')
        elif k == "p":
            parts.append(f'<p style="margin:6px 0;line-height:1.5">{e(b[1])}</p>')
        elif k == "note":
            parts.append(f'<p class="muted" style="margin:6px 0;line-height:1.45;font-size:12.5px;color:#5b6470">{e(b[1])}</p>')
        elif k == "warn":
            parts.append(f'<p class="warn" style="margin:10px 0;padding:8px 10px;border-radius:6px;background:#fff4e5;color:#6b4300;line-height:1.45">Atenție: {e(b[1])}</p>')
        elif k == "ul":
            parts.append('<ul style="margin:6px 0;padding-left:20px;line-height:1.5">' + "".join(f"<li>{e(x)}</li>" for x in b[1]) + "</ul>")
        elif k == "table":
            head = "".join(f'<th align="left" style="padding:5px 8px 5px 0;border-bottom:1px solid #d5d9de;font-size:12px;color:#5b6470;font-weight:600">{e(h)}</th>' for h in b[1])
            rows = "".join('<tr class="rowline">' + "".join(f'<td valign="top" style="padding:5px 8px 5px 0;border-bottom:1px solid #eceef1">{e(str(c))}</td>' for c in r) + "</tr>" for r in b[2])
            parts.append(f'<div style="overflow-x:auto"><table role="presentation" cellspacing="0" cellpadding="0" style="border-collapse:collapse;width:100%;font-size:13.5px">'
                         f'<tr class="rowline">{head}</tr>{rows}</table></div>')
        elif k == "link":
            u = _safe_url(b[2])
            if u:
                parts.append(f'<p style="margin:14px 0"><a href="{e(u, quote=True)}" style="color:#0b6b50;font-weight:600">{e(b[1])}</a></p>')
    pre = f'<div style="display:none;max-height:0;overflow:hidden;opacity:0">{e(preheader)}</div>' if preheader else ""
    return ('<!doctype html><html lang="ro"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<meta name="color-scheme" content="light dark"><meta name="supported-color-schemes" content="light dark">'
            f"<title>{e(title)}</title><style>{_CSS}</style></head>"
            '<body style="margin:0;background:#f3f4f6;font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#1b1f24">' + pre +
            '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" class="bg" style="background:#f3f4f6"><tr><td align="center" style="padding:16px 8px">'
            '<table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:640px"><tr><td class="card" style="background:#ffffff;color:#1b1f24;border-radius:10px;padding:18px 18px 22px">'
            f'<h1 style="font-size:20px;margin:0 0 6px">{e(title)}</h1>' + "".join(parts) +
            "</td></tr></table></td></tr></table></body></html>")


def _msg(subject: str, title: str, blocks: list, preheader: str = "") -> dict:
    return dict(subject=re.sub(r"\s+", " ", subject).strip(), title=title, blocks=blocks, text=render_text(title, blocks), html=render_html(title, blocks, preheader), preheader=preheader)


# ---------------------------------------------------------------------------
# Conținut
# ---------------------------------------------------------------------------
def _names(m: dict) -> tuple[str, str]:
    if "hn" in m:
        return m["hn"], m["an"]
    return m["h"]["name"], m["a"]["name"]


def _fmt_t(t) -> str:
    return str(t) if t else "—"


def _comp_short(payload: dict) -> dict:
    return ta._short(payload)


def _today_open(payload: dict) -> list[dict]:
    """Meciurile de azi care n-au rezultat în date (și nu sunt «reconstituite»), în ordinea orei."""
    day = payload["meta"]["today"]
    ms = [m for m in payload.get("matches", []) if m.get("date") == day and not m.get("res") and not m.get("asof") and not m.get("missing_result")]
    return sorted(ms, key=lambda m: (m.get("t") or "99:99", m.get("comp", ""), _names(m)[0]))


def _base_label(m: dict) -> str:
    return "cote casă" if m.get("base") == "market" else "model"


def _forward_tiers(payload: dict) -> dict:
    day = payload["meta"]["today"]
    b = (payload.get("bets") or {}).get(day)
    if not b or b.get("mode") == "retro" or not b.get("n_matches"):
        return {}
    tiers = {k: (b.get("tiers") or {}).get(k) for k in ta.TIERS}
    return {k: v for k, v in tiers.items() if v and v.get("mode", "forward") == "forward"}


def _leg_line(l: dict, short: dict, scores: dict | None = None) -> str:
    s = f"{l['t'] + ' ' if l.get('t') else ''}{l['home']} – {l['away']} ({short.get(l['comp'], l['comp'])}): {l['text']} · {ta.pct(l['p'])}"
    if scores is not None:
        sc = scores.get(l["mid"])
        s += (f" — {sc[0]}-{sc[1]} {'✔' if l['hit'] else '✘'}" if sc is not None and l.get("hit") is not None else " — încă nejucat")
    return s


def _tier_blocks(tiers: dict, short: dict, scores: dict | None = None, results: bool = False) -> list:
    blocks = []
    for k in ta.TIERS:
        tr = tiers.get(k)
        if not tr:
            if not results:
                blocks.append(("p", f"{ta.TIER_LABEL[k]}: nicio selecție care să respecte regula azi."))
            continue
        legs = tr["legs"]
        if results:
            status = {True: "ieșit ✔", False: "ratat ✘", None: "în așteptare (nu toate meciurile s-au terminat)"}[tr.get("hit")]
            head = f"{ta.TIER_LABEL[k]} · {ta.pct(tr['p'])} după model · {status}"
        else:
            head = f"{ta.TIER_LABEL[k]} · șansa după model {ta.pct(tr['p'])}" + (f" · cota corectă {ta.odds(tr['fair'])}" if tr.get("fair") else "")
            if len(legs) > 1:
                head += f" · trebuie să iasă toate {len(legs)}"
        blocks += [("h3", head), ("ul", [_leg_line(l, short, scores) for l in legs])]
    return blocks


def _rank_rows(matches: list[dict], short: dict) -> list[list]:
    """Un rând pe meci (pontul principal și cel mai sigur, cu șansele lor), ordonat după cea mai mare șansă (peste RANK_MIN_P), cel mult RANK_TOP meciuri."""
    c = []
    for m in matches:
        hn, an = _names(m)
        pk = {k: (m.get("pick") or {}).get(k) for k in ("main", "safer")}
        pk = {k: v for k, v in pk.items() if v and v.get("text") and v.get("p") is not None}
        if not pk or max(float(v["p"]) for v in pk.values()) < RANK_MIN_P:
            continue
        if len(pk) == 2 and pk["main"]["text"] == pk["safer"]["text"]:
            del pk["safer"]
        cell = lambda v: f"{v['text']} {ta.pct(v['p'])}" if v else ""
        c.append((max(float(v["p"]) for v in pk.values()), m.get("t") or "99:99",
                  [_fmt_t(m.get("t")), f"{hn} – {an} ({short.get(m['comp'], m['comp'])})", cell(pk.get("main")), cell(pk.get("safer")), _base_label(m)]))
    c.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, _, r in c[:RANK_TOP]]


def _stats_of(payload: dict) -> dict:
    s = payload.get("stats")
    return s if isinstance(s, dict) else {}


def _find_hit70(stats: dict, pk: dict):
    ref = ((stats.get("ref") or {}).get("stats") or {}).get(pk.get("stat"))
    if not ref:
        return None
    if pk.get("line") is None:
        it = ref.get("more")
    else:
        it = next((v for k, v in (ref.get("lines") or {}).items() if abs(float(k) - float(pk["line"])) < 1e-9), None)
    return (it or {}).get("hit70")


def _stat_pick_row(pk: dict, stats: dict, short: dict, with_result: bool = False) -> list:
    h70 = _find_hit70(stats, pk)
    nota = f"{pk.get('grade', '')} (test: {ta.pct(h70['hit'])} din {h70['n']})" if h70 else str(pk.get("grade", ""))
    row = [_fmt_t(pk.get("t")), f"{pk['home']} – {pk['away']} ({short.get(pk['comp'], pk['comp'])})", pk["text"], ta.pct(pk["p"]), nota]
    if with_result:
        row.append("ieșit ✔" if pk.get("hit") is True else ("ratat ✘" if pk.get("hit") is False else ("egalitate: anulat" if pk.get("void") else "încă nu are statistici")))
    return row


def _stats_ledger_line(stats: dict) -> str | None:
    lg = stats.get("ledger")
    if not lg or not lg.get("n_done") or lg.get("hit") is None:
        return None
    return (f"Bilanț forward al statisticilor propuse: {lg['n_done']} cu rezultat, ieșit {ta.pct(lg['hit'])} față de {ta.pct(lg['avg_p'])} cât spunea modelul"
            + (" (încă prea puține ca să spună ceva)." if lg["n_done"] < MIN_N_TALLY else "."))


def _stats_blocks(payload: dict, short: dict, picks: list[dict], with_result: bool = False, ledger_line: bool = True) -> list:
    stats = _stats_of(payload)
    if stats.get("error"):
        return [("note", "Statistici de meci (cornere, cartonașe, suturi, faulturi): indisponibile azi.")]
    if not picks:
        return []
    head = ["Ora", "Meci", "Piața", "Șansa", "Nota"] + (["Rezultat"] if with_result else [])
    notes = [str(n) for n in ((stats.get("report") or {}).get("notes") or [])]
    blocks = [("h2", "Statistici de meci propuse")] + [("warn", n) for n in notes] + [("table", head, [_stat_pick_row(pk, stats, short, with_result) for pk in picks]),
              ("note", "Aceste piețe au ieșit mai bine decât media ligii în testul pe date vechi (nota «bun» / «moderat»); «test» = cât a ieșit în acel test când modelul era sigur ≥70% pe piața respectivă. "
                       "Nu am cote pentru ele, deci NU știu dacă bat casa de pariuri; doar campionatele au statistici (nu și cupele europene).")]
    ll = _stats_ledger_line(stats) if ledger_line else None
    if ll:
        blocks.append(("note", ll))
    return blocks


def _stats_picks_of(payload: dict, day: str) -> list[dict]:
    return [p for p in ((_stats_of(payload).get("picks") or {}).get(day) or [])]


def _foot(site_url: str | None) -> list:
    out = [("note", HONEST)]
    if _safe_url(site_url):
        out.append(("link", "Deschide pagina «Tabloul zilei»", site_url))
    out.append(("note", "Nu mai vrei acest e-mail? Șterge secretele EMAIL_* din GitHub (Settings → Secrets) sau din Colab."))
    return out


def morning_email(payload: dict, site_url: str | None = None) -> dict | None:
    """E-mailul de dimineață. None dacă azi n-are meciuri de jucat."""
    day = payload["meta"]["today"]
    ms = _today_open(payload)
    if not ms:
        return None
    short = _comp_short(payload)
    tiers = _forward_tiers(payload)
    counts: dict[str, int] = {}
    for m in ms:
        counts[short.get(m["comp"], m["comp"])] = counts.get(short.get(m["comp"], m["comp"]), 0) + 1
    blocks: list = [("p", f"{len(ms)} meciuri azi: " + ", ".join(f"{k} {v}" for k, v in counts.items()) + ". Orele sunt ca în pagină (Europa / Conference League: ora Europei Centrale, în România cu o oră mai mult).")]
    stale = ta.stale_items(payload, escape=str)
    if stale:
        blocks += [("warn", "datele de sub predicții sunt incomplete: " + "; ".join(stale) + ". Cifrele de azi pentru aceste competiții nu țin cont de ce s-a întâmplat de atunci.")]
    blocks.append(("h2", "Pariurile zilei (reguli fixe)"))
    if tiers:
        blocks += _tier_blocks(tiers, short)
        blocks.append(("note", "Cota corectă = 1 / șansa modelului: la o cotă mai mică la casă, pariul nu are valoare nici după model."))
    else:
        blocks.append(("p", "Azi nu există propuneri de pariuri dinainte de meci (zi fără meciuri sau toate propunerile au fost deja evaluate)."))
    rank = _rank_rows(ms, short)
    if rank:
        blocks += [("h2", "Clasamentul meciurilor de azi (după cea mai mare șansă estimată)"), ("table", ["Ora", "Meci", "Pont principal", "Pont mai sigur", "Baza"], rank),
                   ("note", "«cote casă» = probabilitățile din cotele Bet365 / The Odds API fără marjă (în testul meu au fost mai precise decât modelul); «model» = doar modelul, mai puțin de încredere. "
                            "O șansă mare vine de obicei cu o cotă mică, iar casa o știe deja: clasamentul spune ce e probabil, nu ce se plătește.")]
    picks = [p for p in _stats_picks_of(payload, day) if not p.get("void") and p.get("hit") is None]
    blocks += _stats_blocks(payload, short, picks)
    rows = []
    for m in ms[:ALL_MATCHES_CAP]:
        hn, an = _names(m)
        p = m.get("p") or [None] * 3
        x12 = "1X2 " + "/".join(f"{x * 100:.0f}" for x in p) + "%" if all(x is not None for x in p) else ""
        rows.append([_fmt_t(m.get("t")), f"{hn} – {an} ({short.get(m['comp'], m['comp'])})", x12, f"scor probabil {m['score']}" if m.get("score") else "", _base_label(m)])
    blocks += [("h2", "Toate meciurile de azi"), ("table", ["Ora", "Meci", "1 / X / 2", "Scor", "Baza"], rows)]
    if len(ms) > ALL_MATCHES_CAP:
        blocks.append(("note", f"… și încă {len(ms) - ALL_MATCHES_CAP} meciuri (vezi pagina)."))
    blocks += _foot(site_url)
    n_bets = sum(1 for v in tiers.values() if v)
    subject = f"Tabloul zilei · {ta.day_label(day)}: {len(ms)} meciuri" + (f", {n_bets} pariu propus" if n_bets == 1 else (f", {n_bets} pariuri propuse" if n_bets else ""))
    pre = (f"{len(ms)} meciuri azi" + (f"; safe: {tiers['safe']['legs'][0]['text']} ({ta.pct(tiers['safe']['p'])})" if tiers.get("safe") and tiers["safe"].get("legs") else ""))
    return _msg(subject, f"Tabloul zilei — {ta.day_label(day)}", blocks, pre)


def _minutes(hhmm) -> int | None:
    try:
        h, m = str(hhmm).split(":")[:2]
        return int(h) * 60 + int(m)
    except Exception:
        return None


def _lineup_lines(m: dict, hn: str, an: str) -> list[str]:
    av = m.get("av")
    if not av:
        return []
    out = []
    if av.get("lu"):
        fh, fa = (av.get("h") or {}).get("f"), (av.get("a") or {}).get("f")
        out.append("Loturi de start CONFIRMATE" + (f": {hn} {fh}" if fh else "") + (f", {an} {fa}" if fa else "") + ".")
    else:
        out.append("Loturile de start nu sunt încă anunțate.")
    for side, name in (("h", hn), ("a", an)):
        o = (av.get(side) or {}).get("o") or []
        if o:
            out.append(f"Absenți {name}: " + ", ".join(f"{x[0]} ({x[2] or x[1]})" if len(x) > 2 and (x[2] or x[1]) else str(x[0]) for x in o[:4]) + (f" … +{len(o) - 4}" if len(o) > 4 else ""))
    return out


def _scorer_line(m: dict, hn: str, an: str) -> str | None:
    sc = m.get("scorers") or {}
    parts = []
    for side, name in (("h", hn), ("a", an)):
        top = (sc.get(side) or [])[:2]
        if top:
            parts.append(f"{name}: " + ", ".join(f"{x['n']} {ta.pct(x['p'])}" for x in top))
    return ("Marcatori probabili — " + " · ".join(parts)) if parts else None


def prematch_due(payload: dict, seen: dict | None = None) -> list[dict]:
    """Meciurile de azi pentru e-mailul «înainte de meci»: încep în cel mult PREMATCH_SOON_MIN minute și n-au fost trimise, sau au loturile abia confirmate (cel mult PREMATCH_LINEUP_MIN)."""
    seen = seen or {}
    gen = payload["meta"].get("generated_utc") or ""
    now = _minutes(gen[11:16]) if len(gen) >= 16 else None
    if now is None:
        return []
    out = []
    for m in _today_open(payload):
        k = _minutes(m.get("t"))
        if k is None:
            continue
        d = k - now
        if d < -PREMATCH_GRACE_MIN:
            continue
        lu = bool((m.get("av") or {}).get("lu"))
        if lu and not seen.get(m["id"]) and d <= PREMATCH_LINEUP_MIN:
            out.append(m)
        elif m["id"] not in seen and d <= PREMATCH_SOON_MIN:
            out.append(m)
    return out


def prematch_email(payload: dict, site_url: str | None = None, seen: dict | None = None) -> dict | None:
    """E-mailul «înainte de meci»: întoarce mesajul (cu `ids`: {meci: loturi confirmate?} de reținut în stare) sau None dacă nu e nimic nou."""
    due = prematch_due(payload, seen)
    if not due:
        return None
    day = payload["meta"]["today"]
    short = _comp_short(payload)
    stats = _stats_of(payload)
    by_mid: dict[str, list] = {}
    for pk in _stats_picks_of(payload, day):
        if not pk.get("void") and pk.get("hit") is None:
            by_mid.setdefault(pk["mid"], []).append(pk)
    gen = payload["meta"].get("generated_utc") or ""
    blocks: list = [("p", f"Cifre actualizate la {gen[11:16]} UTC. Orele sunt ca în pagină.")]
    if any(by_mid.get(m["id"]) for m in due):
        blocks += [("warn", str(n)) for n in ((stats.get("report") or {}).get("notes") or [])]
    any_av = False
    for m in due:
        hn, an = _names(m)
        p = m.get("p") or [None] * 3
        blocks.append(("h2", f"{_fmt_t(m.get('t'))} {hn} – {an} ({short.get(m['comp'], m['comp'])})"))
        if all(x is not None for x in p):
            ov = m.get("ov") or {}
            line = f"1 {ta.pct(p[0])} · X {ta.pct(p[1])} · 2 {ta.pct(p[2])}"
            if ov.get("o25") is not None:
                line += f" · peste 2,5 goluri {ta.pct(ov['o25'])}"
            if ov.get("btts") is not None:
                line += f" · ambele marchează {ta.pct(ov['btts'])}"
            if m.get("score"):
                line += f" · scor probabil {m['score']}"
            blocks.append(("p", line + f" · bază: {_base_label(m)}"))
        for pk in ((m.get("pick") or {}).get("main"), (m.get("pick") or {}).get("safer")):
            if pk and pk.get("text") and pk.get("p") is not None:
                blocks.append(("p", ("Pont principal: " if pk is (m.get("pick") or {}).get("main") else "Pont mai sigur: ") + f"{pk['text']} ({ta.pct(pk['p'])})"))
        lu = _lineup_lines(m, hn, an)
        any_av = any_av or bool(m.get("av"))
        if lu:
            blocks.append(("ul", lu))
        sc = _scorer_line(m, hn, an)
        if sc:
            blocks.append(("p", sc))
        sp = by_mid.get(m["id"]) or []
        if sp:
            blocks.append(("table", ["Ora", "Meci", "Piața", "Șansa", "Nota"], [_stat_pick_row(pk, stats, short) for pk in sp]))
    notes = ["Loturile de start NU schimbă procentele 1X2 (testul meu pe 1135 de meciuri n-a arătat câștig), ci doar lista marcatorilor probabili."]
    if not any_av:
        notes.append("Despre loturi / absenți n-am date pentru aceste meciuri (opțional: cheia API_FOOTBALL_KEY; nu toate competițiile sunt acoperite).")
    if any(by_mid.values()):
        notes.append("Statisticile propuse n-au cote la casă: «peste media ligii» nu înseamnă «bate casa».")
    blocks += [("note", " ".join(notes))] + _foot(site_url)
    if len(due) == 1:
        hn, an = _names(due[0])
        subject = f"Înainte de meci · {_fmt_t(due[0].get('t'))} {hn} – {an}"
    else:
        subject = f"Înainte de meci · {len(due)} meciuri, de la {_fmt_t(due[0].get('t'))}"
    msg = _msg(subject, f"Înainte de meci — {ta.day_label(day)}", blocks, f"{len(due)} meciuri în curând")
    msg["ids"] = {m["id"]: bool((m.get("av") or {}).get("lu")) for m in due}
    return msg


def evening_email(payload: dict, site_url: str | None = None) -> dict | None:
    """Rezultatele pariurilor și ale statisticilor propuse azi. None dacă n-a fost nicio propunere de dinainte de meci."""
    day = payload["meta"]["today"]
    b = (payload.get("bets") or {}).get(day) or {}
    tiers = {k: v for k, v in ((b.get("tiers") or {}).items()) if v and v.get("mode", "forward") == "forward" and k in ta.TIERS} if b and b.get("mode") != "retro" else {}
    picks = [p for p in _stats_picks_of(payload, day) if not p.get("void") or p.get("hit") is not None]
    if not tiers and not picks:
        return None
    short, scores = _comp_short(payload), ta._scores(payload)
    blocks: list = []
    if tiers:
        blocks.append(("h2", "Pariurile zilei"))
        blocks += _tier_blocks(tiers, short, scores, results=True)
        t = ta._tally(payload)
        if t:
            blocks.append(("note", t))
    if picks:
        blocks += _stats_blocks(payload, short, picks, with_result=True)
        blocks.append(("note", "Statisticile unui meci apar în datele de bază cu o întârziere de 1–2 zile: cele marcate «încă nu are statistici» se evaluează mai târziu, în pagină."))
    blocks.append(("note", "Un pont «ieșit» nu dovedește nimic, la fel un «ratat»; contează bilanțul pe sute de pariuri, comparat cu ce spunea modelul."))
    if _safe_url(site_url):
        blocks.append(("link", "Deschide pagina «Tabloul zilei»", site_url))
    n_ok = sum(1 for v in tiers.values() if v.get("hit") is True)
    n_done = sum(1 for v in tiers.values() if v.get("hit") is not None)
    return _msg(f"Rezultatele zilei · {ta.day_label(day)}" + (f": {n_ok}/{n_done} pariuri ieșite" if n_done else ""), f"Rezultate — {ta.day_label(day)}", blocks)


def test_email(site_url: str | None = None) -> dict:
    blocks = [("p", "Dacă citești asta, trimiterea de e-mailuri din «Tabloul zilei» funcționează. Mesajele reale (dimineața, înainte de meci, seara) vor avea același expeditor."),
              ("note", "Dacă a ajuns în Spam, marchează-l «Nu e spam», ca următoarele să ajungă în Inbox.")]
    if _safe_url(site_url):
        blocks.append(("link", "Deschide pagina «Tabloul zilei»", site_url))
    return _msg("Tabloul zilei · e-mail de probă", "E-mail de probă", blocks)


# ---------------------------------------------------------------------------
# Trimiterea
# ---------------------------------------------------------------------------
def build_message(st: dict, msg: dict) -> EmailMessage:
    m = EmailMessage()
    m["Subject"] = msg["subject"]
    m["From"] = st["sender"]
    m["To"] = ", ".join(st["to"])
    m["Date"] = formatdate(usegmt=True)
    m["Message-ID"] = make_msgid(domain=(st["sender"].split("@")[-1] or "localhost"))
    m.set_content(msg["text"])
    m.add_alternative(msg["html"], subtype="html")
    return m


def default_smtp(host: str, port: int, timeout: float):
    """Port 465: SSL de la început. Orice alt port: STARTTLS OBLIGATORIU (fără el, parola nu s-ar trimite criptat: eroare)."""
    ctx = ssl.create_default_context()
    if port == SSL_PORT:
        return smtplib.SMTP_SSL(host, port, timeout=timeout, context=ctx)
    s = smtplib.SMTP(host, port, timeout=timeout)
    try:
        s.ehlo()
        if not s.has_extn("starttls"):
            raise smtplib.SMTPNotSupportedError("serverul nu oferă STARTTLS: nu trimit parola necriptat")
        s.starttls(context=ctx)
        s.ehlo()
    except Exception:
        try:
            s.close()
        except Exception:
            pass
        raise
    return s


def send_email(st: dict, msg: dict, smtp_factory=None, timeout: float = 30.0) -> None:
    """Trimite `msg` (dict din `_msg`). Orice eșec = `EmailError` cu textul curățat de secrete."""
    sec = secrets_of(st)
    factory = smtp_factory or default_smtp
    if not (st["user"].isascii() and st["password"].isascii()):
        raise EmailError("EMAIL_USER sau EMAIL_PASSWORD conține caractere non-ASCII (diacritice, spații speciale): copiază din nou parola pentru aplicații, fără alte caractere")
    try:
        em = build_message(st, msg)
        with factory(st["host"], st["port"], timeout) as s:
            s.login(st["user"], st["password"])
            refused = s.send_message(em, from_addr=st["sender"], to_addrs=st["to"])
        if refused:
            raise EmailError(f"serverul a refuzat {len(refused)} din {len(st['to'])} destinatari")
    except EmailError as ex:
        raise EmailError(scrub(ex, sec)[:300]) from None
    except Exception as ex:                                      # rețea, TLS, autentificare, destinatar respins: textul poate conține adrese sau utilizatorul
        raise EmailError(f"{type(ex).__name__}: {scrub(ex, sec)[:300]}") from None


# ---------------------------------------------------------------------------
# Decizie + stare
# ---------------------------------------------------------------------------
def kinds_for(generated_utc: str, only: str | None = None) -> list[str]:
    if only and only != "auto":
        return list(KINDS) if only == "all" else [only]
    hour = int(generated_utc[11:13])
    return ["morning"] if hour < MORNING_BEFORE_H else (["evening"] if hour >= EVENING_FROM_H else ["prematch"])


def load_state(path) -> dict:
    return ta.load_state(path)


def save_state(path, state: dict) -> None:
    ta.save_state(path, state)


def run(payload: dict, state_path, st: dict | None, only: str | None = None, dry_run: bool = False, smtp_factory=None, site_url: str | None = None, log=print) -> dict:
    """Încearcă mesajele potrivite rulării. Întoarce {kinds, sent, skipped: {fel: motiv}, errors: {fel: text}}. Nu ridică excepții pentru trimitere."""
    gen = payload["meta"].get("generated_utc") or (payload["meta"]["today"] + "T12:00Z")
    kinds = kinds_for(gen, only)
    rep = dict(kinds=kinds, sent=[], skipped={}, errors={}, dry_run=dry_run)
    if not dry_run and not st:
        rep["skipped"] = {k: "fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD" for k in kinds}
        log("E-mail: fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD (sau nicio adresă validă): nu trimit nimic.")
        return rep
    sec = secrets_of(st)
    if st and st.get("n_bad"):
        log(f"E-mail: {st['n_bad']} adrese din EMAIL_TO au format invalid și sunt ignorate.")
    state = load_state(state_path)
    day = payload["meta"]["today"]
    for k in kinds:
        seen = None
        if k == "prematch":
            pm = state.get("prematch") or {}
            seen = pm.get("seen", {}) if pm.get("day") == day else {}
            msg = prematch_email(payload, site_url, seen)
        else:
            msg = dict(morning=morning_email, evening=evening_email)[k](payload, site_url)
        if msg is None:
            rep["skipped"][k] = "nimic de trimis"
            continue
        if k != "prematch" and state.get(k) == day and not dry_run:
            rep["skipped"][k] = "deja trimis azi"
            continue
        if dry_run:
            log(f"--- E-mail ({k}), nu se trimite. Subiect: {msg['subject']}\n{msg['text']}---")
            rep["sent"].append(k)
            continue
        try:
            send_email(st, msg, smtp_factory=smtp_factory)
        except EmailError as ex:
            rep["errors"][k] = scrub(ex, sec)
            log(f"E-mail ({k}): NU s-a trimis — {scrub(ex, sec)}")
            continue
        if k == "prematch":
            merged = dict(seen)
            merged.update(msg["ids"])
            state["prematch"] = dict(day=day, seen=merged)
        else:
            state[k] = day
        save_state(state_path, state)
        rep["sent"].append(k)
        log(f"E-mail ({k}): trimis ({len(st['to'])} destinatar{'i' if len(st['to']) != 1 else ''}).")
    return rep


def send_plain(st: dict | None, msg: dict, smtp_factory=None, log=print, what: str = "mesaj") -> bool:
    """Trimite un mesaj fără stare (proba, eșecul rulării). True dacă s-a trimis."""
    if not st:
        log("E-mail: fără EMAIL_TO / EMAIL_USER / EMAIL_PASSWORD: nu trimit nimic.")
        return False
    try:
        send_email(st, msg, smtp_factory=smtp_factory)
        log(f"E-mail ({what}): trimis.")
        return True
    except EmailError as ex:
        log(f"E-mail ({what}): NU s-a trimis — {scrub(ex, secrets_of(st))}")
        return False


def main(argv=None, env=None, smtp_factory=None, log=print) -> int:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--payload", default="state/payload.json", help="datele paginii (build_site.py --payload-json)")
    ap.add_argument("--state", default="state/email_state.json")
    ap.add_argument("--only", default=env.get("EMAIL_ONLY") or "auto", choices=["auto", "morning", "prematch", "evening", "all", "off"], help="implicit: după ora rulării")
    ap.add_argument("--dry-run", action="store_true", help="arată mesajele fără să le trimită și fără să scrie starea (merge și fără secrete)")
    ap.add_argument("--site-url", default=env.get("SITE_URL"), help="adresa paginii (apare ca link în mesaj)")
    ap.add_argument("--test", action="store_true", help="trimite doar un e-mail de probă (verifică secretele și serverul)")
    ap.add_argument("--notify-failure", default=None, metavar="TEXT", help="trimite doar acest mesaj scurt (rularea a eșuat)")
    a = ap.parse_args(argv)
    st = settings_from_env(env)
    if a.test:
        return 0 if send_plain(st, test_email(a.site_url), smtp_factory=smtp_factory, log=log, what="probă") else 1
    if a.notify_failure is not None:
        blocks = [("p", a.notify_failure)]
        send_plain(st, _msg("Tabloul zilei: rularea a eșuat", "Rularea a eșuat", blocks), smtp_factory=smtp_factory, log=log, what="eșec")
        return 0
    if a.only == "off":
        log("E-mail: oprit (--only off).")
        return 0
    p = Path(a.payload)
    if not p.exists():
        log(f"E-mail: nu găsesc {p} (rulează build_site.py cu --payload-json): nu trimit nimic.")
        return 1
    payload = json.loads(p.read_text(encoding="utf-8"))
    rep = run(payload, a.state, st, only=a.only, dry_run=a.dry_run, smtp_factory=smtp_factory, site_url=a.site_url, log=log)
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
