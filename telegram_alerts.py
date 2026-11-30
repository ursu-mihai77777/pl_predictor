"""
telegram_alerts.py -- alerte pe Telegram din datele paginii «Tabloul zilei» (rulează în GitHub Actions după generarea paginii).

Trei feluri de mesaje:
  * DIMINEAȚA: cele 3 pariuri propuse ale zilei (safe / medium / riscant), cu șansa după model și cota corectă; plus o frază de onestitate (nu e garanție);
  * SEARA: ce a ieșit din ele (selecție cu selecție, cu scorul) și bilanțul de la începutul urmăririi «forward» (cu avertisment când sunt prea puține pariuri);
  * AVERTISMENT DE DATE VECHI: competiții care joacă azi sau mâine, dar au datele în urmă; actualizarea automată a europa.csv eșuată; meciuri recente fără rezultat.
    La eșecul întregii rulări trimite doar un mesaj scurt (`--notify-failure`), fiindcă atunci nu există pagină din care să citească.

Reguli:
  * un fel de mesaj se trimite o singură dată pe zi (starea e într-un fișier JSON, `state/telegram_state.json`); avertismentul de date vechi, o dată pe zi pentru același conținut;
  * tokenul nu apare NICIODATĂ în jurnale, erori sau fișiere de stare (orice text de eroare e curățat de el);
  * fără TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID nu se trimite nimic și nu e eroare (secretele sunt opționale);
  * un mesaj care nu s-a putut trimite NU e marcat ca trimis: următoarea rulare încearcă iar.

Ce nu pot garanta: formatul cererii (POST https://api.telegram.org/bot<token>/sendMessage cu chat_id, text, parse_mode=HTML, link_preview_options) e cel din
documentația oficială Telegram, dar din mediul în care am scris codul nu pot ajunge la api.telegram.org: testele folosesc un răspuns HTTP fals. Prima rulare reală
(cu `--dry-run`, apoi fără) este testul adevărat.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import time
from datetime import date, timedelta
from pathlib import Path

API_URL = "https://api.telegram.org/bot{token}/sendMessage"
MAX_LEN = 4000                       # limita Telegram e 4096 de caractere (după procesarea formatării); las rezervă
MORNING_BEFORE_H = 10                # rularea de dinainte de ora 10 UTC trimite mesajul de dimineață
EVENING_FROM_H = 21                  # cea de după ora 21 UTC trimite rezultatele
MIN_N_TALLY = 30                     # sub atâtea pariuri cu rezultat, bilanțul nu spune nimic
MON = ["ian", "feb", "mar", "apr", "mai", "iun", "iul", "aug", "sep", "oct", "nov", "dec"]
TIER_LABEL = {"safe": "SAFE", "medium": "MEDIUM", "risky": "RISCANT"}
TIERS = ("safe", "medium", "risky")


class TelegramError(Exception):
    pass


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x), quote=False)


def pct(p: float) -> str:
    v = p * 100
    if v == 0:
        return "0%"
    return (f"{v:.1f}" if v < 10 else f"{v:.0f}").replace(".", ",") + "%"


def odds(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def day_label(day: str) -> str:
    y, m, d = (int(x) for x in day.split("-"))
    return f"{d} {MON[m - 1]} {y}"


def _short(payload: dict) -> dict:
    return {c["key"]: c["short"] for c in payload.get("meta", {}).get("competitions", [])}


def _scores(payload: dict) -> dict:
    return {m["id"]: (m["res"]["hg"], m["res"]["ag"]) for m in payload.get("matches", []) if m.get("res")}


def _leg(l: dict, short: dict, scores: dict | None = None) -> str:
    when = f"{l['t']} " if l.get("t") else ""
    s = f"• {esc(when)}{esc(l['home'])} – {esc(l['away'])} ({esc(short.get(l['comp'], l['comp']))}): <b>{esc(l['text'])}</b> · {pct(l['p'])}"
    if scores is not None:
        sc = scores.get(l["mid"])
        if sc is not None and l.get("hit") is not None:
            s += f" — {sc[0]}-{sc[1]} {'✔' if l['hit'] else '✘'}"
        else:
            s += " — încă nejucat"
    return s


def _foot(site_url: str | None) -> str:
    lines = ["Șansele sunt ale modelului, nu garanții. În testul cu cote reale din campionate, piața (cotele casei, fără marjă) a fost mai precisă decât modelul: "
             "nu miza bani pe care nu-ți permiți să-i pierzi."]
    if site_url:
        lines.append(f'<a href="{html.escape(site_url, quote=True)}">Deschide pagina</a>')
    return "\n".join(lines)


def morning_message(payload: dict, site_url: str | None = None) -> str | None:
    """Cele 3 propuneri ale zilei de azi, sau None dacă azi n-are nicio propunere de dinainte de meci (zi fără meciuri sau toate jucate)."""
    day = payload["meta"]["today"]
    b = (payload.get("bets") or {}).get(day)
    if not b or b.get("mode") == "retro" or not b.get("n_matches"):
        return None
    tiers = {k: (b.get("tiers") or {}).get(k) for k in TIERS}
    tiers = {k: v for k, v in tiers.items() if v and v.get("mode", "forward") == "forward"}
    short = _short(payload)
    out = [f"<b>Tabloul zilei — {day_label(day)}</b>", "Cele 3 pariuri propuse de model (reguli fixe):", ""]
    for k in TIERS:
        tr = tiers.get(k)
        if k not in tiers or not tr:
            out.append(f"<b>{TIER_LABEL[k]}</b>: nicio selecție care să respecte regula azi.")
            continue
        legs = tr["legs"]
        head = f"<b>{TIER_LABEL[k]}</b> · șansa după model {pct(tr['p'])}" + (f" (cota corectă {odds(tr['fair'])})" if tr.get("fair") else "")
        if len(legs) > 1:
            head += f" · trebuie să iasă toate {len(legs)}"
        out.append(head)
        out.extend(_leg(l, short) for l in legs)
    out += ["", "Orele sunt ca în pagină (Europa / Conference League: ora Europei Centrale, în România cu o oră mai mult).", _foot(site_url)]
    return "\n".join(out)


def _tally(payload: dict) -> str | None:
    fw = (((payload.get("history") or {}).get("bets") or {}).get("forward") or {}).get("tiers") or {}
    parts, small = [], False
    for k in TIERS:
        st = fw.get(k)
        if not st:
            continue
        hits = int(round(st["hit"] * st["n"]))
        parts.append(f"{TIER_LABEL[k].lower()} {hits}/{st['n']} ({pct(st['hit'])}; modelul spunea în medie {pct(st['avg_p'])})")
        small = small or st["n"] < MIN_N_TALLY
    if not parts:
        return None
    return "Bilanț de la începutul urmăririi (propuneri făcute înainte de meci): " + ", ".join(parts) + "." + (
        " Sunt încă prea puține pariuri ca bilanțul să spună ceva." if small else "")


def evening_message(payload: dict, site_url: str | None = None) -> str | None:
    """Rezultatele propunerilor de azi (selecție cu selecție) + bilanțul. None dacă azi n-au fost propuneri forward."""
    day = payload["meta"]["today"]
    b = (payload.get("bets") or {}).get(day)
    if not b:
        return None
    tiers = {k: (b.get("tiers") or {}).get(k) for k in TIERS}
    tiers = {k: v for k, v in tiers.items() if v and v.get("mode", "forward") == "forward"}
    if not tiers:
        return None
    short, scores = _short(payload), _scores(payload)
    out = [f"<b>Rezultate — {day_label(day)}</b>", ""]
    for k in TIERS:
        tr = tiers.get(k)
        if not tr:
            continue
        status = {True: "ieșit ✔", False: "ratat ✘", None: "în așteptare (nu toate meciurile s-au terminat)"}[tr.get("hit")]
        out.append(f"<b>{TIER_LABEL[k]}</b> ({pct(tr['p'])} după model): {status}")
        out.extend(_leg(l, short, scores) for l in tr["legs"])
    t = _tally(payload)
    if t:
        out += ["", esc(t)]
    out += ["", "Un pariu «ieșit» nu dovedește nimic, la fel un «ratat»; contează bilanțul pe sute de pariuri, comparat cu ce spunea modelul."]
    if site_url:
        out.append(f'<a href="{html.escape(site_url, quote=True)}">Deschide pagina</a>')
    return "\n".join(out)


def stale_items(payload: dict, escape=esc) -> list[str]:
    """Ce nu e în regulă cu datele de sub predicții (competiții care joacă azi / mâine cu date în urmă, actualizarea europa.csv eșuată, meciuri recente fără rezultat).
    `escape`: cum se scapă textele (HTML pentru Telegram; `str` pentru e-mail, care își scapă singur textul)."""
    m = payload["meta"]
    today = m["today"]
    tomorrow = (date.fromisoformat(today) + timedelta(days=1)).isoformat()
    playing = {x["comp"] for x in payload.get("matches", []) if x.get("date") in (today, tomorrow) and not x.get("res")}
    labels = {c["key"]: c["label"] for c in m.get("competitions", [])}
    items = []
    for f in m.get("freshness", []):
        if f["comp"] in playing and f["level"] != "ok":
            items.append(f"{escape(labels.get(f['comp'], f['comp']))}: " + (f"ultimul rezultat din date e de pe {day_label(f['last'])} ({f['days']} zile în urmă)" if f.get("last") else "niciun rezultat în date"))
    ef = m.get("euro_fetch")
    if ef and ef.get("ok") is False:
        items.append("actualizarea automată a europa.csv (ESPN) a eșuat: meciurile și scorurile Europa / Conference League pot lipsi sau fi vechi")
    if m.get("n_missing_result"):
        items.append(f"{m['n_missing_result']} meciuri din ultimele zile n-au rezultat în date")
    return items


def stale_message(payload: dict, site_url: str | None = None) -> str | None:
    """Avertisment când datele de sub predicții sunt vechi pentru competiții care joacă azi / mâine, când actualizarea europa.csv a eșuat sau când
    meciuri recente n-au rezultat în date. None dacă nu e nimic de spus."""
    m = payload["meta"]
    today = m["today"]
    items = stale_items(payload)
    if not items:
        return None
    out = [f"<b>Atenție: date vechi — {day_label(today)}</b>", "Predicțiile pornesc de la date incomplete:"] + [f"• {i}" for i in items]
    out.append("Cifrele de azi pentru aceste competiții nu țin cont de ce s-a întâmplat de atunci.")
    if site_url:
        out.append(f'<a href="{html.escape(site_url, quote=True)}">Deschide pagina</a>')
    return "\n".join(out)


def chunk(text: str, limit: int = MAX_LEN) -> list[str]:
    """Împarte pe linii (mesaje mai lungi decât limita Telegram)."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for line in text.split("\n"):
        while len(line) > limit:                        # o linie singură peste limită: tăiată (nu ar trebui să se întâmple)
            if cur:
                parts.append(cur); cur = ""
            parts.append(line[:limit]); line = line[limit:]
        if len(cur) + len(line) + 1 > limit and cur:
            parts.append(cur); cur = line
        else:
            cur = line if not cur else cur + "\n" + line
    if cur:
        parts.append(cur)
    return parts


# ---------------------------------------------------------------------------
# Trimiterea
# ---------------------------------------------------------------------------
def scrub(text, token: str | None) -> str:
    s = str(text)
    return s.replace(token, "***") if token else s


def send(token: str, chat_id: str, text: str, post=None, sleep=time.sleep, timeout: float = 20.0) -> list[int]:
    """Trimite `text` (HTML). Întoarce id-urile mesajelor. Eroare = `TelegramError` cu textul curățat de token. La 429 reîncearcă o singură dată (cel mult 5 s)."""
    if post is None:
        import requests
        post = requests.post
    ids = []
    for part in chunk(text):
        body = dict(chat_id=chat_id, text=part, parse_mode="HTML", link_preview_options=dict(is_disabled=True))
        for attempt in (0, 1):
            try:
                r = post(API_URL.format(token=token), json=body, timeout=timeout)
                js = r.json()
            except Exception as ex:                                              # rețea căzută, răspuns care nu e JSON: mesajul de eroare poate conține adresa cu tokenul
                raise TelegramError(f"{type(ex).__name__}: {scrub(ex, token)[:200]}") from None
            if js.get("ok"):
                ids.append(int((js.get("result") or {}).get("message_id", 0)))
                break
            retry = (js.get("parameters") or {}).get("retry_after")
            if js.get("error_code") == 429 and attempt == 0 and retry is not None and float(retry) <= 5:
                sleep(float(retry))
                continue
            raise TelegramError(f"Telegram a refuzat mesajul ({js.get('error_code')}): {scrub(js.get('description', '?'), token)[:200]}")
    return ids


# ---------------------------------------------------------------------------
# Decizie + stare
# ---------------------------------------------------------------------------
def kinds_for(generated_utc: str, only: str | None = None) -> list[str]:
    """Ce feluri de mesaje se încearcă la această rulare. `only` = `morning` / `evening` / `stale` / `all` (forțat); implicit după ora UTC a rulării."""
    if only and only != "auto":
        return {"all": ["stale", "morning", "evening"]}.get(only, [only])
    hour = int(generated_utc[11:13])
    return ["stale"] + (["morning"] if hour < MORNING_BEFORE_H else []) + (["evening"] if hour >= EVENING_FROM_H else [])


def load_state(path) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_state(path, state: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(p)


def run(payload: dict, state_path, token: str | None, chat_id: str | None, only: str | None = None, dry_run: bool = False, post=None,
        site_url: str | None = None, log=print, sleep=time.sleep) -> dict:
    """Încearcă mesajele potrivite rulării. Întoarce {sent, skipped: {fel: motiv}, errors: {fel: text}, kinds}. Nu ridică excepții pentru trimitere."""
    gen = payload["meta"].get("generated_utc") or (payload["meta"]["today"] + "T12:00Z")
    kinds = kinds_for(gen, only)
    rep = dict(kinds=kinds, sent=[], skipped={}, errors={}, dry_run=dry_run)
    if not dry_run and not (token and chat_id):
        rep["skipped"] = {k: "fără TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID" for k in kinds}
        log("Telegram: fără TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID: nu trimit nimic.")
        return rep
    state = load_state(state_path)
    day = payload["meta"]["today"]
    build = dict(morning=morning_message, evening=evening_message, stale=stale_message)
    for k in kinds:
        text = build[k](payload, site_url)
        if text is None:
            rep["skipped"][k] = "nimic de trimis"
            continue
        key = day if k != "stale" else f"{day}|{hashlib.md5(text.encode('utf-8')).hexdigest()[:8]}"
        if state.get(k) == key and not dry_run:
            rep["skipped"][k] = "deja trimis azi"
            continue
        if dry_run:
            log(f"--- Telegram ({k}), nu se trimite:\n{text}\n---")
            rep["sent"].append(k)
            continue
        try:
            send(token, chat_id, text, post=post, sleep=sleep)
        except TelegramError as ex:
            rep["errors"][k] = scrub(ex, token)
            log(f"Telegram ({k}): NU s-a trimis — {scrub(ex, token)}")
            continue
        state[k] = key
        save_state(state_path, state)
        rep["sent"].append(k)
        log(f"Telegram ({k}): trimis.")
    return rep


def notify_failure(token: str | None, chat_id: str | None, text: str, post=None, log=print) -> bool:
    """Mesaj scurt când rularea întreagă a eșuat (fără pagină, fără stare). True dacă s-a trimis."""
    if not (token and chat_id):
        log("Telegram: fără TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID: nu trimit nimic.")
        return False
    try:
        send(token, chat_id, esc(text), post=post)
        return True
    except TelegramError as ex:
        log(f"Telegram: NU s-a trimis — {scrub(ex, token)}")
        return False


def main(argv=None, env=None, post=None, log=print) -> int:
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--payload", default="state/payload.json", help="datele paginii (build_site.py --payload-json)")
    ap.add_argument("--state", default="state/telegram_state.json")
    ap.add_argument("--only", default=env.get("TELEGRAM_ONLY") or "auto", choices=["auto", "morning", "evening", "stale", "all", "off"], help="implicit: după ora rulării")
    ap.add_argument("--dry-run", action="store_true", help="arată mesajele fără să le trimită și fără să scrie starea")
    ap.add_argument("--site-url", default=env.get("SITE_URL"), help="adresa paginii (apare ca link în mesaj)")
    ap.add_argument("--notify-failure", default=None, metavar="TEXT", help="trimite doar acest mesaj scurt (rularea a eșuat)")
    a = ap.parse_args(argv)
    token, chat_id = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if a.notify_failure is not None:
        notify_failure(token, chat_id, a.notify_failure, post=post, log=log)
        return 0
    if a.only == "off":
        log("Telegram: oprit (--only off).")
        return 0
    p = Path(a.payload)
    if not p.exists():
        log(f"Telegram: nu găsesc {p} (rulează build_site.py cu --payload-json): nu trimit nimic.")
        return 1
    payload = json.loads(p.read_text(encoding="utf-8"))
    rep = run(payload, a.state, token, chat_id, only=a.only, dry_run=a.dry_run, post=post, site_url=a.site_url, log=log)
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
