"""
team_mapping.py
================
Reconcilierea numelor de echipe între surse — acum pentru "top 5 ligi"
(Premier League, La Liga, Serie A, Bundesliga, Ligue 1), nu doar Premier
League.

Notă onestă, foarte importantă pentru cele 4 ligi noi: tabelul de mai jos
(`_CANONICAL_TEAMS`) e construit din cunoștințe generale despre cum arată de
obicei numele echipelor la fiecare sursă (football-data.co.uk are abrevieri
proprii, ex. "Ath Madrid"; soccerdata/Understat și football-data.org tind să
folosească nume mai complete) — NU dintr-o verificare live împotriva
răspunsurilor reale ale API-urilor, ca la Premier League (acolo tabelul a
fost corectat de mai multe ori, live, pe baza erorilor tale reale din
Colab). E foarte probabil să lipsească o echipă nou-promovată sau ca vreo
abreviere să nu fie exact cea folosită azi de o sursă.

De-aia mai jos există DOUĂ plase de siguranță suplimentare față de Premier
League:
  1. `_normalize_name` — elimină diacritice și cuvinte generice ("FC", "AC",
     "1899" etc.) înainte de fuzzy match, ca variații minore de formatare
     să nu conteze ca nepotrivire.
  2. `verify_team_coverage()` — rulează-l O DATĂ per ligă/sursă nouă (vezi
     docstring-ul ei) cu numele BRUTE chiar întoarse de sursă, ca să vezi
     imediat ce s-a potrivit exact, ce doar prin fuzzy (verifică manual) și
     ce n-a fost recunoscut deloc — apoi trimite-mi lista, exact cum ai
     făcut și pentru Premier League, și extind `_CANONICAL_TEAMS`.

Fiecare echipă are acum și o cheie "league" (codul din config.LEAGUES, ex.
"PD" pentru La Liga) — folosită ca să SCOPĂM fuzzy-match-ul la o singură
ligă când o cunoaștem (`to_canonical(..., league=...)`), ca să nu se
potrivească din greșeală o echipă spaniolă cu una italiană doar pentru că
numele seamănă vag. Codul vechi care nu dă `league=` (sau tabelele vechi,
doar Premier League) continuă să funcționeze identic — `league` e opțional.
"""

from __future__ import annotations
import difflib
import logging
import re
import unicodedata
from typing import Iterable, Optional

logger = logging.getLogger("pl_predictor.team_mapping")

# ---------------------------------------------------------------------------
# 1. Tabelul canonic — un rând per echipă, câte un nume per sursă + liga ei
# ---------------------------------------------------------------------------
_CANONICAL_TEAMS: dict[str, dict[str, str]] = {
    # ============================== PREMIER LEAGUE (PL) — neschimbat ==============================
    "arsenal":            {"league": "PL", "fd_couk": "Arsenal",          "soccerdata": "Arsenal",              "api_football": "Arsenal",              "football_data_org": "Arsenal FC"},
    "aston_villa":        {"league": "PL", "fd_couk": "Aston Villa",       "soccerdata": "Aston Villa",           "api_football": "Aston Villa",          "football_data_org": "Aston Villa FC"},
    "bournemouth":        {"league": "PL", "fd_couk": "Bournemouth",       "soccerdata": "Bournemouth",           "api_football": "Bournemouth",          "football_data_org": "AFC Bournemouth"},
    "brentford":          {"league": "PL", "fd_couk": "Brentford",         "soccerdata": "Brentford",             "api_football": "Brentford",            "football_data_org": "Brentford FC"},
    "brighton":           {"league": "PL", "fd_couk": "Brighton",          "soccerdata": "Brighton",              "api_football": "Brighton",             "football_data_org": "Brighton & Hove Albion FC"},
    "burnley":            {"league": "PL", "fd_couk": "Burnley",           "soccerdata": "Burnley",               "api_football": "Burnley",              "football_data_org": "Burnley FC"},
    "chelsea":            {"league": "PL", "fd_couk": "Chelsea",           "soccerdata": "Chelsea",               "api_football": "Chelsea",              "football_data_org": "Chelsea FC"},
    "crystal_palace":     {"league": "PL", "fd_couk": "Crystal Palace",    "soccerdata": "Crystal Palace",        "api_football": "Crystal Palace",       "football_data_org": "Crystal Palace FC"},
    "everton":            {"league": "PL", "fd_couk": "Everton",           "soccerdata": "Everton",               "api_football": "Everton",              "football_data_org": "Everton FC"},
    "fulham":             {"league": "PL", "fd_couk": "Fulham",            "soccerdata": "Fulham",                "api_football": "Fulham",               "football_data_org": "Fulham FC"},
    "leeds":              {"league": "PL", "fd_couk": "Leeds",             "soccerdata": "Leeds United",          "api_football": "Leeds",                "football_data_org": "Leeds United FC"},
    "liverpool":          {"league": "PL", "fd_couk": "Liverpool",         "soccerdata": "Liverpool",             "api_football": "Liverpool",            "football_data_org": "Liverpool FC"},
    "man_city":           {"league": "PL", "fd_couk": "Man City",          "soccerdata": "Manchester City",       "api_football": "Manchester City",      "football_data_org": "Manchester City FC"},
    "man_united":         {"league": "PL", "fd_couk": "Man United",        "soccerdata": "Manchester Utd",        "api_football": "Manchester United",    "football_data_org": "Manchester United FC"},
    "newcastle":          {"league": "PL", "fd_couk": "Newcastle",         "soccerdata": "Newcastle Utd",         "api_football": "Newcastle",            "football_data_org": "Newcastle United FC"},
    "nottm_forest":       {"league": "PL", "fd_couk": "Nott'm Forest",     "soccerdata": "Nottingham Forest",     "api_football": "Nottingham Forest",    "football_data_org": "Nottingham Forest FC"},
    "sunderland":         {"league": "PL", "fd_couk": "Sunderland",        "soccerdata": "Sunderland",            "api_football": "Sunderland",           "football_data_org": "Sunderland AFC"},
    "tottenham":          {"league": "PL", "fd_couk": "Tottenham",         "soccerdata": "Tottenham",             "api_football": "Tottenham",            "football_data_org": "Tottenham Hotspur FC"},
    "west_ham":           {"league": "PL", "fd_couk": "West Ham",          "soccerdata": "West Ham",              "api_football": "West Ham",             "football_data_org": "West Ham United FC"},
    "wolves":             {"league": "PL", "fd_couk": "Wolves",            "soccerdata": "Wolverhampton Wanderers", "api_football": "Wolves",             "football_data_org": "Wolverhampton Wanderers FC"},
    "coventry":           {"league": "PL", "fd_couk": "Coventry",          "soccerdata": "Coventry City",         "api_football": "Coventry City",        "football_data_org": "Coventry City FC"},
    "ipswich":            {"league": "PL", "fd_couk": "Ipswich",           "soccerdata": "Ipswich Town",          "api_football": "Ipswich",              "football_data_org": "Ipswich Town FC"},
    "hull":               {"league": "PL", "fd_couk": "Hull",              "soccerdata": "Hull City",             "api_football": "Hull City",            "football_data_org": "Hull City AFC"},
    "leicester":          {"league": "PL", "fd_couk": "Leicester",         "soccerdata": "Leicester City",        "api_football": "Leicester",            "football_data_org": "Leicester City FC"},
    "southampton":        {"league": "PL", "fd_couk": "Southampton",       "soccerdata": "Southampton",           "api_football": "Southampton",          "football_data_org": "Southampton FC"},
    "west_brom":          {"league": "PL", "fd_couk": "West Brom",         "soccerdata": "West Bromwich Albion",  "api_football": "West Brom",            "football_data_org": "West Bromwich Albion FC"},
    "norwich":            {"league": "PL", "fd_couk": "Norwich",           "soccerdata": "Norwich City",          "api_football": "Norwich",              "football_data_org": "Norwich City FC"},
    "watford":            {"league": "PL", "fd_couk": "Watford",           "soccerdata": "Watford",               "api_football": "Watford",              "football_data_org": "Watford FC"},
    "sheffield_united":   {"league": "PL", "fd_couk": "Sheffield United",  "soccerdata": "Sheffield Utd",         "api_football": "Sheffield Utd",        "football_data_org": "Sheffield United FC"},
    "luton":              {"league": "PL", "fd_couk": "Luton",             "soccerdata": "Luton Town",            "api_football": "Luton",                "football_data_org": "Luton Town FC"},
    "middlesbrough":      {"league": "PL", "fd_couk": "Middlesbrough",     "soccerdata": "Middlesbrough",         "api_football": "Middlesbrough",        "football_data_org": "Middlesbrough FC"},

    # ============================== LA LIGA (PD) ==============================
    "real_madrid":        {"league": "PD", "fd_couk": "Real Madrid",  "soccerdata": "Real Madrid",       "api_football": "Real Madrid",       "football_data_org": "Real Madrid CF"},
    "barcelona":          {"league": "PD", "fd_couk": "Barcelona",    "soccerdata": "Barcelona",         "api_football": "Barcelona",         "football_data_org": "FC Barcelona"},
    "atletico_madrid":    {"league": "PD", "fd_couk": "Ath Madrid",   "soccerdata": "Atletico Madrid",   "api_football": "Atletico Madrid",   "football_data_org": "Club Atlético de Madrid"},
    "athletic_bilbao":    {"league": "PD", "fd_couk": "Ath Bilbao",   "soccerdata": "Athletic Club",     "api_football": "Athletic Club",     "football_data_org": "Athletic Club"},
    "real_sociedad":      {"league": "PD", "fd_couk": "Sociedad",     "soccerdata": "Real Sociedad",     "api_football": "Real Sociedad",     "football_data_org": "Real Sociedad de Fútbol"},
    "real_betis":         {"league": "PD", "fd_couk": "Betis",        "soccerdata": "Real Betis",        "api_football": "Real Betis",        "football_data_org": "Real Betis Balompié"},
    "villarreal":         {"league": "PD", "fd_couk": "Villarreal",   "soccerdata": "Villarreal",        "api_football": "Villarreal",        "football_data_org": "Villarreal CF"},
    "valencia":           {"league": "PD", "fd_couk": "Valencia",     "soccerdata": "Valencia",          "api_football": "Valencia",          "football_data_org": "Valencia CF"},
    "sevilla":            {"league": "PD", "fd_couk": "Sevilla",      "soccerdata": "Sevilla",           "api_football": "Sevilla",           "football_data_org": "Sevilla FC"},
    "celta_vigo":         {"league": "PD", "fd_couk": "Celta",        "soccerdata": "Celta Vigo",        "api_football": "Celta Vigo",        "football_data_org": "RC Celta de Vigo"},
    "espanyol":           {"league": "PD", "fd_couk": "Espanol",      "soccerdata": "Espanyol",          "api_football": "Espanyol",          "football_data_org": "RCD Espanyol de Barcelona"},
    "getafe":             {"league": "PD", "fd_couk": "Getafe",       "soccerdata": "Getafe",            "api_football": "Getafe",            "football_data_org": "Getafe CF"},
    "osasuna":            {"league": "PD", "fd_couk": "Osasuna",      "soccerdata": "Osasuna",           "api_football": "Osasuna",           "football_data_org": "CA Osasuna"},
    "mallorca":           {"league": "PD", "fd_couk": "Mallorca",     "soccerdata": "Mallorca",          "api_football": "Mallorca",          "football_data_org": "RCD Mallorca"},
    "girona":             {"league": "PD", "fd_couk": "Girona",       "soccerdata": "Girona",            "api_football": "Girona",            "football_data_org": "Girona FC"},
    "rayo_vallecano":     {"league": "PD", "fd_couk": "Vallecano",    "soccerdata": "Rayo Vallecano",    "api_football": "Rayo Vallecano",    "football_data_org": "Rayo Vallecano de Madrid"},
    "las_palmas":         {"league": "PD", "fd_couk": "Las Palmas",   "soccerdata": "Las Palmas",        "api_football": "Las Palmas",        "football_data_org": "UD Las Palmas"},
    "alaves":             {"league": "PD", "fd_couk": "Alaves",       "soccerdata": "Deportivo Alaves",  "api_football": "Alaves",            "football_data_org": "Deportivo Alavés"},
    "leganes":            {"league": "PD", "fd_couk": "Leganes",      "soccerdata": "Leganes",           "api_football": "Leganes",           "football_data_org": "CD Leganés"},
    "valladolid":         {"league": "PD", "fd_couk": "Valladolid",   "soccerdata": "Real Valladolid",   "api_football": "Valladolid",        "football_data_org": "Real Valladolid CF"},
    "cadiz":              {"league": "PD", "fd_couk": "Cadiz",        "soccerdata": "Cadiz",             "api_football": "Cadiz",             "football_data_org": "Cádiz CF"},
    "granada":            {"league": "PD", "fd_couk": "Granada",      "soccerdata": "Granada",           "api_football": "Granada",           "football_data_org": "Granada CF"},
    "almeria":            {"league": "PD", "fd_couk": "Almeria",      "soccerdata": "Almeria",           "api_football": "Almeria",           "football_data_org": "UD Almería"},
    "levante":            {"league": "PD", "fd_couk": "Levante",      "soccerdata": "Levante",           "api_football": "Levante",           "football_data_org": "Levante UD"},
    "elche":              {"league": "PD", "fd_couk": "Elche",        "soccerdata": "Elche",             "api_football": "Elche",             "football_data_org": "Elche CF"},
    "real_oviedo":        {"league": "PD", "fd_couk": "Oviedo",       "soccerdata": "Real Oviedo",       "api_football": "Real Oviedo",       "football_data_org": "Real Oviedo CF"},
    "eibar":              {"league": "PD", "fd_couk": "Eibar",        "soccerdata": "Eibar",             "api_football": "Eibar",             "football_data_org": "SD Eibar"},
    "huesca":             {"league": "PD", "fd_couk": "Huesca",       "soccerdata": "Huesca",            "api_football": "Huesca",            "football_data_org": "SD Huesca"},

    # ============================== SERIE A (SA) ==============================
    "juventus":           {"league": "SA", "fd_couk": "Juventus",    "soccerdata": "Juventus",    "api_football": "Juventus",     "football_data_org": "Juventus FC"},
    "inter":              {"league": "SA", "fd_couk": "Inter",       "soccerdata": "Inter",       "api_football": "Inter",        "football_data_org": "FC Internazionale Milano"},
    "ac_milan":           {"league": "SA", "fd_couk": "Milan",       "soccerdata": "Milan",       "api_football": "AC Milan",     "football_data_org": "AC Milan"},
    "napoli":             {"league": "SA", "fd_couk": "Napoli",      "soccerdata": "Napoli",      "api_football": "Napoli",       "football_data_org": "SSC Napoli"},
    "roma":               {"league": "SA", "fd_couk": "Roma",        "soccerdata": "Roma",        "api_football": "Roma",         "football_data_org": "AS Roma"},
    "lazio":              {"league": "SA", "fd_couk": "Lazio",       "soccerdata": "Lazio",       "api_football": "Lazio",        "football_data_org": "SS Lazio"},
    "atalanta":           {"league": "SA", "fd_couk": "Atalanta",    "soccerdata": "Atalanta",    "api_football": "Atalanta",     "football_data_org": "Atalanta BC"},
    "fiorentina":         {"league": "SA", "fd_couk": "Fiorentina",  "soccerdata": "Fiorentina",  "api_football": "Fiorentina",   "football_data_org": "ACF Fiorentina"},
    "bologna":            {"league": "SA", "fd_couk": "Bologna",     "soccerdata": "Bologna",     "api_football": "Bologna",      "football_data_org": "Bologna FC 1909"},
    "torino":             {"league": "SA", "fd_couk": "Torino",      "soccerdata": "Torino",      "api_football": "Torino",       "football_data_org": "Torino FC"},
    "udinese":            {"league": "SA", "fd_couk": "Udinese",     "soccerdata": "Udinese",     "api_football": "Udinese",      "football_data_org": "Udinese Calcio"},
    "sassuolo":           {"league": "SA", "fd_couk": "Sassuolo",    "soccerdata": "Sassuolo",    "api_football": "Sassuolo",     "football_data_org": "US Sassuolo Calcio"},
    "genoa":              {"league": "SA", "fd_couk": "Genoa",       "soccerdata": "Genoa",       "api_football": "Genoa",        "football_data_org": "Genoa CFC"},
    "cagliari":           {"league": "SA", "fd_couk": "Cagliari",    "soccerdata": "Cagliari",    "api_football": "Cagliari",     "football_data_org": "Cagliari Calcio"},
    "empoli":             {"league": "SA", "fd_couk": "Empoli",      "soccerdata": "Empoli",      "api_football": "Empoli",       "football_data_org": "FC Empoli"},
    "lecce":              {"league": "SA", "fd_couk": "Lecce",       "soccerdata": "Lecce",       "api_football": "Lecce",        "football_data_org": "US Lecce"},
    "verona":             {"league": "SA", "fd_couk": "Verona",      "soccerdata": "Hellas Verona", "api_football": "Verona",     "football_data_org": "Hellas Verona FC"},
    "parma":              {"league": "SA", "fd_couk": "Parma",       "soccerdata": "Parma",       "api_football": "Parma",        "football_data_org": "Parma Calcio 1913"},
    "venezia":            {"league": "SA", "fd_couk": "Venezia",     "soccerdata": "Venezia",     "api_football": "Venezia",      "football_data_org": "Venezia FC"},
    "monza":              {"league": "SA", "fd_couk": "Monza",       "soccerdata": "Monza",       "api_football": "Monza",        "football_data_org": "AC Monza"},
    "como":               {"league": "SA", "fd_couk": "Como",        "soccerdata": "Como",        "api_football": "Como",         "football_data_org": "Como 1907"},
    "cremonese":          {"league": "SA", "fd_couk": "Cremonese",   "soccerdata": "Cremonese",   "api_football": "Cremonese",    "football_data_org": "US Cremonese"},
    "pisa":               {"league": "SA", "fd_couk": "Pisa",        "soccerdata": "Pisa",        "api_football": "Pisa",         "football_data_org": "Pisa SC"},
    "sampdoria":          {"league": "SA", "fd_couk": "Sampdoria",   "soccerdata": "Sampdoria",   "api_football": "Sampdoria",    "football_data_org": "UC Sampdoria"},
    "salernitana":        {"league": "SA", "fd_couk": "Salernitana", "soccerdata": "Salernitana", "api_football": "Salernitana",  "football_data_org": "US Salernitana 1919"},
    "frosinone":          {"league": "SA", "fd_couk": "Frosinone",   "soccerdata": "Frosinone",   "api_football": "Frosinone",    "football_data_org": "Frosinone Calcio"},
    "spezia":             {"league": "SA", "fd_couk": "Spezia",      "soccerdata": "Spezia",      "api_football": "Spezia",       "football_data_org": "Spezia Calcio"},

    # ============================== BUNDESLIGA (BL1) ==============================
    "bayern_munich":      {"league": "BL1", "fd_couk": "Bayern Munich",  "soccerdata": "Bayern Munich",          "api_football": "Bayern Munich",       "football_data_org": "FC Bayern München"},
    "dortmund":           {"league": "BL1", "fd_couk": "Dortmund",       "soccerdata": "Borussia Dortmund",      "api_football": "Borussia Dortmund",   "football_data_org": "Borussia Dortmund"},
    "rb_leipzig":         {"league": "BL1", "fd_couk": "RB Leipzig",     "soccerdata": "RB Leipzig",             "api_football": "RB Leipzig",          "football_data_org": "RB Leipzig"},
    "leverkusen":         {"league": "BL1", "fd_couk": "Leverkusen",     "soccerdata": "Bayer Leverkusen",       "api_football": "Bayer Leverkusen",    "football_data_org": "Bayer 04 Leverkusen"},
    "ein_frankfurt":      {"league": "BL1", "fd_couk": "Ein Frankfurt",  "soccerdata": "Eintracht Frankfurt",    "api_football": "Eintracht Frankfurt", "football_data_org": "Eintracht Frankfurt"},
    "wolfsburg":          {"league": "BL1", "fd_couk": "Wolfsburg",      "soccerdata": "Wolfsburg",              "api_football": "Wolfsburg",           "football_data_org": "VfL Wolfsburg"},
    "gladbach":           {"league": "BL1", "fd_couk": "M'gladbach",     "soccerdata": "Borussia M.Gladbach",    "api_football": "Borussia Monchengladbach", "football_data_org": "Borussia Mönchengladbach"},
    "union_berlin":       {"league": "BL1", "fd_couk": "Union Berlin",   "soccerdata": "Union Berlin",           "api_football": "Union Berlin",        "football_data_org": "1. FC Union Berlin"},
    "freiburg":           {"league": "BL1", "fd_couk": "Freiburg",       "soccerdata": "Freiburg",               "api_football": "Freiburg",            "football_data_org": "SC Freiburg"},
    "mainz":              {"league": "BL1", "fd_couk": "Mainz",          "soccerdata": "Mainz 05",               "api_football": "Mainz",               "football_data_org": "1. FSV Mainz 05"},
    "hoffenheim":         {"league": "BL1", "fd_couk": "Hoffenheim",     "soccerdata": "Hoffenheim",             "api_football": "Hoffenheim",          "football_data_org": "TSG 1899 Hoffenheim"},
    "werder_bremen":      {"league": "BL1", "fd_couk": "Werder Bremen",  "soccerdata": "Werder Bremen",          "api_football": "Werder Bremen",       "football_data_org": "SV Werder Bremen"},
    "koln":               {"league": "BL1", "fd_couk": "FC Koln",       "soccerdata": "FC Koln",               "api_football": "FC Koln",             "football_data_org": "1. FC Köln"},
    "augsburg":           {"league": "BL1", "fd_couk": "Augsburg",       "soccerdata": "Augsburg",               "api_football": "Augsburg",            "football_data_org": "FC Augsburg"},
    "stuttgart":          {"league": "BL1", "fd_couk": "Stuttgart",      "soccerdata": "VfB Stuttgart",          "api_football": "VfB Stuttgart",       "football_data_org": "VfB Stuttgart"},
    "bochum":             {"league": "BL1", "fd_couk": "Bochum",         "soccerdata": "Bochum",                 "api_football": "Bochum",              "football_data_org": "VfL Bochum 1848"},
    "hertha":             {"league": "BL1", "fd_couk": "Hertha",         "soccerdata": "Hertha Berlin",          "api_football": "Hertha Berlin",       "football_data_org": "Hertha BSC"},
    "schalke":            {"league": "BL1", "fd_couk": "Schalke 04",     "soccerdata": "Schalke 04",             "api_football": "Schalke 04",          "football_data_org": "FC Schalke 04"},
    "heidenheim":         {"league": "BL1", "fd_couk": "Heidenheim",     "soccerdata": "Heidenheim",             "api_football": "Heidenheim",          "football_data_org": "1. FC Heidenheim 1846"},
    "darmstadt":          {"league": "BL1", "fd_couk": "Darmstadt",      "soccerdata": "Darmstadt",              "api_football": "Darmstadt",           "football_data_org": "SV Darmstadt 98"},
    "st_pauli":           {"league": "BL1", "fd_couk": "St Pauli",       "soccerdata": "St. Pauli",              "api_football": "St Pauli",            "football_data_org": "FC St. Pauli"},
    "holstein_kiel":      {"league": "BL1", "fd_couk": "Holstein Kiel",  "soccerdata": "Holstein Kiel",          "api_football": "Holstein Kiel",       "football_data_org": "Holstein Kiel"},
    "arminia_bielefeld":  {"league": "BL1", "fd_couk": "Bielefeld",      "soccerdata": "Arminia Bielefeld",      "api_football": "Arminia Bielefeld",   "football_data_org": "DSC Arminia Bielefeld"},

    # ============================== LIGUE 1 (FL1) ==============================
    "psg":                {"league": "FL1", "fd_couk": "Paris SG",     "soccerdata": "Paris Saint Germain", "api_football": "Paris Saint Germain", "football_data_org": "Paris Saint-Germain FC"},
    "marseille":          {"league": "FL1", "fd_couk": "Marseille",    "soccerdata": "Marseille",           "api_football": "Marseille",           "football_data_org": "Olympique de Marseille"},
    "monaco":             {"league": "FL1", "fd_couk": "Monaco",       "soccerdata": "Monaco",              "api_football": "Monaco",              "football_data_org": "AS Monaco FC"},
    "lyon":               {"league": "FL1", "fd_couk": "Lyon",         "soccerdata": "Lyon",                "api_football": "Lyon",                "football_data_org": "Olympique Lyonnais"},
    "lille":              {"league": "FL1", "fd_couk": "Lille",        "soccerdata": "Lille",               "api_football": "Lille",               "football_data_org": "LOSC Lille"},
    "rennes":             {"league": "FL1", "fd_couk": "Rennes",       "soccerdata": "Rennes",              "api_football": "Rennes",              "football_data_org": "Stade Rennais FC 1901"},
    "nice":               {"league": "FL1", "fd_couk": "Nice",         "soccerdata": "Nice",                "api_football": "Nice",                "football_data_org": "OGC Nice"},
    "lens":               {"league": "FL1", "fd_couk": "Lens",         "soccerdata": "Lens",                "api_football": "Lens",                "football_data_org": "RC Lens"},
    "strasbourg":         {"league": "FL1", "fd_couk": "Strasbourg",   "soccerdata": "Strasbourg",          "api_football": "Strasbourg",          "football_data_org": "RC Strasbourg Alsace"},
    "nantes":             {"league": "FL1", "fd_couk": "Nantes",       "soccerdata": "Nantes",              "api_football": "Nantes",              "football_data_org": "FC Nantes"},
    "montpellier":        {"league": "FL1", "fd_couk": "Montpellier",  "soccerdata": "Montpellier",         "api_football": "Montpellier",         "football_data_org": "Montpellier HSC"},
    "toulouse":           {"league": "FL1", "fd_couk": "Toulouse",     "soccerdata": "Toulouse",            "api_football": "Toulouse",            "football_data_org": "Toulouse FC"},
    "reims":              {"league": "FL1", "fd_couk": "Reims",        "soccerdata": "Reims",               "api_football": "Reims",               "football_data_org": "Stade de Reims"},
    "brest":              {"league": "FL1", "fd_couk": "Brest",        "soccerdata": "Brest",               "api_football": "Brest",               "football_data_org": "Stade Brestois 29"},
    "metz":               {"league": "FL1", "fd_couk": "Metz",         "soccerdata": "Metz",                "api_football": "Metz",                "football_data_org": "FC Metz"},
    "le_havre":           {"league": "FL1", "fd_couk": "Le Havre",     "soccerdata": "Le Havre",            "api_football": "Le Havre",            "football_data_org": "Le Havre AC"},
    "angers":             {"league": "FL1", "fd_couk": "Angers",       "soccerdata": "Angers",              "api_football": "Angers",              "football_data_org": "Angers SCO"},
    "auxerre":            {"league": "FL1", "fd_couk": "Auxerre",      "soccerdata": "Auxerre",             "api_football": "Auxerre",              "football_data_org": "AJ Auxerre"},
    "clermont":           {"league": "FL1", "fd_couk": "Clermont",     "soccerdata": "Clermont Foot",       "api_football": "Clermont Foot",       "football_data_org": "Clermont Foot 63"},
    "troyes":             {"league": "FL1", "fd_couk": "Troyes",       "soccerdata": "Troyes",              "api_football": "Troyes",              "football_data_org": "ES Troyes AC"},
    "lorient":            {"league": "FL1", "fd_couk": "Lorient",      "soccerdata": "Lorient",             "api_football": "Lorient",             "football_data_org": "FC Lorient"},
    "st_etienne":         {"league": "FL1", "fd_couk": "St Etienne",   "soccerdata": "Saint Etienne",       "api_football": "Saint Etienne",       "football_data_org": "AS Saint-Étienne"},
    "bordeaux":           {"league": "FL1", "fd_couk": "Bordeaux",     "soccerdata": "Bordeaux",            "api_football": "Bordeaux",            "football_data_org": "FC Girondins de Bordeaux"},
}

# ---------------------------------------------------------------------------
# 2. Normalizare "slabă" — plasă de siguranță suplimentară, folosită DOAR ca
#    a doua încercare (după potrivirea exactă, înainte de fuzzy) — vezi
#    docstring-ul modulului.
# ---------------------------------------------------------------------------
_CLUB_NOISE_TOKENS = {
    "fc", "cf", "cfc", "afc", "ac", "ssc", "as", "us", "ud", "sv", "sc", "sd", "rc", "rcd", "vfl", "vfb", "dsc",
    "calcio", "club", "futbol", "the", "de",
    "1899", "1900", "1901", "1904", "1907", "1909", "1913", "1919", "1846", "1848", "1901",
    "04", "05", "09", "29", "63", "98",
}


def _strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def _normalize_name(name: str) -> str:
    """
    Elimină diacritice (Köln -> Koln, Mönchengladbach -> Monchengladbach) și
    cuvinte generice de tip "FC"/"AC"/"1899" care variază între surse fără
    să schimbe echipa. NU elimină cuvinte care chiar disting echipe între
    ele (ex. "Real", "Athletic", "Deportivo", "Real Madrid" vs. "Real
    Sociedad" vs. "Real Betis" s-ar confunda altfel).
    """
    s = _strip_accents(name.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t not in _CLUB_NOISE_TOKENS]
    return " ".join(tokens).strip()


# ---------------------------------------------------------------------------
# 3. Indexuri de căutare — construite din _CANONICAL_TEAMS, o dată la import
# ---------------------------------------------------------------------------
_SOURCE_TO_CANONICAL: dict[str, dict[str, str]] = {}
_SOURCE_TO_CANONICAL_BY_LEAGUE: dict[str, dict[str, dict[str, str]]] = {}
_SOURCE_TO_CANONICAL_NORM: dict[str, dict[str, str]] = {}
_SOURCE_TO_CANONICAL_NORM_BY_LEAGUE: dict[str, dict[str, dict[str, str]]] = {}


def _register(source: str, league: str, raw_name: str, canonical_id: str) -> None:
    key = raw_name.lower()
    _SOURCE_TO_CANONICAL.setdefault(source, {})[key] = canonical_id
    _SOURCE_TO_CANONICAL_BY_LEAGUE.setdefault(source, {}).setdefault(league, {})[key] = canonical_id

    norm_key = _normalize_name(raw_name)
    _SOURCE_TO_CANONICAL_NORM.setdefault(source, {})[norm_key] = canonical_id
    _SOURCE_TO_CANONICAL_NORM_BY_LEAGUE.setdefault(source, {}).setdefault(league, {})[norm_key] = canonical_id


for _canonical_id, _info in _CANONICAL_TEAMS.items():
    _league = _info.get("league", "PL")
    for _source, _name in _info.items():
        if _source == "league":
            continue
        _register(_source, _league, _name, _canonical_id)

# Alias-uri suplimentare descoperite din date REALE (nu din documentație):
# soccerdata.Understat folosește pentru unele echipe numele scurt al
# orașului (ex. "Leeds"), diferit de forma lungă înregistrată mai sus la
# "soccerdata" (ex. "Leeds United" — posibil corectă pentru FBref, care nu
# a putut fi verificată încă din cauza dependenței de Chrome). Adăugăm
# AMBELE forme, ca fuzzy-match-ul fragil (bazat pe coincidență) să devină
# o potrivire exactă, fără să stricăm cealaltă sursă.
_SOCCERDATA_EXTRA_ALIASES: dict[str, str] = {
    "leeds": "leeds",
    "leicester": "leicester",
    "ipswich": "ipswich",
    "coventry": "coventry",
    "hull": "hull",
    "luton": "luton",
    # Understat scrie "United" complet, spre deosebire de forma prescurtată
    # "Utd" înregistrată mai sus la "soccerdata" (posibil corectă pentru
    # FBref) — același gen de discrepanță ca mai sus, aceeași soluție.
    "sheffield united": "sheffield_united",
    "manchester united": "man_united",
    "newcastle united": "newcastle",
}
for _alias, _cid in _SOCCERDATA_EXTRA_ALIASES.items():
    _register("soccerdata", _CANONICAL_TEAMS[_cid]["league"], _alias, _cid)

# Alias-uri suplimentare, cunoscute dinainte (nume scurte/porecle uzuale),
# pentru cele 4 ligi noi — la fel ca mai sus, adăugate DEFENSIV pentru surse
# unde forma scurtă/lungă diferă frecvent. La fel ca restul tabelului, TREBUIE
# validate împotriva datelor reale (verify_team_coverage) — nu sunt garantate.
_EXTRA_ALIASES: dict[str, list[tuple[str, str]]] = {
    "soccerdata": [
        ("atletico de madrid", "atletico_madrid"),
        ("athletic bilbao", "athletic_bilbao"),
        ("real valladolid", "valladolid"),
        ("deportivo alaves", "alaves"),
        ("inter milan", "inter"),
        ("internazionale", "inter"),
        ("ac milan", "ac_milan"),
        ("hellas verona", "verona"),
        ("borussia monchengladbach", "gladbach"),
        ("borussia mgladbach", "gladbach"),
        ("fc koln", "koln"),
        ("1. fc koln", "koln"),
        ("cologne", "koln"),
        ("paris saint-germain", "psg"),
        ("paris s-g", "psg"),
        ("saint-etienne", "st_etienne"),
        ("as saint-etienne", "st_etienne"),
    ],
    "api_football": [
        ("atletico madrid", "atletico_madrid"),
        ("internazionale", "inter"),
        ("inter milan", "inter"),
        ("borussia monchengladbach", "gladbach"),
        ("borussia m.gladbach", "gladbach"),
        ("koln", "koln"),
        ("paris sg", "psg"),
    ],
    "fd_couk": [
        ("gladbach", "gladbach"),
    ],
    "football_data_org": [
        ("fc internazionale milano", "inter"),
        ("borussia monchengladbach", "gladbach"),
    ],
}
for _source, _pairs in _EXTRA_ALIASES.items():
    for _alias, _cid in _pairs:
        _register(_source, _CANONICAL_TEAMS[_cid]["league"], _alias, _cid)


def _fuzzy_lookup(name: str, source: str, league: Optional[str] = None, cutoff: float = 0.82) -> Optional[str]:
    if league:
        known = _SOURCE_TO_CANONICAL_BY_LEAGUE.get(source, {}).get(league, {})
    else:
        known = _SOURCE_TO_CANONICAL.get(source, {})
    match = difflib.get_close_matches(name.lower(), list(known.keys()), n=1, cutoff=cutoff)
    if match:
        return known[match[0]]
    return None


def to_canonical(name: str, source: str, league: Optional[str] = None) -> str:
    """
    `league` (opțional, cod din config.LEAGUES, ex. "PD") — dacă îl dai,
    SCOPEAZĂ atât potrivirea exactă cât și fuzzy-ul la o singură ligă, ceea
    ce reduce (nu elimină) riscul unei potriviri fuzzy greșite între ligi
    diferite. Fără el, comportamentul e identic cu înainte (căutare globală,
    pe toate echipele din toate ligile).
    """
    if name is None:
        return name
    key = name.strip().lower()

    scoped_table = _SOURCE_TO_CANONICAL_BY_LEAGUE.get(source, {}).get(league, {}) if league else {}
    exact = scoped_table.get(key) or _SOURCE_TO_CANONICAL.get(source, {}).get(key)
    if exact:
        return exact

    norm_key = _normalize_name(name)
    scoped_norm_table = _SOURCE_TO_CANONICAL_NORM_BY_LEAGUE.get(source, {}).get(league, {}) if league else {}
    exact_norm = scoped_norm_table.get(norm_key) or _SOURCE_TO_CANONICAL_NORM.get(source, {}).get(norm_key)
    if exact_norm:
        logger.info("Nume '%s' (sursă=%s) potrivit prin normalizare -> '%s'.", name, source, exact_norm)
        return exact_norm

    fuzzy = _fuzzy_lookup(name, source, league=league)
    if fuzzy:
        logger.warning(
            "Nume necunoscut '%s' (sursă=%s%s) — potrivit fuzzy cu '%s'. VERIFICĂ manual "
            "(mai ales pt. o ligă nouă) — vezi team_mapping.verify_team_coverage().",
            name, source, f", ligă={league}" if league else "", fuzzy,
        )
        return fuzzy

    logger.warning(
        "Nume necunoscut '%s' (sursă=%s%s) — nicio potrivire.",
        name, source, f", ligă={league}" if league else "",
    )
    return key.replace(" ", "_")


def canonical_to_display(canonical_id: str, prefer_source: str = "api_football") -> str:
    names = _CANONICAL_TEAMS.get(canonical_id)
    if not names:
        return canonical_id.replace("_", " ").title()
    return names.get(prefer_source) or next(iter(v for k, v in names.items() if k != "league"))


# ---------------------------------------------------------------------------
# 4. Diagnostic — rulează asta O DATĂ pentru orice ligă/sursă nouă
# ---------------------------------------------------------------------------
def verify_team_coverage(names: Iterable[str], source: str, league: str) -> dict:
    """
    Dat un set de nume BRUTE — ideal chiar cele întoarse ACUM de sursă
    pentru liga respectivă (ex. toate echipele dintr-un sezon din
    fetch_upcoming_fixtures sau din raw["matches"]["HomeTeam"].unique()) —
    spune care s-au potrivit EXACT, care doar prin normalizare/fuzzy (deci
    merită verificate manual) și care nu s-au potrivit deloc.

    Exemplu de rulare în Colab, pentru La Liga, sursa football-data.org,
    ÎNAINTE de a avea încredere în predicții pentru ea:

        import data_ingestion as di
        fixtures = di.fetch_upcoming_fixtures(league="PD", next_n=20)
        raw_names = pd.concat([fixtures["HomeTeam"], fixtures["AwayTeam"]]).unique()
        raport = team_mapping.verify_team_coverage(raw_names, "football_data_org", "PD")
        print(raport)

    Dacă `raport["fuzzy"]` sau `raport["unmatched"]` nu sunt goale, trimite-mi
    exact ce afișează — extind `_CANONICAL_TEAMS`/`_EXTRA_ALIASES`, la fel
    cum am făcut de mai multe ori deja pentru Premier League.
    """
    exact, fuzzy_matched, unmatched = [], [], []
    scoped_table = _SOURCE_TO_CANONICAL_BY_LEAGUE.get(source, {}).get(league, {})
    scoped_norm_table = _SOURCE_TO_CANONICAL_NORM_BY_LEAGUE.get(source, {}).get(league, {})

    for n in names:
        key = n.strip().lower()
        norm_key = _normalize_name(n)
        if key in scoped_table or norm_key in scoped_norm_table:
            exact.append(n)
            continue
        canon = to_canonical(n, source, league=league)
        if canon in _CANONICAL_TEAMS:
            fuzzy_matched.append((n, canon))
        else:
            unmatched.append(n)

    report = {"exact": exact, "fuzzy": fuzzy_matched, "unmatched": unmatched}
    logger.info(
        "verify_team_coverage(sursă=%s, ligă=%s): %d exacte, %d fuzzy (verifică), %d nepotrivite.",
        source, league, len(exact), len(fuzzy_matched), len(unmatched),
    )
    return report
