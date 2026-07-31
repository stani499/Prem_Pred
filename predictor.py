"""
predictor.py  –  Predikciós motor
==================================
Ez a modul a meccs-előrejelzések elkészítéséért felelős. Tartalmaz:

  • Segédfüggvények az empirikus piaci korrekciókhoz (BTTS, Over/Under,
    pontos végeredmény), amelyek az adatbázisban lévő tényleges
    meccsstatisztikákat is figyelembe veszik a puszta matematikai modell
    mellett.

  • build_extended_markets(): az összes fogadási piacot (BTTS, Over/Under,
    top-8 végeredmény) a Dixon-Coles Poisson-mátrix + empirikus korrekció
    keverékéből számítja.

  • RookieTeamHandler: feljutó / kiesett csapatok kezelése, amelyekre
    nincs korábbi PL-adat → baseline értékeket számít a korábbi feljutók
    adataiból.

  • PredictionEngine: a fő osztály; összefogja az összes modellt
    (Poisson, Logisztikus, XGBoost, Hibrid) és egy egységes
    get_prediction() metódust kínál.
"""

import datetime
import math
import logging

import numpy as np

from models.poisson   import PoissonModel
from models.logistic  import LogisticModel
from models.elo       import EloManager, PROMOTED_RATING
from models.xgboost   import XGBoostModel


# ── Segédfüggvény: Poisson-valószínűségi tömegfüggvény ───────────────
def _poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) ahol X ~ Poisson(lam). Ha lam ≤ 0, 0.01-re korrigál."""
    if lam is None or lam <= 0:
        lam = 0.01
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


# ══════════════════════════════════════════════════════════════════════
#  Empirikus piaci korrekciók – adatbázis alapján
# ══════════════════════════════════════════════════════════════════════

def _empirical_stats(
    db, home_team: str, away_team: str, date: str, n: int = 10
) -> tuple[float, dict]:
    """
    Egyetlen adatbázis-lekérdezéssel kiszámítja mindkét csapat utolsó `n`
    meccsének empirikus statisztikáit: BTTS-ráta és Over/Under-ráták.

    Korábban ez két külön függvény volt (_empirical_btts_rate és
    _empirical_over_rates), amelyek mindkettő külön-külön kétszer (csapatonként)
    futottak az adatbázisba – összesen 4 lekérdezés. Most egyetlen SQL-lel
    mindkettő egyszerre kijön, ami ~4× kevesebb DB-forgalmat jelent.

    Visszatér: (btts_rate, over_rates)
      btts_rate  – float [0,1]: P(BTTS) ≈ P(hazai szerez) × P(vendég szerez)
      over_rates – dict {"1.5": float|None, "2.5": float|None, "3.5": float|None}
    """
    safe_h = str(home_team).replace("'", "''")
    safe_a = str(away_team).replace("'", "''")

    # Egyetlen lekérdezés: a két csapat legutóbbi n meccsét kihozzuk egyszerre.
    # A `side` oszlop jelzi, hogy a soron belül melyik csapatról van szó.
    df = db.execute_query(f"""
        WITH home_matches AS (
            SELECT Date, FTHG AS gf, FTAG AS ga, FTHG + FTAG AS total,
                   'home' AS side, '{safe_h}' AS team
            FROM matches
            WHERE HomeTeam = '{safe_h}' AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        ),
        away_matches AS (
            SELECT Date, FTAG AS gf, FTHG AS ga, FTHG + FTAG AS total,
                   'away' AS side, '{safe_a}' AS team
            FROM matches
            WHERE AwayTeam = '{safe_a}' AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        ),
        home_opp AS (
            SELECT Date, FTAG AS gf, FTHG AS ga, FTHG + FTAG AS total,
                   'home_opp' AS side, '{safe_a}' AS team
            FROM matches
            WHERE HomeTeam = '{safe_a}' AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        ),
        away_opp AS (
            SELECT Date, FTHG AS gf, FTAG AS ga, FTHG + FTAG AS total,
                   'away_opp' AS side, '{safe_h}' AS team
            FROM matches
            WHERE AwayTeam = '{safe_h}' AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        )
        SELECT * FROM home_matches
        UNION ALL SELECT * FROM away_matches
        UNION ALL SELECT * FROM home_opp
        UNION ALL SELECT * FROM away_opp
    """)

    if df is None or df.empty:
        # Fallback: ligaátlagok
        btts_fallback = 0.65 * 0.65
        over_fallback = {"1.5": None, "2.5": None, "3.5": None}
        return btts_fallback, over_fallback

    # ── BTTS: P(hazai szerez) × P(vendég szerez) ──────────────────────
    # A hazai csapat meccseit a `home_matches` és `away_opp` sorokból vesszük
    # (home_opp és away_matches az ellenfél meccseit reprezentálják).
    h_rows = df[(df["team"] == home_team) & (df["side"].isin(["home", "away_opp"]))].head(n)
    a_rows = df[(df["team"] == away_team) & (df["side"].isin(["away", "home_opp"]))].head(n)

    # Ha valamelyik szűrés üres, azt logoljuk – leggyakoribb ok: csapatnév-eltérés az adatbázisban
    if h_rows.empty:
        logging.debug("Empirikus BTTS: hazai csapat ('%s') nem szerepel a szűrt sorokban – fallback 0.65", home_team)
    if a_rows.empty:
        logging.debug("Empirikus BTTS: vendég csapat ('%s') nem szerepel a szűrt sorokban – fallback 0.65", away_team)

    def scored_rate(rows):
        if len(rows) == 0:
            return 0.65
        return float((rows["gf"] >= 1).mean())

    btts_rate = scored_rate(h_rows) * scored_rate(a_rows)

    # ── Over/Under: mindkét csapat meccseiben lőtt összgólok átlaga ────
    over_rates = {}
    for line in [1.5, 2.5, 3.5]:
        h_over = float((h_rows["total"] > line).mean()) if len(h_rows) > 0 else None
        a_over = float((a_rows["total"] > line).mean()) if len(a_rows) > 0 else None
        if h_over is not None and a_over is not None:
            over_rates[str(line)] = (h_over + a_over) / 2.0
        else:
            over_rates[str(line)] = None

    return btts_rate, over_rates


def _empirical_score_rates(db, home_team: str, away_team: str, date: str, n: int = 10) -> dict:
    """
    Head-to-head alapú végeredmény-előfordulási arányok.

    Csak az adott két csapat egymás elleni meccseit nézi (mindkét irányban),
    így csapat-specifikus információt ad a Poisson-mátrix simításához.
    Ha nincs elég H2H meccs (< 3), üres dict-et ad vissza → a mátrix
    simítás automatikusan kimarad, nem torzít általános PL-átlaggal.

    Visszatér: { "1-0": 0.20, "2-1": 0.10, ... }
    """
    safe_h = home_team.replace("'", "''")
    safe_a = away_team.replace("'", "''")

    # Mindkét irányú H2H meccs, legfrissebb n darab.
    # CASE WHEN normalizálja az irányt: az eredmény mindig a jelenlegi
    # hazai csapat (home_team) szemszögéből van értelmezve, függetlenül
    # attól, hogy a historikus meccsen ő volt-e a hazai vagy a vendég.
    df = db.execute_query(f"""
        SELECT
            CASE WHEN HomeTeam = '{safe_h}' THEN FTHG ELSE FTAG END AS h_goals,
            CASE WHEN HomeTeam = '{safe_h}' THEN FTAG ELSE FTHG END AS a_goals
        FROM matches
        WHERE (
            (HomeTeam = '{safe_h}' AND AwayTeam = '{safe_a}')
            OR
            (HomeTeam = '{safe_a}' AND AwayTeam = '{safe_h}')
        )
        AND Date < '{date}'
        ORDER BY Date DESC
        LIMIT {n}
    """)

    if df is None or len(df) < 3:
        # Kevés H2H adat → ne torzítsunk semmivel
        return {}

    rates = {}
    for _, row in df.iterrows():
        key = f"{int(row['h_goals'])}-{int(row['a_goals'])}"
        rates[key] = rates.get(key, 0) + 1

    total = sum(rates.values())
    return {k: v / total for k, v in rates.items()}


# ══════════════════════════════════════════════════════════════════════
#  Piacépítő (Dixon-Coles + empirikus korrekció)
# ══════════════════════════════════════════════════════════════════════

def build_extended_markets(
    home_exp: float,
    away_exp: float,
    max_goals: int = 7,
    db=None,
    home_team: str = None,
    away_team: str = None,
    date: str = None,
    rho: float = -0.11,
) -> dict:
    """
    Fogadási piacok számítása egy meccsre.

    Bemenetek:
      home_exp / away_exp – várható gólszámok (Poisson lambda)
      max_goals           – maximális gólszám a mátrixban (7 általában elég)
      db / home_team / away_team / date – ha megvan, empirikus korrekciók is
      rho                 – Dixon-Coles korreláció (alacsony gólszámoknál)

    Kimenetek (dict):
      top_scores  – 8 legvalószínűbb végeredmény %-os valószínűséggel
      btts_yes    – BTTS (mindkettő szerez) valószínűsége %
      btts_no     – BTTS nem valószínűsége %
      over_under  – { "1.5": {"over": %, "under": %}, "2.5": ..., "3.5": ... }

    Súlyok:
      BTTS      = 70% Poisson + 30% empirikus (csapat saját meccseiből)
      Over/Under = 70% Poisson + 30% empirikus (csapat saját meccseiből)
      Végeredmény = 80% DC-mátrix + 20% H2H empirikus
                    (csak ha ≥3 egymás elleni meccs áll rendelkezésre,
                     különben 100% DC-mátrix – nem torzít általános PL-átlaggal)
    """
    lambda_h = max(float(home_exp), 0.2)
    lambda_a = max(float(away_exp), 0.2)

    # ── Dixon-Coles tau-korrekció ──────────────────────────────────────
    # Alacsony gólszámoknál (0-0, 1-0, 0-1, 1-1) a sima Poisson alábecsüli
    # a döntetlenek és a szoros meccsek arányát; a tau korrigálja ezt.
    def tau(x, y, lh, la, rho):
        if x == 0 and y == 0: return 1 - lh * la * rho
        if x == 1 and y == 0: return 1 + la * rho
        if x == 0 and y == 1: return 1 + lh * rho
        if x == 1 and y == 1: return 1 - rho
        return 1.0

    # Teljes valószínűségi mátrix felépítése
    matrix = []
    for h in range(max_goals + 1):
        row = []
        for a in range(max_goals + 1):
            p = _poisson_pmf(h, lambda_h) * _poisson_pmf(a, lambda_a)
            if h <= 1 and a <= 1:
                p *= tau(h, a, lambda_h, lambda_a, rho)
            row.append(p)
        matrix.append(row)

    # Normalizálás (a tau-korrekció miatt szükséges)
    total = sum(sum(r) for r in matrix)
    if total > 0:
        matrix = [[v / total for v in row] for row in matrix]

    # ── Alap Poisson BTTS és Over ──────────────────────────────────────
    poisson_btts = sum(
        matrix[h][a]
        for h in range(1, max_goals + 1)
        for a in range(1, max_goals + 1)
    )
    poisson_over = {}
    for line in [1.5, 2.5, 3.5]:
        under = sum(
            matrix[h][a]
            for h in range(max_goals + 1)
            for a in range(max_goals + 1)
            if h + a < line
        )
        poisson_over[str(line)] = 1.0 - under

    # ── Empirikus korrekciók lekérése (ha van DB-kapcsolat) ───────────
    # Egyetlen összevont hívás váltja a korábbi két külön függvényt,
    # így az adatbázisba csak egyszer kell bemenni mindkét statisztikáért.
    emp_btts, emp_over, emp_scores = None, {}, {}
    if db and home_team and away_team and date:
        try:
            emp_btts, emp_over = _empirical_stats(db, home_team, away_team, date)
        except Exception as e:
            logging.warning("Empirikus BTTS/Over hiba: %s", e)
        try:
            emp_scores = _empirical_score_rates(db, home_team, away_team, date)
        except Exception as e:
            logging.warning("Empirikus végeredmény-ráta hiba: %s", e)

    # ── BTTS: 70% Poisson + 30% empirikus ─────────────────────────────
    if emp_btts is not None:
        btts_yes = 0.70 * poisson_btts + 0.30 * emp_btts
    else:
        btts_yes = poisson_btts
    btts_yes = max(0.0, min(1.0, btts_yes))

    # ── Over/Under: 70% Poisson + 30% empirikus ───────────────────────
    over_under = {}
    for line in [1.5, 2.5, 3.5]:
        key    = str(line)
        p_over = poisson_over.get(key, 0.5)
        e_over = emp_over.get(key)
        final  = (0.70 * p_over + 0.30 * e_over) if e_over is not None else p_over
        final  = max(0.01, min(0.99, final))
        over_under[key] = {
            "over":  round(final * 100, 1),
            "under": round((1.0 - final) * 100, 1),
        }

    # ── Pontos végeredmény: 100% DC-mátrix (kikapcsoljuk a H2H torzítást) ────
    EMPIRICAL_WEIGHT = 0.0
    flat = []
    for h in range(max_goals + 1):
        for a in range(max_goals + 1):
            p_poisson = matrix[h][a]
            key       = f"{h}-{a}"
            if emp_scores and EMPIRICAL_WEIGHT > 0:
                p_emp = emp_scores.get(key, 0.0)
                p     = (1.0 - EMPIRICAL_WEIGHT) * p_poisson + EMPIRICAL_WEIGHT * p_emp
            else:
                p = p_poisson
            flat.append(((h, a), p))

    # Újranormalizálás a simítás után
    flat_total = sum(p for _, p in flat)
    if flat_total > 0:
        flat = [((h, a), p / flat_total) for (h, a), p in flat]

    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [
        {"score": f"{h}-{a}", "prob": round(p * 100, 1)}
        for (h, a), p in flat[:8]   # Top 8 legvalószínűbb végeredmény
    ]

    return {
        "top_scores": top_scores,
        "btts_yes":   round(btts_yes * 100, 1),
        "btts_no":    round((1.0 - btts_yes) * 100, 1),
        "over_under": over_under,
    }


# ══════════════════════════════════════════════════════════════════════
#  Feljutó / kiesett csapatok kezelése
# ══════════════════════════════════════════════════════════════════════

class RookieTeamHandler:
    """
    Olyan csapatok kezelése, amelyekre nincs Premier League-adat az
    előző szezonból (friss feljutók vagy kiesett + visszatért csapatok).

    • get_promoted_baseline(): az elmúlt 3 szezon feljutóinak átlagos
      gól/mérkőzés és kapott gól/mérkőzés mutatóját számítja.
    • get_relegated_baseline(): az előző szezon utolsó helyezettjének
      átlagos teljesítményét adja vissza (kiesett, de visszatérők ellen).
    • is_rookie(): megmondja, hogy egy csapat szerepelt-e a PL-ben
      az előző szezonban.
    """

    def __init__(self, db):
        self.db = db
        self._promoted_cache: dict = {}   # { season: (avg_scored, avg_conceded) }
        self._relegated_cache: tuple | None = None

    def get_relegated_baseline(self, current_season: str = None) -> tuple[float, float]:
        """
        Az aktuális szezon ELŐTTI szezon leggyengébb csapatának gólátlagát
        adja vissza (lő / kap), hogy a kiesett és visszatért csapatok
        predikciója reális legyen.

        JAVÍTÁS: korábban mindig a DB-ben lévő utolsó szezont nézte,
        ami aszimmetriát okozott: a get_promoted_baseline() 3 évre visszament,
        a relegated viszont mindig a DB legfrissebb szezonját vette – ha az
        a DB-frissítés előtt az előző szezon volt, helyes; utána az aktuális,
        ami tévesen az éppen folyó szezon kieső csapatait adta volna vissza.
        Most explicit módon az előző PL-szezont kérdezi le.

        Visszatér: (avg_scored, avg_conceded)
        """
        if current_season is None:
            current_season = _current_season()

        # Cache-kulcs a szezonra
        cache_key = f"relegated_{current_season}"
        if cache_key in self._promoted_cache:
            return self._promoted_cache[cache_key]

        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            logging.warning("get_relegated_baseline: nem értelmezhető szezon '%s'", current_season)
            return (0.9, 1.6)

        query = f"""
        WITH all_results AS (
            SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
            FROM matches WHERE Season = '{prev_season}'
            UNION ALL
            SELECT AwayTeam, FTAG, FTHG
            FROM matches WHERE Season = '{prev_season}'
        ),
        team_stats AS (
            SELECT Team,
                SUM(GF) AS total_gf, SUM(GA) AS total_ga, COUNT(*) AS mp,
                SUM(CASE WHEN GF > GA THEN 3 WHEN GF = GA THEN 1 ELSE 0 END) AS pts
            FROM all_results
            GROUP BY Team
        )
        SELECT (total_gf * 1.0 / mp) AS avg_s, (total_ga * 1.0 / mp) AS avg_c
        FROM team_stats
        ORDER BY pts ASC
        LIMIT 1
        """
        try:
            df = self.db.execute_query(query)
            if not df.empty:
                result = float(df.iloc[0]["avg_s"]), float(df.iloc[0]["avg_c"])
                self._promoted_cache[cache_key] = result
                return result
        except Exception as e:
            logging.warning("get_relegated_baseline hiba: %s", e)

        result = (0.9, 1.6)
        self._promoted_cache[cache_key] = result
        return result

    def get_promoted_baseline(self, current_season: str = None) -> tuple[float, float]:
        """
        Az elmúlt 3 szezon feljutóinak átlagos teljesítményét számítja.
        Azok a csapatok számítanak feljutónak, akik az adott szezonban
        szerepeltek, de az előző szezonban nem.
        Visszatér: (avg_scored, avg_conceded)
        """
        if current_season is None:
            current_season = _current_season()

        if current_season in self._promoted_cache:
            return self._promoted_cache[current_season]

        try:
            parts = current_season.split("/")
            y0, y1 = int(parts[0]), int(parts[1])
            # Visszamegyünk 1-3 évvel, hogy elegendő feljutóadatunk legyen
            seasons_to_check = [f"{y0 - i}/{y1 - i}" for i in range(1, 4)]

            promoted_stats = []
            for season in seasons_to_check:
                pp  = season.split("/")
                prev_season = f"{int(pp[0]) - 1}/{int(pp[1]) - 1}"

                cur_teams  = set(self.db.execute_query(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{season}' "
                    f"UNION SELECT DISTINCT AwayTeam FROM matches WHERE Season='{season}'"
                )["t"].tolist())
                prev_teams = set(self.db.execute_query(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{prev_season}' "
                    f"UNION SELECT DISTINCT AwayTeam FROM matches WHERE Season='{prev_season}'"
                )["t"].tolist())

                rookies = cur_teams - prev_teams
                if not rookies:
                    continue

                safe_list = ",".join([f"'{t.replace(chr(39), chr(39)*2)}'" for t in rookies if isinstance(t, str)])
                df = self.db.execute_query(f"""
                    SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
                    FROM matches WHERE Season='{season}' AND HomeTeam IN ({safe_list})
                    UNION ALL
                    SELECT AwayTeam, FTAG, FTHG
                    FROM matches WHERE Season='{season}' AND AwayTeam IN ({safe_list})
                """)
                if not df.empty:
                    promoted_stats.append({
                        "avg_scored":   df["GF"].mean(),
                        "avg_conceded": df["GA"].mean(),
                    })

            if promoted_stats:
                avg_s = sum(x["avg_scored"]   for x in promoted_stats) / len(promoted_stats)
                avg_c = sum(x["avg_conceded"] for x in promoted_stats) / len(promoted_stats)
                logging.debug(
                    "Feljutó baseline (%d szezon): lő=%.3f, kap=%.3f",
                    len(promoted_stats), avg_s, avg_c
                )
                result = round(avg_s, 4), round(avg_c, 4)
                self._promoted_cache[current_season] = result
                return result

        except Exception as e:
            logging.warning("get_promoted_baseline hiba: %s", e)

        logging.debug("Feljutó baseline: fallback értékek (1.00 / 1.55)")
        self._promoted_cache[current_season] = (1.00, 1.55)
        return 1.00, 1.55

    def is_rookie(self, team: str, current_season: str = None) -> bool:
        """
        Igaz, ha a csapat NEM szerepelt a PL-ben az előző szezonban
        (azaz feljutó vagy az adatbázisban nem ismert csapat).
        """
        if current_season is None:
            current_season = _current_season()
        safe = str(team).replace("'", "''")
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            # Ha a season string nem értelmezhető, nem tudunk dönteni →
            # inkább False (nem újonc), mint hogy tévesen rookienak minősítsük
            logging.warning("is_rookie: nem értelmezhető szezon '%s', újonc-detekció kihagyva", current_season)
            return False

        try:
            df = self.db.execute_query(
                f"SELECT COUNT(*) AS cnt FROM matches "
                f"WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}') "
                f"AND Season='{prev_season}'"
            )
            return (int(df.iloc[0]["cnt"]) if not df.empty else 0) == 0
        except Exception:
            return False


# ══════════════════════════════════════════════════════════════════════
#  Aktuális szezon meghatározása
# ══════════════════════════════════════════════════════════════════════

def _current_season() -> str:
    """
    Visszaadja az aktuális szezont 'ÉÉÉÉ/ÉÉÉÉ' formátumban.
    Júliustól számít új szezonnak (pl. 2026-07 → '2026/2027').
    """
    now = datetime.datetime.now()
    if now.month >= 7:
        return f"{now.year}/{now.year + 1}"
    return f"{now.year - 1}/{now.year}"


# ══════════════════════════════════════════════════════════════════════
#  Fő predikciós motor
# ══════════════════════════════════════════════════════════════════════

class PredictionEngine:
    """
    Az összes predikciós modell összefogója. Egy meccsnél:
      1. Mindig lefuttat egy Poisson-számítást (alap referencia).
      2. A kiválasztott algoritmusnak megfelelően meghívja a megfelelő modellt.
      3. Kiegészíti a fogadási piacokkal (extended markets).

    Algoritmusok:
      • Poisson (Matematikai)    – tiszta Dixon-Coles Poisson
      • Logisztikus Regresszió   – Elo + forma + Logistic
      • XGBoost                  – Elo + forma + fa-ensemble
      • XGBoost (Béta)           – kísérleti XGBoost verzió
      • Hibrid (Profi)           – 50% XGBoost + 30% Logisztikus + 20% Poisson

    Feljutók: ha valamelyik csapat rookie, Poisson baseline-t kap
              (nincs elég meccstörténet a ML-modellekhez).
    """

    # CURRENT_SEASON szándékosan NEM osztályváltozó:
    # ha az alkalmazás szezoncserén ível át (pl. júniustól augusztus 22-ig fut),
    # a befagyasztott osztályváltozó még mindig a régi szezont használná.
    # A property minden hívásnál frissen számolja ki az aktuális szezont.
    @property
    def CURRENT_SEASON(self) -> str:
        return _current_season()

    HOME_ADVANTAGE       = 1.05   # hazai pálya előnye (5%)
    ROOKIE_ELO           = PROMOTED_RATING  # elo.py-ból importálva – egy helyen definiált
    LEAGUE_AVG_SCORED    = 1.40   # Liga-átlag: lőtt gól/meccs
    LEAGUE_AVG_CONCEDED  = 1.40   # Liga-átlag: kapott gól/meccs

    def __init__(self, db):
        self.db      = db
        self.poisson  = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb      = XGBoostModel(db)
        self.elo      = EloManager(db)
        self.rookie   = RookieTeamHandler(db)

        self.elo.build_history()

        # Az ML-modellek megosztják az engine Elo- és Poisson-példányát.
        # Így egy predikción belül az azonos (home, away, dátum) Poisson-számítás
        # csak egyszer fut le (a megosztott _cache-ből adódik vissza),
        # ahelyett hogy LogisticModel és XGBoostModel mindkettő külön futtatná.
        self.logistic.elo_mgr = self.elo
        self.xgb.elo_mgr      = self.elo
        self.logistic.poisson = self.poisson
        self.xgb.poisson      = self.poisson

    # ── Fő predikciós metódus ─────────────────────────────────────────
    def get_prediction(
        self,
        home_team: str,
        away_team: str,
        algorithm: str = "Poisson (Matematikai)",
        mode: str = "avg_goals",
        prediction_date: str = None,
    ) -> dict | None:
        """
        Előrejelzés készítése egy meccsre.

        Paraméterek:
          home_team / away_team  – csapatnevek (belső egységes format)
          algorithm              – melyik modell fusson
          mode                   – gólszámítási mód (jelenleg: "avg_goals")
          prediction_date        – ha a jövőbe néz, ennél a dátumnál lévő
                                   statisztikákat használja

        Visszatér: dict a valószínűségekkel és fogadási piacokkal, vagy None.
        """
        today       = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date = prediction_date or today
        # Jövőbeli meccsnél nem tudunk jövőbeli statisztikát használni
        stats_date  = target_date if target_date <= today else today

        h_rook = self.rookie.is_rookie(home_team, self.CURRENT_SEASON)
        a_rook = self.rookie.is_rookie(away_team, self.CURRENT_SEASON)

        # Poisson mindig lefut (ML-modelleknél is kell a lambda-k miatt)
        poisson_res = self._calc_poisson(home_team, away_team, h_rook, a_rook, stats_date)

        res = None

        if algorithm == "Poisson (Matematikai)":
            res = poisson_res

        elif algorithm in ["Logisztikus Regresszió", "XGBoost", "Hibrid (Profi)"]:
            elo_h    = self.ROOKIE_ELO if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a    = self.ROOKIE_ELO if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {"h": elo_h, "a": elo_a}

            # Logisztikus, XGBoost, Hibrid – mind lefut újonc esetén is.
            # Az újonc csapatok az elo_info-n keresztül kapják a gyenge prior-t
            # (ROOKIE_ELO=1380), a rolling stats fallback pedig a modell belsejében
            # kezeli a hiányzó adatot. Külön Poisson-visszaesés nincs.
            try:
                if algorithm == "Logisztikus Regresszió":
                    raw = self.logistic.predict(
                        home_team, away_team, date=stats_date, elo_info=elo_info
                    )
                    # Ha a logisztikus None-t ad (pl. nincs elég adat a feature-höz),
                    # Poisson + Elo-korrekció keverékét adjuk vissza – nem vakon Poissont.
                    if raw is None:
                        elo_diff  = elo_h - elo_a          # pozitív = hazai erősebb
                        elo_shift = elo_diff / 400 * 15    # max ~15% eltolás 400 pontnál
                        h_p = max(5.0, poisson_res.get("home_win_prob", 33.3) + elo_shift)
                        a_p = max(5.0, poisson_res.get("away_win_prob", 33.3) - elo_shift)
                        d_p = max(5.0, poisson_res.get("draw_prob",     33.3))
                        t   = h_p + d_p + a_p
                        raw = {
                            "home_win_prob": round(h_p / t * 100, 2),
                            "draw_prob":     round(d_p / t * 100, 2),
                            "away_win_prob": round(a_p / t * 100, 2),
                        }
                        logging.debug("Logisztikus Elo-korrekció: Δelo=%+.0f → eltolás=%+.1f%%", elo_diff, elo_shift)

                elif algorithm == "Hibrid (Profi)":
                    # Hibrid: XGBoost + Logisztikus + Poisson súlyozott átlaga
                    xgb_raw = self.xgb.predict(
                        home_team, away_team,
                        date=stats_date, elo_info=elo_info, poisson_result=poisson_res,
                        season=self.CURRENT_SEASON,
                    )
                    log_raw = self.logistic.predict(
                        home_team, away_team, date=stats_date, elo_info=elo_info
                    )
                    if not xgb_raw: xgb_raw = poisson_res
                    if not log_raw: log_raw  = poisson_res

                    # Súlyok: 50% XGB, 30% Logisztikus, 20% Poisson
                    # Mindhárom modell 0–100 skálán adja vissza az értékeket
                    # (pl. home_win_prob = 55.3). A súlyok összege = 1.0, ezért
                    # a súlyozott átlag is 0–100 skálán marad, és ~100-ra összegez.
                    # Felesleges / helytelen volt total-lal osztani: az 55.3-ból
                    # 0.553 lett, ami 0.5%-ként jelent meg a UI-on.
                    w_xgb, w_log, w_poi = 0.30, 0.55, 0.15
                    h_p = w_xgb * xgb_raw.get("home_win_prob", 33.3) + w_log * log_raw.get("home_win_prob", 33.3) + w_poi * poisson_res.get("home_win_prob", 33.3)
                    d_p = w_xgb * xgb_raw.get("draw_prob",     33.3) + w_log * log_raw.get("draw_prob",     33.3) + w_poi * poisson_res.get("draw_prob",     33.3)
                    a_p = w_xgb * xgb_raw.get("away_win_prob", 33.3) + w_log * log_raw.get("away_win_prob", 33.3) + w_poi * poisson_res.get("away_win_prob", 33.3)

                    # Enyhe újranormalizálás hogy pontosan 100-ra összegezzen
                    # (kerekítési hibák miatt lehet pár tizedes eltérés)
                    total = h_p + d_p + a_p
                    scale = 100.0 / total if total > 0 else 1.0

                    raw = {
                        "home_win_prob": round(h_p * scale, 2),
                        "draw_prob":     round(d_p * scale, 2),
                        "away_win_prob": round(a_p * scale, 2),
                        "home_exp":      poisson_res.get("home_exp", 1.2),
                        "away_exp":      poisson_res.get("away_exp", 1.2),
                    }
                    logging.debug(
                        "Hibrid mix: H:%.1f%% D:%.1f%% A:%.1f%%",
                        raw['home_win_prob'], raw['draw_prob'], raw['away_win_prob']
                    )

                else:
                    # XGBoost vagy XGBoost (Béta)
                    raw = self.xgb.predict(
                        home_team, away_team,
                        date=stats_date, elo_info=elo_info, poisson_result=poisson_res,
                        season=self.CURRENT_SEASON,
                    )

                res = self._format_ml_result(raw, poisson_res)

                if h_rook or a_rook:
                    logging.debug("Újonc meccs (%s): Elo H=%.0f A=%.0f", algorithm, elo_h, elo_a)

            except Exception as e:
                logging.warning("ML predict hiba (%s): %s → Poisson fallback", algorithm, e)
                res = poisson_res

            if res is None:
                res = poisson_res

        # ── Kibővített piacok hozzáfűzése ─────────────────────────────
        if res:
            # 1. Lekérjük a Poisson által várt ÖSSZES gólt a meccsen
            base_h_exp = poisson_res.get("home_exp", 1.2) if poisson_res else 1.2
            base_a_exp = poisson_res.get("away_exp", 1.2) if poisson_res else 1.2
            total_exp = base_h_exp + base_a_exp

            # 2. Ha ML algoritmust használunk, igazítsuk a várható gólokat az AI százalékaihoz!
            if algorithm != "Poisson (Matematikai)":
                h_prob = res.get("home_win_prob", 33.3)
                a_prob = res.get("away_win_prob", 33.3)
                prob_sum = h_prob + a_prob
                
                if prob_sum > 0:
                    # A várható gólokat újraosztjuk aszerint, hogy az ML modell kit tart esélyesebbnek
                    home_exp = total_exp * (h_prob / prob_sum)
                    away_exp = total_exp * (a_prob / prob_sum)
                else:
                    home_exp, away_exp = base_h_exp, base_a_exp
            else:
                home_exp, away_exp = base_h_exp, base_a_exp

            # 3. Biztosítjuk, hogy a gólok formátuma megfelelő legyen
            home_exp = max(0.1, round(home_exp, 2))
            away_exp = max(0.1, round(away_exp, 2))

            res["home_exp"] = home_exp
            res["away_exp"] = away_exp

            if home_exp > 0 or away_exp > 0:
                res["extended"] = build_extended_markets(
                    home_exp, away_exp,
                    db=self.db, home_team=home_team, away_team=away_team, date=stats_date,
                )

        return res

    # ── Poisson számítás (belső segédmetódus) ─────────────────────────
    def _calc_poisson(self, home_team, away_team, h_rook, a_rook, stats_date) -> dict | None:
        """
        Poisson-predikciót számít. Feljutó esetén baseline értékeket
        kever a rendelkezésre álló statisztikával, hogy kezelje a
        hiányzó PL-előzményeket.
        """
        if not h_rook and not a_rook:
            # Mindkét csapatnál van PL-adat → normál számítás
            res = self.poisson.calculate(
                home_team, away_team,
                season=self.CURRENT_SEASON,
                up_to_date=stats_date,
            )
            if res is None:
                # Ha valamiért nincs adat, kiesett-baseline
                scored, conceded = self.rookie.get_relegated_baseline(self.CURRENT_SEASON)
                res = self.poisson.calculate_with_prior(
                    home_team, away_team,
                    scored * self.HOME_ADVANTAGE, conceded
                )
            return res

        # Legalább az egyik csapat feljutó → baseline szükséges
        scored, conceded = self.rookie.get_promoted_baseline(self.CURRENT_SEASON)

        if h_rook and a_rook:
            # Mindkettő újonc → mindkettőnek baseline
            return self.poisson.calculate_with_prior(
                home_team, away_team,
                scored * self.HOME_ADVANTAGE, scored
            )

        if h_rook:
            # Csak a hazai újonc → a vendég adatait megtartjuk
            a_att, _ = self.poisson._get_weighted_stats(
                away_team, False, self.CURRENT_SEASON, stats_date
            )
            l_avg_h, l_avg_a = self.poisson._get_league_means(self.CURRENT_SEASON, stats_date)
            l_avg_h = max(l_avg_h, 0.1)
            l_avg_a = max(l_avg_a, 0.1)
            # JAVÍTÁS: az újonc hazai védelme gyenge → conceded (2.029) a h_def proxy,
            # nem scored (1.029). Így a vendég (Man Utd) több gólt kap a képletben.
            lambda_away = (a_att / l_avg_a) * (conceded / l_avg_h) * l_avg_a
            lambda_away = max(min(lambda_away, 6.0), 0.1)
            # Az újonc hazai várható gólja = scored * hazai pálya előnye
            return self.poisson.calculate_with_prior(
                home_team, away_team,
                scored * self.HOME_ADVANTAGE, lambda_away
            )

        # Csak a vendég újonc → a hazai adatait megtartjuk
        h_att, _ = self.poisson._get_weighted_stats(
            home_team, True, self.CURRENT_SEASON, stats_date
        )
        l_avg_h, l_avg_a = self.poisson._get_league_means(self.CURRENT_SEASON, stats_date)
        l_avg_h = max(l_avg_h, 0.1)
        l_avg_a = max(l_avg_a, 0.1)
        # JAVÍTÁS: az újonc vendég védelme gyenge → conceded (2.029) az a_def proxy,
        # így a hazai csapat (Man Utd) több gólt lő ellene.
        lambda_home = (h_att / l_avg_h) * (conceded / l_avg_a) * l_avg_h
        lambda_home = max(min(lambda_home * self.HOME_ADVANTAGE, 6.0), 0.1)
        # Az újonc vendég várható gólja = scored (1.029)
        return self.poisson.calculate_with_prior(
            home_team, away_team, lambda_home, scored
        )

    # ── ML-eredmény formázása ─────────────────────────────────────────
    def _format_ml_result(self, raw: dict, poisson_res: dict = None) -> dict | None:
        """
        Az ML-modellek nyers kimenetét egységes formátumba hozza.
        A lambda értékeket (home_exp / away_exp) mindig a Poisson-eredményből
        veszi, mert az ML-modellek nem adnak lambdát.
        """
        if not raw:
            return None
        home_exp = (poisson_res or {}).get("home_exp", raw.get("home_exp", 1.2))
        away_exp = (poisson_res or {}).get("away_exp", raw.get("away_exp", 1.2))
        return {
            "home_exp":      home_exp,
            "away_exp":      away_exp,
            "home_win_prob": raw.get("home_win_prob", 33.3),
            "draw_prob":     raw.get("draw_prob",     33.3),
            "away_win_prob": raw.get("away_win_prob", 33.3),
            "matrix":        None,   # ML-modelleknél nincs Poisson-mátrix
        }