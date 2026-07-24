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

import numpy as np

from models.poisson   import PoissonModel
from models.logistic  import LogisticModel
from models.elo       import EloManager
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

def _empirical_btts_rate(db, home_team: str, away_team: str, date: str, n: int = 10) -> float:
    """
    Mindkét csapat utolsó `n` meccsét vizsgálja, és megbecsüli annak
    valószínűségét, hogy mindkettő szerez gólt (BTTS = Both Teams To Score).

    Módszer: P(BTTS) ≈ P(hazai szerez) × P(vendég szerez)
    – a két valószínűség szorzata jó közelítés, ha a csapatok teljesítménye
      közel független egymástól.

    Visszatér: float a [0, 1] tartományban.
    """
    def team_scored_rate(team: str) -> float:
        """Hány arányban szerzett legalább 1 gólt az utolsó n meccsben."""
        safe = team.replace("'", "''")
        # Megjegyzés: paraméteres ? placeholder itt nem működik a LIMIT-tel
        # kombinálva minden DuckDB-verzióban, ezért marad a _safe_name-szerű escape.
        df = db.execute_query(f"""
            SELECT FTHG, FTAG, HomeTeam FROM matches
            WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}')
              AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        """)
        if df is None or len(df) == 0:
            return 0.65   # fallback: ligaátlag
        scored = df.apply(
            lambda r: r["FTHG"] if r["HomeTeam"] == team else r["FTAG"], axis=1
        )
        return float((scored >= 1).mean())

    return team_scored_rate(home_team) * team_scored_rate(away_team)


def _empirical_over_rates(db, home_team: str, away_team: str, date: str, n: int = 10) -> dict:
    """
    Mindkét csapat utolsó `n` meccsére nézi az 1.5 / 2.5 / 3.5 over-arányokat,
    majd a két csapat átlagát adja vissza.

    Visszatér: { "1.5": float, "2.5": float, "3.5": float }
               (értékek [0, 1] között; None ha nincs adat)
    """
    def team_goals_per_game(team: str):
        safe = team.replace("'", "''")
        df = db.execute_query(f"""
            SELECT FTHG, FTAG FROM matches
            WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}')
              AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        """)
        if df is None or len(df) == 0:
            return None
        df["total"] = df["FTHG"] + df["FTAG"]
        return df["total"]

    h_totals = team_goals_per_game(home_team)
    a_totals = team_goals_per_game(away_team)

    result = {}
    for line in [1.5, 2.5, 3.5]:
        if h_totals is not None and a_totals is not None:
            h_over = float((h_totals > line).mean())
            a_over = float((a_totals > line).mean())
            result[str(line)] = (h_over + a_over) / 2.0
        else:
            result[str(line)] = None
    return result


def _empirical_score_rates(db, home_team: str, away_team: str, date: str, n: int = 30) -> dict:
    """
    Az elmúlt `n` hazai meccs (hazai csapatnál) és `n` vendégmeccs
    (vendég csapatnál) alapján kiszámítja a végeredmény-előfordulási
    arányokat.

    Visszatér: { "1-0": 0.12, "1-1": 0.10, ... }
    Ez a szótár a Poisson-mátrix empirikus simításához kell
    (lásd: build_extended_markets).
    """
    safe_h = home_team.replace("'", "''")
    safe_a = away_team.replace("'", "''")

    df_h = db.execute_query(f"""
        SELECT FTHG, FTAG FROM matches
        WHERE HomeTeam='{safe_h}' AND Date < '{date}'
        ORDER BY Date DESC LIMIT {n}
    """)
    df_a = db.execute_query(f"""
        SELECT FTHG, FTAG FROM matches
        WHERE AwayTeam='{safe_a}' AND Date < '{date}'
        ORDER BY Date DESC LIMIT {n}
    """)

    rates = {}
    total = 0
    for df in [df_h, df_a]:
        if df is None or len(df) == 0:
            continue
        for _, row in df.iterrows():
            key = f"{int(row['FTHG'])}-{int(row['FTAG'])}"
            rates[key] = rates.get(key, 0) + 1
            total += 1

    if total == 0:
        return {}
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
      BTTS      = 60% Poisson + 40% empirikus
      Over/Under = 70% Poisson + 30% empirikus
      Végeredmény = 80% Dixon-Coles + 20% empirikus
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
    emp_btts, emp_over, emp_scores = None, {}, {}
    if db and home_team and away_team and date:
        try:
            emp_btts = _empirical_btts_rate(db, home_team, away_team, date)
        except Exception as e:
            print(f"⚠️ Empirikus BTTS hiba: {e}")
        try:
            emp_over = _empirical_over_rates(db, home_team, away_team, date)
        except Exception as e:
            print(f"⚠️ Empirikus Over/Under hiba: {e}")
        try:
            emp_scores = _empirical_score_rates(db, home_team, away_team, date)
        except Exception as e:
            print(f"⚠️ Empirikus végeredmény-ráta hiba: {e}")

    # ── BTTS: 60% Poisson + 40% empirikus ─────────────────────────────
    if emp_btts is not None:
        btts_yes = 0.60 * poisson_btts + 0.40 * emp_btts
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

    # ── Pontos végeredmény: 80% DC-mátrix + 20% empirikus simítás ────
    EMPIRICAL_WEIGHT = 0.20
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

    def get_relegated_baseline(self) -> tuple[float, float]:
        """
        Az előző szezon leggyengébb csapatának gólátlagát adja vissza
        (lő / kap), hogy a kiesett és visszatért csapatok predikciója
        reális legyen.
        Visszatér: (avg_scored, avg_conceded)
        """
        query = """
        WITH last_season AS (SELECT MAX(Season) AS max_s FROM matches),
        all_results AS (
            SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
            FROM matches WHERE Season = (SELECT max_s FROM last_season)
            UNION ALL
            SELECT AwayTeam, FTAG, FTHG
            FROM matches WHERE Season = (SELECT max_s FROM last_season)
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
                return float(df.iloc[0]["avg_s"]), float(df.iloc[0]["avg_c"])
        except Exception as e:
            print(f"⚠️ get_relegated_baseline hiba: {e}")
        return 0.9, 1.6   # Empirikus fallback

    def get_promoted_baseline(self, current_season: str = None) -> tuple[float, float]:
        """
        Az elmúlt 3 szezon feljutóinak átlagos teljesítményét számítja.
        Azok a csapatok számítanak feljutónak, akik az adott szezonban
        szerepeltek, de az előző szezonban nem.
        Visszatér: (avg_scored, avg_conceded)
        """
        if current_season is None:
            current_season = _current_season()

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

                safe_list = ",".join([f"'{t.replace(chr(39), chr(39)*2)}'" for t in rookies])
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
                print(
                    f"📊 Feljutó baseline ({len(promoted_stats)} szezon): "
                    f"lő={avg_s:.3f}, kap={avg_c:.3f}"
                )
                return round(avg_s, 4), round(avg_c, 4)

        except Exception as e:
            print(f"⚠️ get_promoted_baseline hiba: {e}")

        # Ha egyáltalán nincs elég adat
        print("📊 Feljutó baseline: fallback értékek (1.00 / 1.55)")
        return 1.00, 1.55

    def is_rookie(self, team: str, current_season: str = None) -> bool:
        """
        Igaz, ha a csapat NEM szerepelt a PL-ben az előző szezonban
        (azaz feljutó vagy az adatbázisban nem ismert csapat).
        """
        if current_season is None:
            current_season = _current_season()
        safe = team.replace("'", "''")
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            prev_season = "2025/2026"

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

    CURRENT_SEASON       = _current_season()
    HOME_ADVANTAGE       = 1.05   # hazai pálya előnye (5%)
    ROOKIE_ELO           = 1350.0 # alapértelmezett Elo-rating újonc csapatoknak
    LEAGUE_AVG_SCORED    = 1.40   # Liga-átlag: lőtt gól/meccs
    LEAGUE_AVG_CONCEDED  = 1.40   # Liga-átlag: kapott gól/meccs

    def __init__(self, db):
        self.db      = db
        self.poisson  = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb      = XGBoostModel(db)
        self.elo      = EloManager(db)
        self.rookie   = RookieTeamHandler(db)

        # Elo-történelem felépítése induláskor (minden meccset végigmegy)
        print("📈 Elo-történelem felépítése...")
        self.elo.build_history()

        # Az ML-modellek is kapnak Elo-referenciát
        self.logistic.elo_mgr = self.elo
        self.xgb.elo_mgr      = self.elo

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

        elif algorithm in ["Logisztikus Regresszió", "XGBoost", "XGBoost (Béta)", "Hibrid (Profi)"]:
            elo_h    = self.ROOKIE_ELO if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a    = self.ROOKIE_ELO if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {"h": elo_h, "a": elo_a}

            # Feljutó + Logisztikus kombó → Poisson-re esünk vissza
            if (h_rook or a_rook) and algorithm == "Logisztikus Regresszió":
                res = poisson_res
            else:
                try:
                    if algorithm == "Logisztikus Regresszió":
                        raw = self.logistic.predict(
                            home_team, away_team, date=stats_date, elo_info=elo_info
                        )

                    elif algorithm == "Hibrid (Profi)":
                        # Hibrid: XGBoost + Logisztikus + Poisson súlyozott átlaga
                        xgb_raw = self.xgb.predict(
                            home_team, away_team,
                            date=stats_date, elo_info=elo_info, poisson_result=poisson_res
                        )
                        log_raw = (
                            poisson_res if (h_rook or a_rook)
                            else self.logistic.predict(
                                home_team, away_team, date=stats_date, elo_info=elo_info
                            )
                        )
                        if not xgb_raw: xgb_raw = poisson_res
                        if not log_raw: log_raw  = poisson_res

                        # Súlyok: 50% XGB, 30% Logisztikus, 20% Poisson
                        w_xgb, w_log, w_poi = 0.50, 0.30, 0.20
                        h_p = w_xgb * xgb_raw.get("home_win_prob", 33.3) + w_log * log_raw.get("home_win_prob", 33.3) + w_poi * poisson_res.get("home_win_prob", 33.3)
                        d_p = w_xgb * xgb_raw.get("draw_prob",     33.3) + w_log * log_raw.get("draw_prob",     33.3) + w_poi * poisson_res.get("draw_prob",     33.3)
                        a_p = w_xgb * xgb_raw.get("away_win_prob", 33.3) + w_log * log_raw.get("away_win_prob", 33.3) + w_poi * poisson_res.get("away_win_prob", 33.3)
                        total = h_p + d_p + a_p

                        raw = {
                            "home_win_prob": (h_p / total) * 100 if total > 0 else 33.3,
                            "draw_prob":     (d_p / total) * 100 if total > 0 else 33.3,
                            "away_win_prob": (a_p / total) * 100 if total > 0 else 33.3,
                            "home_exp":      poisson_res.get("home_exp", 1.2),
                            "away_exp":      poisson_res.get("away_exp", 1.2),
                        }
                        print(
                            f"🧬 Hibrid mix: "
                            f"H:{raw['home_win_prob']:.1f}% "
                            f"D:{raw['draw_prob']:.1f}% "
                            f"A:{raw['away_win_prob']:.1f}%"
                        )

                    else:
                        # XGBoost vagy XGBoost (Béta)
                        raw = self.xgb.predict(
                            home_team, away_team,
                            date=stats_date, elo_info=elo_info, poisson_result=poisson_res
                        )

                    res = self._format_ml_result(raw, poisson_res)

                    if h_rook or a_rook:
                        print(
                            f"🆕 Újonc meccs ({algorithm}): "
                            f"Elo H={elo_h:.0f} A={elo_a:.0f}"
                        )

                except Exception as e:
                    print(f"⚠️ ML predict hiba ({algorithm}): {e} → Poisson fallback")
                    res = poisson_res

            if res is None:
                res = poisson_res

        # ── Kibővített piacok hozzáfűzése ─────────────────────────────
        if res:
            home_exp = poisson_res.get("home_exp", 1.2) if poisson_res else 1.2
            away_exp = poisson_res.get("away_exp", 1.2) if poisson_res else 1.2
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
                scored, conceded = self.rookie.get_relegated_baseline()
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
            lambda_away = (a_att / l_avg_a) * (scored / l_avg_h) * l_avg_a
            lambda_away = max(min(lambda_away, 6.0), 0.1)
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
        lambda_home = (h_att / l_avg_h) * (conceded / l_avg_a) * l_avg_h
        lambda_home = max(min(lambda_home * self.HOME_ADVANTAGE, 6.0), 0.1)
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