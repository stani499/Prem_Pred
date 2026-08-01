"""
predictor.py – Predikciós motor

Tartalmaz:
  - _empirical_stats(): BTTS és Over/Under statisztikák egyetlen DB-lekérdezéssel
  - _empirical_score_rates(): H2H alapú végeredmény-arányok
  - build_extended_markets(): fogadási piacok (BTTS, Over/Under, top-8 eredmény)
  - RookieTeamHandler: feljutó/kiesett csapatok baseline kezelése
  - PredictionEngine: összefogja az összes modellt egy egységes API mögé
"""

import datetime
import math
import logging

import numpy as np

from models.poisson  import PoissonModel
from models.logistic import LogisticModel
from models.elo      import EloManager, PROMOTED_RATING
from models.xgboost  import XGBoostModel


def _poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) ahol X ~ Poisson(lam). Ha lam ≤ 0, 0.01-re korrigál."""
    if lam is None or lam <= 0:
        lam = 0.01
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def _empirical_stats(db, home_team: str, away_team: str, date: str, n: int = 10) -> tuple[float, dict]:
    """
    Egyetlen DB-lekérdezéssel kiszámolja mindkét csapat utolsó N meccsének
    BTTS-rátáját és Over/Under-rátáit.
    (Korábban 4 külön lekérdezés volt; most egyszerre kijön minden.)

    Visszatér: (btts_rate, over_rates)
    """
    safe_h = str(home_team).replace("'", "''")
    safe_a = str(away_team).replace("'", "''")

    df = db.execute_query(f"""
        WITH home_matches AS (
            SELECT Date, FTHG AS gf, FTAG AS ga, FTHG+FTAG AS total, 'home' AS side, '{safe_h}' AS team
            FROM matches WHERE HomeTeam = '{safe_h}' AND Date < '{date}' ORDER BY Date DESC LIMIT {n}
        ),
        away_matches AS (
            SELECT Date, FTAG AS gf, FTHG AS ga, FTHG+FTAG AS total, 'away' AS side, '{safe_a}' AS team
            FROM matches WHERE AwayTeam = '{safe_a}' AND Date < '{date}' ORDER BY Date DESC LIMIT {n}
        ),
        home_opp AS (
            SELECT Date, FTAG AS gf, FTHG AS ga, FTHG+FTAG AS total, 'home_opp' AS side, '{safe_a}' AS team
            FROM matches WHERE HomeTeam = '{safe_a}' AND Date < '{date}' ORDER BY Date DESC LIMIT {n}
        ),
        away_opp AS (
            SELECT Date, FTHG AS gf, FTAG AS ga, FTHG+FTAG AS total, 'away_opp' AS side, '{safe_h}' AS team
            FROM matches WHERE AwayTeam = '{safe_h}' AND Date < '{date}' ORDER BY Date DESC LIMIT {n}
        )
        SELECT * FROM home_matches UNION ALL SELECT * FROM away_matches
        UNION ALL SELECT * FROM home_opp UNION ALL SELECT * FROM away_opp
    """)

    if df is None or df.empty:
        return 0.65 * 0.65, {"1.5": None, "2.5": None, "3.5": None}

    h_rows = df[(df["team"] == home_team) & (df["side"].isin(["home", "away_opp"]))].head(n)
    a_rows = df[(df["team"] == away_team) & (df["side"].isin(["away", "home_opp"]))].head(n)

    def scored_rate(rows):
        return float((rows["gf"] >= 1).mean()) if len(rows) > 0 else 0.65

    btts_rate  = scored_rate(h_rows) * scored_rate(a_rows)
    over_rates = {}
    for line in [1.5, 2.5, 3.5]:
        h_over = float((h_rows["total"] > line).mean()) if len(h_rows) > 0 else None
        a_over = float((a_rows["total"] > line).mean()) if len(a_rows) > 0 else None
        over_rates[str(line)] = (h_over + a_over) / 2.0 if (h_over is not None and a_over is not None) else None

    return btts_rate, over_rates


def _empirical_score_rates(db, home_team: str, away_team: str, date: str, n: int = 10) -> dict:
    """
    H2H alapú végeredmény-előfordulási arányok (csak ha ≥3 meccs áll rendelkezésre).
    Az eredményeket mindig a jelenlegi hazai csapat szemszögéből normalizálja (CASE WHEN).
    Ha nincs elég H2H adat, üres dict → a mátrix-simítás automatikusan kimarad.
    """
    safe_h = home_team.replace("'", "''")
    safe_a = away_team.replace("'", "''")
    df = db.execute_query(f"""
        SELECT
            CASE WHEN HomeTeam = '{safe_h}' THEN FTHG ELSE FTAG END AS h_goals,
            CASE WHEN HomeTeam = '{safe_h}' THEN FTAG ELSE FTHG END AS a_goals
        FROM matches
        WHERE ((HomeTeam='{safe_h}' AND AwayTeam='{safe_a}') OR (HomeTeam='{safe_a}' AND AwayTeam='{safe_h}'))
          AND Date < '{date}'
        ORDER BY Date DESC LIMIT {n}
    """)
    if df is None or len(df) < 3:
        return {}
    rates = {}
    for _, row in df.iterrows():
        key = f"{int(row['h_goals'])}-{int(row['a_goals'])}"
        rates[key] = rates.get(key, 0) + 1
    total = sum(rates.values())
    return {k: v / total for k, v in rates.items()}


def build_extended_markets(
    home_exp: float, away_exp: float, max_goals: int = 7,
    db=None, home_team: str = None, away_team: str = None, date: str = None, rho: float = -0.18,
) -> dict:
    """
    Fogadási piacok számítása: BTTS, Over/Under, top-8 legvalószínűbb eredmény.

    Súlyok:
      BTTS/Over = 70% Poisson + 30% empirikus
      Végeredmény = 100% DC-mátrix (H2H empirikus kikapcsolva, hogy ne torzítson)
    """
    lambda_h = max(float(home_exp), 0.2)
    lambda_a = max(float(away_exp), 0.2)

    def tau(x, y, lh, la, rho):
        if x == 0 and y == 0: return 1 - lh * la * rho
        if x == 1 and y == 0: return 1 + la * rho
        if x == 0 and y == 1: return 1 + lh * rho
        if x == 1 and y == 1: return 1 - rho
        return 1.0

    matrix = []
    for h in range(max_goals + 1):
        row = []
        for a in range(max_goals + 1):
            p = _poisson_pmf(h, lambda_h) * _poisson_pmf(a, lambda_a)
            if h <= 1 and a <= 1:
                p *= tau(h, a, lambda_h, lambda_a, rho)
            row.append(p)
        matrix.append(row)

    total = sum(sum(r) for r in matrix)
    if total > 0:
        matrix = [[v / total for v in row] for row in matrix]

    poisson_btts = sum(matrix[h][a] for h in range(1, max_goals + 1) for a in range(1, max_goals + 1))
    poisson_over = {}
    for line in [1.5, 2.5, 3.5]:
        under = sum(matrix[h][a] for h in range(max_goals + 1) for a in range(max_goals + 1) if h + a < line)
        poisson_over[str(line)] = 1.0 - under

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

    btts_yes = max(0.0, min(1.0, 0.70 * poisson_btts + 0.30 * emp_btts if emp_btts is not None else poisson_btts))

    over_under = {}
    for line in [1.5, 2.5, 3.5]:
        key    = str(line)
        p_over = poisson_over.get(key, 0.5)
        e_over = emp_over.get(key)
        final  = max(0.01, min(0.99, 0.70 * p_over + 0.30 * e_over if e_over is not None else p_over))
        over_under[key] = {"over": round(final * 100, 1), "under": round((1.0 - final) * 100, 1)}

    flat = [((h, a), matrix[h][a]) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    flat_total = sum(p for _, p in flat)
    if flat_total > 0:
        flat = [((h, a), p / flat_total) for (h, a), p in flat]
    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": f"{h}-{a}", "prob": round(p * 100, 1)} for (h, a), p in flat[:8]]

    return {
        "top_scores": top_scores,
        "btts_yes":   round(btts_yes * 100, 1),
        "btts_no":    round((1.0 - btts_yes) * 100, 1),
        "over_under": over_under,
    }


class RookieTeamHandler:
    """
    Olyan csapatok kezelése, amelyekre nincs PL-adat az előző szezonból.
    Baseline értékeket az elmúlt 3 szezon feljutóinak átlagából számítja.
    """

    def __init__(self, db):
        self.db = db
        self._promoted_cache: dict = {}

    def get_relegated_baseline(self, current_season: str = None) -> tuple[float, float]:
        """
        Az előző szezon leggyengébb csapatának gólátlagát adja vissza.
        Mindig az explicit előző szezont kérdezi le (nem a DB legfrissebbjét),
        hogy az aktuális szezonban kieső csapatokat ne vegye figyelembe.
        """
        if current_season is None:
            current_season = _current_season()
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
            SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA FROM matches WHERE Season = '{prev_season}'
            UNION ALL
            SELECT AwayTeam, FTAG, FTHG FROM matches WHERE Season = '{prev_season}'
        ),
        team_stats AS (
            SELECT Team, SUM(GF) AS total_gf, SUM(GA) AS total_ga, COUNT(*) AS mp,
                SUM(CASE WHEN GF > GA THEN 3 WHEN GF = GA THEN 1 ELSE 0 END) AS pts
            FROM all_results GROUP BY Team
        )
        SELECT (total_gf * 1.0 / mp) AS avg_s, (total_ga * 1.0 / mp) AS avg_c
        FROM team_stats ORDER BY pts ASC LIMIT 1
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
        """Az elmúlt 3 szezon feljutóinak átlagos gól/meccs és kapott gól/meccs mutatója."""
        if current_season is None:
            current_season = _current_season()
        if current_season in self._promoted_cache:
            return self._promoted_cache[current_season]

        try:
            parts = current_season.split("/")
            y0, y1 = int(parts[0]), int(parts[1])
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
                    promoted_stats.append({"avg_scored": df["GF"].mean(), "avg_conceded": df["GA"].mean()})

            if promoted_stats:
                avg_s = sum(x["avg_scored"]   for x in promoted_stats) / len(promoted_stats)
                avg_c = sum(x["avg_conceded"] for x in promoted_stats) / len(promoted_stats)
                result = round(avg_s, 4), round(avg_c, 4)
                self._promoted_cache[current_season] = result
                return result

        except Exception as e:
            logging.warning("get_promoted_baseline hiba: %s", e)

        self._promoted_cache[current_season] = (1.00, 1.55)
        return 1.00, 1.55

    def is_rookie(self, team: str, current_season: str = None) -> bool:
        """Igaz, ha a csapat nem szerepelt a PL-ben az előző szezonban."""
        if current_season is None:
            current_season = _current_season()
        safe = str(team).replace("'", "''")
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            logging.warning("is_rookie: nem értelmezhető szezon '%s'", current_season)
            return False
        try:
            df = self.db.execute_query(
                f"SELECT COUNT(*) AS cnt FROM matches "
                f"WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}') AND Season='{prev_season}'"
            )
            return (int(df.iloc[0]["cnt"]) if not df.empty else 0) == 0
        except Exception:
            return False


def _current_season() -> str:
    """Aktuális szezon 'ÉÉÉÉ/ÉÉÉÉ' formátumban. Júliustól új szezon."""
    now = datetime.datetime.now()
    return f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"


class PredictionEngine:
    """
    Az összes predikciós modell összefogója.

    Algoritmusok:
      - Poisson (Matematikai)
      - Logisztikus Regresszió
      - XGBoost
      - Hibrid (Profi): 30% XGBoost + 55% Logisztikus + 15% Poisson

    Feljutók: ROOKIE_ELO (1380) prior-t kapnak; a rolling stats fallback a modell belsejében kezeli a hiányzó adatot.
    """

    # CURRENT_SEASON property (nem osztályváltozó): szezoncserén átívelő futásnál
    # a befagyasztott változó a régi szezont használná
    @property
    def CURRENT_SEASON(self) -> str:
        return _current_season()

    HOME_ADVANTAGE      = 1.05
    ROOKIE_ELO          = PROMOTED_RATING
    LEAGUE_AVG_SCORED   = 1.40
    LEAGUE_AVG_CONCEDED = 1.40

    def __init__(self, db):
        self.db      = db
        self.poisson  = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb      = XGBoostModel(db)
        self.elo      = EloManager(db)
        self.rookie   = RookieTeamHandler(db)
        self.elo.build_history()

        # Az ML-modellek megosztják az engine Elo- és Poisson-példányát,
        # így az azonos (home, away, dátum) Poisson-számítás csak egyszer fut le
        self.logistic.elo_mgr = self.elo
        self.xgb.elo_mgr      = self.elo
        self.logistic.poisson = self.poisson
        self.xgb.poisson      = self.poisson

    def get_prediction(
        self, home_team: str, away_team: str,
        algorithm: str = "Poisson (Matematikai)", mode: str = "avg_goals", prediction_date: str = None,
    ) -> dict | None:
        """
        Előrejelzés készítése egy meccsre. Jövőbeli dátumnál a mai statisztikákat használja.
        Visszatér: dict a valószínűségekkel és fogadási piacokkal, vagy None.
        """
        today       = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date = prediction_date or today
        stats_date  = target_date if target_date <= today else today

        h_rook      = self.rookie.is_rookie(home_team, self.CURRENT_SEASON)
        a_rook      = self.rookie.is_rookie(away_team, self.CURRENT_SEASON)
        poisson_res = self._calc_poisson(home_team, away_team, h_rook, a_rook, stats_date)
        res         = None

        if algorithm == "Poisson (Matematikai)":
            res = poisson_res

        elif algorithm in ["Logisztikus Regresszió", "XGBoost", "Hibrid (Profi)"]:
            elo_h    = self.ROOKIE_ELO if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a    = self.ROOKIE_ELO if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {"h": elo_h, "a": elo_a}

            try:
                if algorithm == "Logisztikus Regresszió":
                    raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                    if raw is None:
                        # Fallback: Poisson + Elo-korrekció keveréke (nem vakon Poisson)
                        elo_diff  = elo_h - elo_a
                        elo_shift = elo_diff / 400 * 15
                        h_p = max(5.0, poisson_res.get("home_win_prob", 33.3) + elo_shift)
                        a_p = max(5.0, poisson_res.get("away_win_prob", 33.3) - elo_shift)
                        d_p = max(5.0, poisson_res.get("draw_prob",     33.3))
                        t   = h_p + d_p + a_p
                        raw = {
                            "home_win_prob": round(h_p / t * 100, 2),
                            "draw_prob":     round(d_p / t * 100, 2),
                            "away_win_prob": round(a_p / t * 100, 2),
                        }

                elif algorithm == "Hibrid (Profi)":
                    xgb_raw = self.xgb.predict(home_team, away_team, date=stats_date, elo_info=elo_info, poisson_result=poisson_res, season=self.CURRENT_SEASON)
                    log_raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                    if not xgb_raw: xgb_raw = poisson_res
                    if not log_raw: log_raw  = poisson_res

                    # Súlyok: 30% XGB + 55% Logisztikus + 15% Poisson
                    # Az értékek 0–100 skálán vannak → a súlyozott átlag is 0–100-on marad
                    w_xgb, w_log, w_poi = 0.30, 0.55, 0.15
                    h_p = w_xgb * xgb_raw.get("home_win_prob", 33.3) + w_log * log_raw.get("home_win_prob", 33.3) + w_poi * poisson_res.get("home_win_prob", 33.3)
                    d_p = w_xgb * xgb_raw.get("draw_prob",     33.3) + w_log * log_raw.get("draw_prob",     33.3) + w_poi * poisson_res.get("draw_prob",     33.3)
                    a_p = w_xgb * xgb_raw.get("away_win_prob", 33.3) + w_log * log_raw.get("away_win_prob", 33.3) + w_poi * poisson_res.get("away_win_prob", 33.3)

                    total = h_p + d_p + a_p
                    scale = 100.0 / total if total > 0 else 1.0
                    raw = {
                        "home_win_prob": round(h_p * scale, 2),
                        "draw_prob":     round(d_p * scale, 2),
                        "away_win_prob": round(a_p * scale, 2),
                        "home_exp":      poisson_res.get("home_exp", 1.2),
                        "away_exp":      poisson_res.get("away_exp", 1.2),
                    }

                    # Döntetlen szűrő (post-process):
                    # Ha Poisson egyik kimenete sem haladja meg a 36.5%-ot → döntetlen override.
                    # Backtest eredmény (2025/26, N=380): acc 51.05% → 52.11% (+1.06pp), 34 D-tipp, 44% precizitás
                    _poi_max = max(poisson_res.get("home_win_prob", 33.3), poisson_res.get("draw_prob", 33.3), poisson_res.get("away_win_prob", 33.3))
                    if _poi_max <= 36.5:
                        _h_orig = raw["home_win_prob"]
                        _a_orig = raw["away_win_prob"]
                        _ha_sum = _h_orig + _a_orig
                        _h_ratio = _h_orig / _ha_sum if _ha_sum > 0 else 0.5
                        _a_ratio = _a_orig / _ha_sum if _ha_sum > 0 else 0.5
                        _new_draw = min(max(raw["draw_prob"] + 15.0, 40.0), 60.0)
                        _remainder = 100.0 - _new_draw
                        _tot = _remainder * _h_ratio + _new_draw + _remainder * _a_ratio
                        raw["home_win_prob"] = round(_remainder * _h_ratio / _tot * 100, 2)
                        raw["draw_prob"]     = round(_new_draw / _tot * 100, 2)
                        raw["away_win_prob"] = round(_remainder * _a_ratio / _tot * 100, 2)

                else:
                    raw = self.xgb.predict(home_team, away_team, date=stats_date, elo_info=elo_info, poisson_result=poisson_res, season=self.CURRENT_SEASON)

                res = self._format_ml_result(raw, poisson_res)

            except Exception as e:
                logging.warning("ML predict hiba (%s): %s → Poisson fallback", algorithm, e)
                res = poisson_res

            if res is None:
                res = poisson_res

        if res:
            base_h_exp = poisson_res.get("home_exp", 1.2) if poisson_res else 1.2
            base_a_exp = poisson_res.get("away_exp", 1.2) if poisson_res else 1.2
            total_exp  = base_h_exp + base_a_exp

            if algorithm != "Poisson (Matematikai)":
                h_prob   = res.get("home_win_prob", 33.3)
                a_prob   = res.get("away_win_prob", 33.3)
                prob_sum = h_prob + a_prob
                if prob_sum > 0:
                    home_exp = total_exp * (h_prob / prob_sum)
                    away_exp = total_exp * (a_prob / prob_sum)
                else:
                    home_exp, away_exp = base_h_exp, base_a_exp
            else:
                home_exp, away_exp = base_h_exp, base_a_exp

            res["home_exp"] = max(0.1, round(home_exp, 2))
            res["away_exp"] = max(0.1, round(away_exp, 2))

            if home_exp > 0 or away_exp > 0:
                res["extended"] = build_extended_markets(
                    res["home_exp"], res["away_exp"],
                    db=self.db, home_team=home_team, away_team=away_team, date=stats_date,
                )

        return res

    def _calc_poisson(self, home_team, away_team, h_rook, a_rook, stats_date) -> dict | None:
        """Poisson-predikció. Feljutó esetén baseline értékeket kever a hiányzó PL-előzmény helyett."""
        if not h_rook and not a_rook:
            res = self.poisson.calculate(home_team, away_team, season=self.CURRENT_SEASON, up_to_date=stats_date)
            if res is None:
                scored, conceded = self.rookie.get_relegated_baseline(self.CURRENT_SEASON)
                res = self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, conceded)
            return res

        scored, conceded = self.rookie.get_promoted_baseline(self.CURRENT_SEASON)

        if h_rook and a_rook:
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, scored)

        if h_rook:
            a_att, _ = self.poisson._get_weighted_stats(away_team, False, self.CURRENT_SEASON, stats_date)
            l_avg_h, l_avg_a = self.poisson._get_league_means(self.CURRENT_SEASON, stats_date)
            l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
            # Az újonc hazai védelme gyenge → conceded az h_def proxy (több gólt kap)
            lambda_away = max(min((a_att / l_avg_a) * (conceded / l_avg_h) * l_avg_a, 6.0), 0.1)
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, lambda_away)

        h_att, _ = self.poisson._get_weighted_stats(home_team, True, self.CURRENT_SEASON, stats_date)
        l_avg_h, l_avg_a = self.poisson._get_league_means(self.CURRENT_SEASON, stats_date)
        l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
        # Az újonc vendég védelme gyenge → conceded az a_def proxy (hazai csapat több gólt lő)
        lambda_home = max(min((h_att / l_avg_h) * (conceded / l_avg_a) * l_avg_h * self.HOME_ADVANTAGE, 6.0), 0.1)
        return self.poisson.calculate_with_prior(home_team, away_team, lambda_home, scored)

    def _format_ml_result(self, raw: dict, poisson_res: dict = None) -> dict | None:
        """ML-modell nyers kimenetét egységes formátumba hozza; a lambdákat mindig Poissonból veszi."""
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
            "matrix":        None,
        }