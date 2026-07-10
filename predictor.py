import datetime
import math
import numpy as np
from models.poisson import PoissonModel
from models.logistic import LogisticModel
from models.elo import EloManager
from models.xgboost import XGBoostModel

def _poisson_pmf(k, lam):
    if lam is None or lam <= 0:
        lam = 0.01
    return (lam ** k) * math.exp(-lam) / math.factorial(k)

def build_extended_markets(home_exp, away_exp, max_goals=6):
    matrix = [
        [_poisson_pmf(h, home_exp) * _poisson_pmf(a, away_exp)
         for a in range(max_goals + 1)]
        for h in range(max_goals + 1)
    ]
    total = sum(sum(row) for row in matrix)
    if total > 0:
        matrix = [[v / total for v in row] for row in matrix]

    flat = [
        ((h, a), matrix[h][a])
        for h in range(max_goals + 1)
        for a in range(max_goals + 1)
    ]
    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [
        {"score": f"{h}-{a}", "prob": round(p * 100, 1)}
        for (h, a), p in flat[:5]
    ]

    btts_yes = sum(
        matrix[h][a]
        for h in range(1, max_goals + 1)
        for a in range(1, max_goals + 1)
    )
    over_under = {}
    for line in [1.5, 2.5, 3.5]:
        under = sum(
            matrix[h][a]
            for h in range(max_goals + 1)
            for a in range(max_goals + 1)
            if h + a < line
        )
        over_under[str(line)] = {
            "over":  round((1 - under) * 100, 1),
            "under": round(under * 100, 1)
        }

    return {
        "top_scores": top_scores,
        "btts_yes":   round(btts_yes * 100, 1),
        "btts_no":    round((1 - btts_yes) * 100, 1),
        "over_under": over_under
    }

# ══════════════════════════════════════════════════════════════════
#  Újonc-csapat kezelő
# ══════════════════════════════════════════════════════════════════
class RookieTeamHandler:
    def __init__(self, db):
        self.db = db

    def get_relegated_baseline(self):
        query = """
        WITH last_season AS (SELECT MAX(Season) AS max_s FROM matches),
        all_results AS (
            SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
            FROM matches WHERE Season = (SELECT max_s FROM last_season)
            UNION ALL
            SELECT AwayTeam AS Team, FTAG AS GF, FTHG AS GA
            FROM matches WHERE Season = (SELECT max_s FROM last_season)
        ),
        team_stats AS (
            SELECT Team,
                SUM(GF)  AS total_gf,
                SUM(GA)  AS total_ga,
                COUNT(*) AS mp,
                SUM(CASE WHEN GF > GA THEN 3 WHEN GF = GA THEN 1 ELSE 0 END) AS pts
            FROM all_results
            GROUP BY Team
        )
        SELECT
            (total_gf * 1.0 / mp) AS avg_s,
            (total_ga * 1.0 / mp) AS avg_c
        FROM team_stats
        ORDER BY pts ASC
        LIMIT 1
        """
        try:
            df = self.db.con.execute(query).df()
            if not df.empty:
                return float(df.iloc[0]['avg_s']), float(df.iloc[0]['avg_c'])
        except Exception as e:
            print(f"⚠️ get_relegated_baseline hiba: {e}")
        return 0.9, 1.6

    def get_promoted_baseline(self, current_season: str = '2026/2027'):
        try:
            parts = current_season.split('/')
            y0, y1 = int(parts[0]), int(parts[1])
            seasons_to_check = [f"{y0-i}/{y1-i}" for i in range(1, 4)]

            promoted_stats = []
            for season in seasons_to_check:
                prev_parts  = season.split('/')
                prev_season = f"{int(prev_parts[0])-1}/{int(prev_parts[1])-1}"

                cur_teams_df = self.db.con.execute(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{season}' "
                    f"UNION SELECT DISTINCT AwayTeam FROM matches WHERE Season='{season}'"
                ).df()
                prev_teams_df = self.db.con.execute(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{prev_season}' "
                    f"UNION SELECT DISTINCT AwayTeam FROM matches WHERE Season='{prev_season}'"
                ).df()

                cur_set  = set(cur_teams_df['t'].tolist())
                prev_set = set(prev_teams_df['t'].tolist())
                rookies  = cur_set - prev_set

                if not rookies:
                    continue

                safe_list = ",".join([f"'{t.replace(chr(39), chr(39)*2)}'" for t in rookies])
                df = self.db.con.execute(f"""
                    SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
                    FROM matches WHERE Season='{season}' AND HomeTeam IN ({safe_list})
                    UNION ALL
                    SELECT AwayTeam, FTAG, FTHG
                    FROM matches WHERE Season='{season}' AND AwayTeam IN ({safe_list})
                """).df()

                if not df.empty:
                    promoted_stats.append({
                        'avg_scored':   df['GF'].mean(),
                        'avg_conceded': df['GA'].mean()
                    })

            if promoted_stats:
                avg_s = sum(x['avg_scored']   for x in promoted_stats) / len(promoted_stats)
                avg_c = sum(x['avg_conceded'] for x in promoted_stats) / len(promoted_stats)
                print(f"📊 Feljutó baseline ({len(promoted_stats)} szezon alapján): "
                      f"lő={avg_s:.3f}, kap={avg_c:.3f}")
                return round(avg_s, 4), round(avg_c, 4)

        except Exception as e:
            print(f"⚠️ get_promoted_baseline hiba: {e}")

        print("📊 Feljutó baseline: empirikus fallback (1.00 / 1.55)")
        return 1.00, 1.55

    def is_rookie(self, team: str, current_season: str = '2026/2027') -> bool:
        safe = team.replace("'", "''")
        try:
            parts       = current_season.split('/')
            prev_season = f"{int(parts[0])-1}/{int(parts[1])-1}"
        except Exception:
            prev_season = '2025/2026'

        try:
            row = self.db.con.execute(
                f"SELECT COUNT(*) FROM matches "
                f"WHERE (HomeTeam = '{safe}' OR AwayTeam = '{safe}') "
                f"AND Season = '{prev_season}'"
            ).fetchone()
            return (row[0] if row else 0) == 0
        except Exception:
            return False

# ══════════════════════════════════════════════════════════════════
#  Fő predikciós motor
# ══════════════════════════════════════════════════════════════════
class PredictionEngine:
    CURRENT_SEASON  = '2026/2027'
    HOME_ADVANTAGE  = 1.05
    ROOKIE_ELO      = 1350.0
    LEAGUE_AVG_SCORED   = 1.40
    LEAGUE_AVG_CONCEDED = 1.40

    def __init__(self, db):
        self.db      = db
        self.poisson = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb     = XGBoostModel(db)
        self.elo     = EloManager(db)
        self.rookie  = RookieTeamHandler(db)

        print("📈 Elo-történelem felépítése...")
        self.elo.build_history()

        self.logistic.elo_mgr = self.elo
        self.xgb.elo_mgr      = self.elo

    # ──────────────────────────────────────────────────────────────
    #  Fő predikciós metódus
    # ──────────────────────────────────────────────────────────────
    def get_prediction(
        self,
        home_team,
        away_team,
        algorithm='Poisson (Matematikai)',
        mode='avg_goals',
        prediction_date=None
    ):
        today       = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date = prediction_date or today
        stats_date  = target_date if target_date <= today else today

        h_rook = self.rookie.is_rookie(home_team, self.CURRENT_SEASON)
        a_rook = self.rookie.is_rookie(away_team, self.CURRENT_SEASON)

        poisson_res = self._calc_poisson(
            home_team, away_team, h_rook, a_rook, stats_date
        )

        res = None
        if algorithm == 'Poisson (Matematikai)':
            res = poisson_res

        elif algorithm in ['Logisztikus Regresszió', 'XGBoost', 'XGBoost (Béta)', 'Hibrid (Profi)']:
            elo_h = self.ROOKIE_ELO if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a = self.ROOKIE_ELO if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {'h': elo_h, 'a': elo_a}

            if (h_rook or a_rook) and algorithm == 'Logisztikus Regresszió':
                res = poisson_res
            else:
                try:
                    if algorithm == 'Logisztikus Regresszió':
                        raw = self.logistic.predict(
                            home_team, away_team,
                            date=stats_date,
                            elo_info=elo_info
                        )
                        
                    # ----------------- HIBRID LOGIKA BEÉPÍTÉSE -----------------
                    elif algorithm == 'Hibrid (Profi)':
                        xgb_raw = self.xgb.predict(home_team, away_team, date=stats_date, elo_info=elo_info, poisson_result=poisson_res)
                        
                        if h_rook or a_rook:
                            log_raw = poisson_res 
                        else:
                            log_raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                            
                        if not xgb_raw: xgb_raw = poisson_res
                        if not log_raw: log_raw = poisson_res
                        
                        w_xgb, w_log, w_poi = 0.50, 0.30, 0.20
                        
                        h_p = (w_xgb * xgb_raw.get('home_win_prob', 33.3)) + (w_log * log_raw.get('home_win_prob', 33.3)) + (w_poi * poisson_res.get('home_win_prob', 33.3))
                        d_p = (w_xgb * xgb_raw.get('draw_prob', 33.3)) + (w_log * log_raw.get('draw_prob', 33.3)) + (w_poi * poisson_res.get('draw_prob', 33.3))
                        a_p = (w_xgb * xgb_raw.get('away_win_prob', 33.3)) + (w_log * log_raw.get('away_win_prob', 33.3)) + (w_poi * poisson_res.get('away_win_prob', 33.3))
                        
                        total = h_p + d_p + a_p
                        
                        raw = {
                            'home_win_prob': (h_p / total) * 100 if total > 0 else 33.3,
                            'draw_prob':     (d_p / total) * 100 if total > 0 else 33.3,
                            'away_win_prob': (a_p / total) * 100 if total > 0 else 33.3,
                            'home_exp': poisson_res.get('home_exp', 1.2),
                            'away_exp': poisson_res.get('away_exp', 1.2)
                        }
                        print(f"🧬 Hibrid mix: H:{raw['home_win_prob']:.1f}% D:{raw['draw_prob']:.1f}% A:{raw['away_win_prob']:.1f}%")
                    # -----------------------------------------------------------

                    else:
                        raw = self.xgb.predict(
                            home_team, away_team,
                            date=stats_date,
                            elo_info=elo_info,
                            poisson_result=poisson_res
                        )
                        
                    res = self._format_ml_result(raw, poisson_res)
                    
                    if h_rook or a_rook:
                        print(f"🆕 Újonc meccs {algorithm}-tal: Elo H={elo_h:.0f} A={elo_a:.0f}")
                except Exception as e:
                    print(f"⚠️ ML predict hiba ({algorithm}): {e}")
                    res = poisson_res

            if res is None:
                res = poisson_res

        if res:
            home_exp = poisson_res.get('home_exp', 1.2) if poisson_res else 1.2
            away_exp = poisson_res.get('away_exp', 1.2) if poisson_res else 1.2
            res['home_exp'] = home_exp
            res['away_exp'] = away_exp
            if home_exp > 0 or away_exp > 0:
                res['extended'] = build_extended_markets(home_exp, away_exp)

        return res

    def _calc_poisson(self, home_team, away_team, h_rook, a_rook, stats_date):
        if not h_rook and not a_rook:
            res = self.poisson.calculate(
                home_team, away_team,
                season=self.CURRENT_SEASON,
                up_to_date=stats_date
            )
            if res is None:
                scored, conceded = self.rookie.get_relegated_baseline()
                res = self.poisson.calculate_with_prior(
                    home_team, away_team,
                    scored * self.HOME_ADVANTAGE, conceded
                )
            return res

        scored, conceded = self.rookie.get_promoted_baseline(self.CURRENT_SEASON)

        if h_rook and a_rook:
            lambda_home = scored * self.HOME_ADVANTAGE
            lambda_away = scored
            return self.poisson.calculate_with_prior(
                home_team, away_team, lambda_home, lambda_away
            )

        if h_rook:
            lambda_home = scored * self.HOME_ADVANTAGE
            ref_res = self.poisson.calculate(
                away_team, away_team,
                season=self.CURRENT_SEASON,
                up_to_date=stats_date
            )
            if ref_res:
                lambda_away = ref_res.get('away_exp', conceded)
            else:
                lambda_away = conceded
            return self.poisson.calculate_with_prior(
                home_team, away_team, lambda_home, lambda_away
            )

        ref_res = self.poisson.calculate(
            home_team, home_team,
            season=self.CURRENT_SEASON,
            up_to_date=stats_date
        )
        if ref_res:
            lambda_home = ref_res.get('home_exp', conceded * self.HOME_ADVANTAGE)
        else:
            lambda_home = conceded * self.HOME_ADVANTAGE
        lambda_away = scored
        return self.poisson.calculate_with_prior(
            home_team, away_team, lambda_home, lambda_away
        )

    def _format_ml_result(self, raw, poisson_res=None):
        if not raw:
            return None
        home_exp = (poisson_res or {}).get('home_exp', raw.get('home_exp', 1.2))
        away_exp = (poisson_res or {}).get('away_exp', raw.get('away_exp', 1.2))
        return {
            'home_exp':      home_exp,
            'away_exp':      away_exp,
            'home_win_prob': raw.get('home_win_prob', 33.3),
            'draw_prob':     raw.get('draw_prob',     33.3),
            'away_win_prob': raw.get('away_win_prob', 33.3),
            'matrix':        None
        }