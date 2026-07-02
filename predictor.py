import datetime
import math
import numpy as np
from models.poisson import PoissonModel
from models.logistic import LogisticModel
from models.elo import EloManager
from models.xgboost import XGBoostModel

def _poisson_pmf(k, lam):
    if lam is None or lam <= 0: lam = 0.01
    return (lam ** k) * math.exp(-lam) / math.factorial(k)

def build_extended_markets(home_exp, away_exp, max_goals=6):
    matrix = [[_poisson_pmf(h, home_exp) * _poisson_pmf(a, away_exp) for a in range(max_goals + 1)] for h in range(max_goals + 1)]
    total = sum(sum(row) for row in matrix)
    if total > 0: matrix = [[v / total for v in row] for row in matrix]

    flat = [((h, a), matrix[h][a]) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": f"{h}-{a}", "prob": round(p * 100, 1)} for (h, a), p in flat[:5]]

    btts_yes = sum(matrix[h][a] for h in range(1, max_goals + 1) for a in range(1, max_goals + 1))
    over_under = {}
    for line in [1.5, 2.5, 3.5]:
        under = sum(matrix[h][a] for h in range(max_goals + 1) for a in range(max_goals + 1) if h + a < line)
        over_under[str(line)] = {"over": round((1 - under) * 100, 1), "under": round(under * 100, 1)}

    return {"top_scores": top_scores, "btts_yes": round(btts_yes * 100, 1), "btts_no": round((1 - btts_yes) * 100, 1), "over_under": over_under}

class RookieTeamHandler:
    def __init__(self, db):
        self.db = db

    def get_relegated_baseline(self):
        query = """
        WITH last_season AS (SELECT MAX(Season) as max_s FROM matches),
        stats AS (
            SELECT Team, SUM(GF) as GF, SUM(GA) as GA, COUNT(*) as MP
            FROM (SELECT HomeTeam as Team, FTHG as GF, FTAG as GA FROM matches WHERE Season = (SELECT max_s FROM last_season)
                  UNION ALL SELECT AwayTeam as Team, FTAG as GF, FTHG as GA FROM matches WHERE Season = (SELECT max_s FROM last_season))
            GROUP BY Team
        )
        SELECT (GF*1.0/MP) as avg_s, (GA*1.0/MP) as avg_c FROM stats 
        ORDER BY (SUM(CASE WHEN GF>GA THEN 3 WHEN GF=GA THEN 1 ELSE 0 END)) DESC LIMIT 1 OFFSET 17
        """
        try:
            df = self.db.con.execute(query).df()
            if not df.empty: return float(df.iloc[0]['avg_s']), float(df.iloc[0]['avg_c'])
        except Exception: pass
        return 1.0, 1.7

    def is_rookie(self, team: str) -> bool:
        safe = team.replace("'", "''")
        row = self.db.con.execute(f"SELECT COUNT(*) FROM matches WHERE HomeTeam='{safe}' OR AwayTeam='{safe}'").fetchone()
        return (row[0] if row else 0) == 0

class PredictionEngine:
    def __init__(self, db):
        self.db = db
        self.poisson = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb = XGBoostModel(db)
        self.elo = EloManager(db)
        self.rookie = RookieTeamHandler(db)

    def get_prediction(self, home_team, away_team, algorithm='Poisson (Matematikai)', mode='avg_goals', prediction_date=None):
        today = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date = prediction_date or today
        # Ha a meccs dátuma a jövőben van, a statisztikákat a mai napig számítjuk
        stats_date = target_date if target_date <= today else today

        h_rook = self.rookie.is_rookie(home_team)
        a_rook = self.rookie.is_rookie(away_team)

        # Poisson mindig fut – adja a várható gólokat (home_exp, away_exp)
        poisson_res = self.poisson.calculate(home_team, away_team, up_to_date=stats_date)
        if poisson_res is None:
            s, c = self.rookie.get_relegated_baseline()
            poisson_res = self.poisson.calculate_with_prior(home_team, away_team, s, c)

        res = None
        if algorithm == 'Poisson (Matematikai)':
            res = poisson_res

        elif algorithm in ['Logisztikus Regresszió', 'XGBoost', 'XGBoost (Béta)']:
            elo_h = 1380.0 if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a = 1380.0 if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {'h': elo_h, 'a': elo_a}

            try:
                if algorithm == 'Logisztikus Regresszió':
                    raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                else:
                    raw = self.xgb.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                res = self._format_ml_result(raw, poisson_res)
            except Exception:
                res = None

            if res is None:
                res = poisson_res

        # Kiterjesztett piacok – mindig a Poisson home_exp/away_exp alapján
        if res:
            home_exp = poisson_res['home_exp'] if poisson_res else res.get('home_exp', 1.2)
            away_exp = poisson_res['away_exp'] if poisson_res else res.get('away_exp', 1.2)
            res['home_exp'] = home_exp
            res['away_exp'] = away_exp
            if home_exp > 0 or away_exp > 0:
                res['extended'] = build_extended_markets(home_exp, away_exp)

        return res

    def _format_ml_result(self, raw, poisson_res=None):
        if not raw: return None
        # home_exp/away_exp a Poisson modellből jön – az ML modellek csak valószínűséget adnak
        home_exp = (poisson_res or {}).get('home_exp', raw.get('home_exp', 1.2))
        away_exp = (poisson_res or {}).get('away_exp', raw.get('away_exp', 1.2))
        return {
            'home_exp': home_exp,
            'away_exp': away_exp,
            'home_win_prob': raw.get('home_win_prob', 33.3),
            'draw_prob': raw.get('draw_prob', 33.3),
            'away_win_prob': raw.get('away_win_prob', 33.3),
            'matrix': None
        }