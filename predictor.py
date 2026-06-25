import datetime 
from models.poisson import PoissonModel
from models.logistic import LogisticModel 
from models.elo import EloManager
from models.xgboost import XGBoostModel # ÚJ IMPORT

class PredictionEngine:
    def __init__(self, db):
        self.db = db
        self.poisson = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb = XGBoostModel(db) # XGBoost példányosítása

        self.elo = EloManager(db)

    def get_prediction(self, home_team, away_team, algorithm='Poisson (Matematikai)', mode='avg_goals', prediction_date=None):
        if prediction_date is None:
            target_date = datetime.datetime.now().strftime('%Y-%m-%d')
        else:
            target_date = prediction_date

        elo_h = self.elo.get_rating(home_team, date=target_date)
        elo_a = self.elo.get_rating(away_team, date=target_date)

        # --- POISSON ---
        if algorithm == 'Poisson (Matematikai)':
            return self.poisson.calculate(home_team, away_team, mode, up_to_date=target_date)
            
        # --- LOGISZTIKUS ---
        elif algorithm == 'Logisztikus Regresszió':
            res = self.logistic.predict(
                home_team, 
                away_team, 
                date=target_date, 
                elo_info={'h': elo_h, 'a': elo_a}
            )
            return self._format_ml_result(res)

        # --- XGBOOST (ÚJ RÉSZ) ---
        elif algorithm == 'XGBoost' or algorithm == 'XGBoost (Béta)':
            res = self.xgb.predict(
                home_team, 
                away_team, 
                date=target_date,
                elo_info={'h': elo_h, 'a': elo_a}
            )
            return self._format_ml_result(res)
            
        return self._get_empty_result()

    def _format_ml_result(self, res):
        if res:
            return {
                'home_exp': res.get('home_exp', 0.0),
                'away_exp': res.get('away_exp', 0.0),
                'home_win_prob': res['home_win_prob'], 
                'draw_prob': res['draw_prob'],
                'away_win_prob': res['away_win_prob'],
                'matrix': None
            }
        return self._get_empty_result()

    def _get_empty_result(self):
        return {
            'home_exp': 0.0, 'away_exp': 0.0,
            'home_win_prob': 0.0, 'draw_prob': 0.0, 'away_win_prob': 0.0,
            'matrix': None
        }