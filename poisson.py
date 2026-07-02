import numpy as np
import pandas as pd
from scipy.stats import poisson

class PoissonModel:
    def __init__(self, db):
        self.db = db
        self.alpha = 0.0035 
        self.rho = -0.11

    def calculate_with_prior(self, home_team, away_team, b_scored, b_conceded):
        """Kézi prior értékekkel számol az újonc csapatoknál."""
        lambda_home = b_scored
        lambda_away = b_conceded
        return self._generate_poisson_result(lambda_home, lambda_away)

    def _generate_poisson_result(self, lambda_home, lambda_away):
        max_g = 7
        home_probs = [poisson.pmf(i, lambda_home) for i in range(max_g)]
        away_probs = [poisson.pmf(i, lambda_away) for i in range(max_g)]
        matrix = np.outer(home_probs, away_probs)

        def tau(x, y, lam_h, lam_a, rho):
            if x == 0 and y == 0: return 1 - (lam_h * lam_a * rho)
            if x == 1 and y == 0: return 1 + (lam_a * rho)
            if x == 0 and y == 1: return 1 + (lam_h * rho)
            if x == 1 and y == 1: return 1 - rho
            return 1

        for i in range(2):
            for j in range(2):
                matrix[i, j] *= tau(i, j, lambda_home, lambda_away, self.rho)

        matrix /= matrix.sum()
        
        return {
            'home_exp': round(lambda_home, 2),
            'away_exp': round(lambda_away, 2),
            'home_win_prob': round(np.sum(np.tril(matrix, -1)) * 100, 2),
            'draw_prob': round(np.sum(np.diag(matrix)) * 100, 2),
            'away_win_prob': round(np.sum(np.triu(matrix, 1)) * 100, 2),
            'matrix': matrix
        }

    def _get_weighted_stats(self, team, is_home, season, up_to_date):
        safe_team = team.replace("'", "''")
        # Ha megvan adva vágási dátum, az azelőtti utolsó 15 meccset nézzük (szezonhatártól függetlenül)
        query = f"""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, HxG, AxG 
            FROM matches 
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
        """
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"
        query += " ORDER BY Date DESC LIMIT 15"
        
        df = self.db.con.execute(query).df()
        if df.empty:
            return 1.0, 1.0 # Alapértelmezett csak akkor, ha tényleg egyáltalán nincs adat

        df['Date'] = pd.to_datetime(df['Date'])
        ref_date = pd.to_datetime(up_to_date) if up_to_date else df['Date'].max()
        df['days_ago'] = (ref_date - df['Date']).dt.days
        df['weight'] = np.exp(-self.alpha * df['days_ago'])

        h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
        a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'

        home_games = df[df['HomeTeam'] == team]
        away_games = df[df['AwayTeam'] == team]

        if is_home:
            att = (home_games[h_col] * home_games['weight']).sum() / home_games['weight'].sum() if not home_games.empty else 1.2
            def_ = (home_games[a_col] * home_games['weight']).sum() / home_games['weight'].sum() if not home_games.empty else 0.9
        else:
            att = (away_games[a_col] * away_games['weight']).sum() / away_games['weight'].sum() if not away_games.empty else 1.1
            def_ = (away_games[h_col] * away_games['weight']).sum() / away_games['weight'].sum() if not away_games.empty else 1.0
        return att, def_

    def _get_league_means(self, season, up_to_date):
        query = f"SELECT Date, FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{season}'"
        if up_to_date: query += f" AND Date <= '{up_to_date}'"
        df = self.db.con.execute(query).df()
        if df.empty: return 1.5, 1.2

        df['Date'] = pd.to_datetime(df['Date'])
        ref_date = pd.to_datetime(up_to_date) if up_to_date else df['Date'].max()
        df['weight'] = np.exp(-self.alpha * (ref_date - df['Date']).dt.days)

        h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
        a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'

        return (df[h_col] * df['weight']).sum() / df['weight'].sum(), (df[a_col] * df['weight']).sum() / df['weight'].sum()

    def calculate(self, home_team, away_team, mode='avg_goals', season='2025/2026', up_to_date=None):
        l_avg_h, l_avg_a = self._get_league_means(season, up_to_date)
        h_att, h_def = self._get_weighted_stats(home_team, True, season, up_to_date)
        a_att, a_def = self._get_weighted_stats(away_team, False, season, up_to_date)

        lambda_home = (h_att / l_avg_h) * (a_def / l_avg_a) * l_avg_h
        lambda_away = (a_att / l_avg_a) * (h_def / l_avg_h) * l_avg_a

        return self._generate_poisson_result(lambda_home, lambda_away)