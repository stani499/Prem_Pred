import numpy as np
import pandas as pd
from scipy.stats import poisson


class PoissonModel:
    def __init__(self, db):
        self.db = db
        self.alpha = 0.0035   # Időbeli súlyozás (exponenciális decay)
        self.rho = -0.11      # Dixon-Coles korrekcióhoz

        # Helyszín-súlyok: a vendég meccsek kisebb súlyt kapnak
        # egy hazai predikciónál (és fordítva)
        self.HOME_WEIGHT = 1.0
        self.AWAY_WEIGHT = 0.85

    # ──────────────────────────────────────────────────────────────
    #  Belső Poisson-számítás
    # ──────────────────────────────────────────────────────────────
    def calculate_with_prior(self, home_team, away_team, lambda_home, lambda_away):
        lambda_home = max(float(lambda_home), 0.3)
        lambda_away = max(float(lambda_away), 0.3)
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

        matrix_sum = matrix.sum()
        if matrix_sum > 0:
            matrix /= matrix_sum

        return {
            'home_exp':      round(lambda_home, 2),
            'away_exp':      round(lambda_away, 2),
            'home_win_prob': round(np.sum(np.tril(matrix, -1)) * 100, 2),
            'draw_prob':     round(np.sum(np.diag(matrix)) * 100, 2),
            'away_win_prob': round(np.sum(np.triu(matrix, 1)) * 100, 2),
            'matrix':        matrix
        }

    # ──────────────────────────────────────────────────────────────
    #  Súlyozott csapatstatisztikák (FIX: helyszín-súlyozással)
    # ──────────────────────────────────────────────────────────────
    def _get_weighted_stats(self, team, is_home, season, up_to_date):
        """
        Az összes elérhető meccset (max 15) veszi figyelembe,
        de a nem-elsődleges helyszínű meccsek kisebb súlyt kapnak.
        Ez sokkal stabilabb becslést ad, mint csak a hazai/vendég meccseket nézni.
        """
        safe_team = team.replace("'", "''")

        # Explicit league_avg kérés kezelése
        if team.startswith('_') and team.endswith('_'):
            return 1.0, 1.0

        query = f"""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, HxG, AxG
            FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
        """
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"
        query += " ORDER BY Date DESC LIMIT 15"

        df = self.db.execute_query(query)

        if df.empty:
            return 1.0, 1.0

        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        ref_date = pd.to_datetime(up_to_date) if up_to_date else df['Date'].max()
        df['days_ago'] = (ref_date - df['Date']).dt.days
        df['time_weight'] = np.exp(-self.alpha * df['days_ago'])

        h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
        a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'

        # Helyszín-súly: ha hazai predikció, a hazai meccsek fontosabbak és fordítva
        df['loc_weight'] = df.apply(
            lambda r: (
                self.HOME_WEIGHT if r['HomeTeam'] == team
                else self.AWAY_WEIGHT
            ) if is_home else (
                self.AWAY_WEIGHT if r['HomeTeam'] == team
                else self.HOME_WEIGHT
            ),
            axis=1
        )
        df['w'] = df['time_weight'] * df['loc_weight']
        total_w = df['w'].sum()

        if total_w == 0:
            return 1.0, 1.0

        # Támadó (gólszerzés) és védekező (gólengedés) stat minden meccsből
        df['scored'] = df.apply(
            lambda r: r[h_col] if r['HomeTeam'] == team else r[a_col], axis=1
        )
        df['conceded'] = df.apply(
            lambda r: r[a_col] if r['HomeTeam'] == team else r[h_col], axis=1
        )

        att  = (df['scored']   * df['w']).sum() / total_w
        def_ = (df['conceded'] * df['w']).sum() / total_w

        return float(att), float(def_)

    # ──────────────────────────────────────────────────────────────
    #  Liga-átlagok
    # ──────────────────────────────────────────────────────────────
    def _get_league_means(self, season, up_to_date):
        query = f"SELECT Date, FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{season}'"
        if up_to_date:
            query += f" AND Date <= '{up_to_date}'"

        df = self.db.execute_query(query)

        if df.empty:
            return self._prev_season_means(season)

        if len(df) < 30:
            prev_h, prev_a = self._prev_season_means(season)
            df = df.copy()
            df['Date'] = pd.to_datetime(df['Date'])
            ref_date = pd.to_datetime(up_to_date) if up_to_date else df['Date'].max()
            df['weight'] = np.exp(-self.alpha * (ref_date - df['Date']).dt.days)
            h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
            a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'
            curr_h = (df[h_col] * df['weight']).sum() / df['weight'].sum()
            curr_a = (df[a_col] * df['weight']).sum() / df['weight'].sum()
            w_curr = min(len(df) / 10.0, 1.0)
            w_prev = 1.0 - w_curr
            return (
                round(w_curr * curr_h + w_prev * prev_h, 4),
                round(w_curr * curr_a + w_prev * prev_a, 4)
            )

        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        ref_date = pd.to_datetime(up_to_date) if up_to_date else df['Date'].max()
        df['weight'] = np.exp(-self.alpha * (ref_date - df['Date']).dt.days)

        h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
        a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'

        return (
            (df[h_col] * df['weight']).sum() / df['weight'].sum(),
            (df[a_col] * df['weight']).sum() / df['weight'].sum()
        )

    def _prev_season_means(self, current_season):
        try:
            parts = current_season.split('/')
            prev = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
            df = self.db.execute_query(
                f"SELECT FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{prev}'"
            )
            if not df.empty:
                h_col = 'HxG' if df['HxG'].notnull().any() else 'FTHG'
                a_col = 'AxG' if df['AxG'].notnull().any() else 'FTAG'
                return float(df[h_col].mean()), float(df[a_col].mean())
        except Exception:
            pass
        return 1.5, 1.2

    # ──────────────────────────────────────────────────────────────
    #  Fő számítás
    # ──────────────────────────────────────────────────────────────
    def calculate(self, home_team, away_team, mode='avg_goals',
                  season='2025/2026', up_to_date=None):
        # Explicit league_avg fallback – ne menjen az adatbázisba
        if home_team.startswith('_') or away_team.startswith('_'):
            return None

        l_avg_h, l_avg_a = self._get_league_means(season, up_to_date)
        h_att, h_def = self._get_weighted_stats(home_team, True,  season, up_to_date)
        a_att, a_def = self._get_weighted_stats(away_team, False, season, up_to_date)

        l_avg_h = max(l_avg_h, 0.1)
        l_avg_a = max(l_avg_a, 0.1)

        lambda_home = (h_att / l_avg_h) * (a_def / l_avg_a) * l_avg_h
        lambda_away = (a_att / l_avg_a) * (h_def / l_avg_h) * l_avg_a

        lambda_home = max(min(lambda_home, 6.0), 0.1)
        lambda_away = max(min(lambda_away, 6.0), 0.1)

        return self._generate_poisson_result(lambda_home, lambda_away)