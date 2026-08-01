"""
poisson.py – Dixon-Coles korrekciójú Poisson-modell Premier League meccsekhez.

Működése:
  - Exponenciálisan súlyozott csapatstatisztikák (régebbi meccsek kevesebbet számítanak)
  - Helyszín-súlyozás: hazai/vendég meccsek eltérő súlyt kapnak a predikció irányától függően
  - Dixon-Coles korrekcióval pontosítja a 0-0, 1-0, 0-1, 1-1 végeredményeket
  - Liga-átlaghoz normalizált támadó/védekező erő alapján számol várható gólokat
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


def is_promoted_team(db, team: str, season: str) -> bool:
    """
    Igaz, ha a csapat az előző PL szezonban egyetlen mérkőzésen sem szerepelt.
    Ez a kanonikus implementáció – Poisson, Logisztikus és XGBoost mind ezt hívja.
    """
    parts       = season.split("/")
    prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
    safe_team   = team.replace("'", "''")
    df = db.execute_query(f"""
        SELECT COUNT(*) as cnt FROM matches
        WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
          AND Season = '{prev_season}'
    """)
    if df.empty:
        return True
    return int(df.iloc[0]["cnt"]) == 0


TIME_DECAY_ALPHA   = 0.0035
DIXON_COLES_RHO    = -0.18
HOME_LOCATION_W    = 1.0
AWAY_LOCATION_W    = 0.85
MAX_GOALS          = 7
LAMBDA_MIN         = 0.1
LAMBDA_MAX         = 6.0
LEAGUE_FALLBACK_H  = 1.5
LEAGUE_FALLBACK_A  = 1.2
RECENT_MATCH_LIMIT = 15
MIN_MATCHES_BLEND  = 30  # ez alatt az előző szezon adataival keverünk


class PoissonModel:
    """Poisson-alapú meccs-eredmény előrejelző Dixon-Coles korrekcióval."""

    def __init__(self, db):
        self.db          = db
        self.alpha       = TIME_DECAY_ALPHA
        self.rho         = DIXON_COLES_RHO
        self.HOME_WEIGHT = HOME_LOCATION_W
        self.AWAY_WEIGHT = AWAY_LOCATION_W
        self._cache: dict = {}

    def calculate(
        self,
        home_team: str,
        away_team: str,
        mode: str = "avg_goals",
        season: str = "2025/2026",
        up_to_date: str | None = None,
    ) -> dict | None:
        """
        Kiszámítja a meccs kimenetelének valószínűségeit.
        Visszatér: dict (home_win_prob, draw_prob, away_win_prob, home_exp, away_exp, matrix)
        vagy None, ha valamelyik csapannév '_'-szel kezdődik/végződik (liga-átlag jelölő).
        """
        if home_team.startswith("_") or away_team.startswith("_"):
            return None

        cache_key = (home_team, away_team, season, up_to_date)
        if cache_key in self._cache:
            return self._cache[cache_key]

        league_avg_h, league_avg_a = self._get_league_means(season, up_to_date)
        h_att, h_def = self._get_weighted_stats(home_team, is_home=True,  season=season, up_to_date=up_to_date)
        a_att, a_def = self._get_weighted_stats(away_team, is_home=False, season=season, up_to_date=up_to_date)

        safe_avg_h = max(league_avg_h, 0.1)
        safe_avg_a = max(league_avg_a, 0.1)

        lambda_home = (h_att / safe_avg_h) * (a_def / safe_avg_a) * safe_avg_h
        lambda_away = (a_att / safe_avg_a) * (h_def / safe_avg_h) * safe_avg_a

        # H2H korrekció: ha a két csapat egymás ellen historikusan szignifikánsan
        # eltérően teljesít az általános formájuktól, max ±35%-ot módosít.
        # A modell saját lambdáját adjuk referenciaként (nem liga-átlagot),
        # hogy erős csapatok egymás elleni meccsei is pontosan korrekciózzanak.
        h2h_adj_h, h2h_adj_a = self._get_h2h_lambda_adjustment(
            home_team, away_team, lambda_home, lambda_away, up_to_date
        )
        lambda_home = max(min(lambda_home * h2h_adj_h, LAMBDA_MAX), LAMBDA_MIN)
        lambda_away = max(min(lambda_away * h2h_adj_a, LAMBDA_MAX), LAMBDA_MIN)

        result = self._build_result(lambda_home, lambda_away)
        self._cache[cache_key] = result
        return result

    def calculate_with_prior(self, home_team: str, away_team: str, lambda_home: float, lambda_away: float) -> dict:
        """Előre megadott várható gólokból számít eredmény-eloszlást (külső prior integrálásához)."""
        return self._build_result(max(float(lambda_home), LAMBDA_MIN), max(float(lambda_away), LAMBDA_MIN))

    def _get_h2h_lambda_adjustment(
        self,
        home_team: str,
        away_team: str,
        lambda_home: float,
        lambda_away: float,
        up_to_date: str | None,
        min_matches: int = 4,
        max_matches: int = 8,
        max_adj: float = 0.35,
    ) -> tuple[float, float]:
        """
        H2H alapú lambda szorzót számít a modell saját lambdájához képest (nem liga-átlaghoz).
        Ha nincs elég H2H adat (< min_matches), (1.0, 1.0) – nincs korrekció.
        Az eredményeket mindig a jelenlegi hazai csapat szemszögéből normalizálja.
        """
        safe_h = home_team.replace("'", "''")
        safe_a = away_team.replace("'", "''")
        date_filter = f"AND Date < '{up_to_date}'" if up_to_date else ""

        df = self.db.execute_query(f"""
            SELECT
                CASE WHEN HomeTeam = '{safe_h}' THEN FTHG ELSE FTAG END AS h_goals,
                CASE WHEN HomeTeam = '{safe_h}' THEN FTAG ELSE FTHG END AS a_goals
            FROM matches
            WHERE (
                (HomeTeam = '{safe_h}' AND AwayTeam = '{safe_a}')
                OR (HomeTeam = '{safe_a}' AND AwayTeam = '{safe_h}')
            ) {date_filter}
            ORDER BY Date DESC LIMIT {max_matches}
        """)

        if df is None or len(df) < min_matches:
            return 1.0, 1.0

        adj_h = float(df["h_goals"].mean()) / max(lambda_home, 0.1)
        adj_a = float(df["a_goals"].mean()) / max(lambda_away, 0.1)
        adj_h = max(1.0 - max_adj, min(1.0 + max_adj, adj_h))
        adj_a = max(1.0 - max_adj, min(1.0 + max_adj, adj_a))
        return adj_h, adj_a

    def _build_result(self, lambda_home: float, lambda_away: float) -> dict:
        """Poisson-eloszlásból és Dixon-Coles korrekcióból számítja a valószínűségeket."""
        home_probs = [poisson.pmf(i, lambda_home) for i in range(MAX_GOALS)]
        away_probs = [poisson.pmf(i, lambda_away) for i in range(MAX_GOALS)]
        matrix     = np.outer(home_probs, away_probs)

        for i in range(2):
            for j in range(2):
                matrix[i, j] *= self._dixon_coles_tau(i, j, lambda_home, lambda_away)

        total = matrix.sum()
        if total > 0:
            matrix /= total

        return {
            "home_exp":      round(lambda_home, 2),
            "away_exp":      round(lambda_away, 2),
            "home_win_prob": round(float(np.sum(np.tril(matrix, -1))) * 100, 2),
            "draw_prob":     round(float(np.sum(np.diag(matrix)))    * 100, 2),
            "away_win_prob": round(float(np.sum(np.triu(matrix,  1))) * 100, 2),
            "matrix":        matrix,
        }

    @staticmethod
    def _dixon_coles_tau(x: int, y: int, lam_h: float, lam_a: float, rho: float = DIXON_COLES_RHO) -> float:
        """Dixon-Coles τ korrekciós szorzó az alacsony gólszámú cellákra."""
        if   x == 0 and y == 0: return 1 - lam_h * lam_a * rho
        elif x == 1 and y == 0: return 1 + lam_a * rho
        elif x == 0 and y == 1: return 1 + lam_h * rho
        elif x == 1 and y == 1: return 1 - rho
        return 1.0

    def _is_promoted_team(self, team: str, season: str) -> bool:
        return is_promoted_team(self.db, team, season)

    def _get_weighted_stats(self, team: str, is_home: bool, season: str, up_to_date: str | None) -> tuple[float, float]:
        """
        Exponenciálisan és helyszín szerint súlyozott támadó/védekező erőt számít.
        Feljutott csapat → gyenge prior (att=0.65, def=1.80) a ligaátlag-szerű 1.0/1.0 helyett.
        xG-oszlopot csak akkor használjuk, ha a sorok >50%-ában van adat.
        """
        safe_team = team.replace("'", "''")
        query = f"""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, HxG, AxG FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
        """
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"
        query += f" ORDER BY Date DESC LIMIT {RECENT_MATCH_LIMIT}"

        df = self.db.execute_query(query)
        if df.empty:
            return (0.65, 1.80) if self._is_promoted_team(team, season) else (0.90, 1.55)

        df = df.copy()
        df["Date"]        = pd.to_datetime(df["Date"])
        ref_date          = pd.to_datetime(up_to_date) if up_to_date else df["Date"].max()
        df["time_weight"] = np.exp(-self.alpha * (ref_date - df["Date"]).dt.days)
        df["loc_weight"]  = df.apply(
            lambda r: (self.HOME_WEIGHT if r["HomeTeam"] == team else self.AWAY_WEIGHT) if is_home
                      else (self.AWAY_WEIGHT if r["HomeTeam"] == team else self.HOME_WEIGHT),
            axis=1,
        )
        df["w"]  = df["time_weight"] * df["loc_weight"]
        total_w  = df["w"].sum()
        if total_w == 0:
            return 1.0, 1.0

        h_col = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
        a_col = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"
        df["scored"]   = df.apply(lambda r: r[h_col] if r["HomeTeam"] == team else r[a_col], axis=1)
        df["conceded"] = df.apply(lambda r: r[a_col] if r["HomeTeam"] == team else r[h_col], axis=1)

        att  = float((df["scored"]   * df["w"]).sum() / total_w)
        def_ = float((df["conceded"] * df["w"]).sum() / total_w)
        return att, def_

    def _get_league_means(self, season: str, up_to_date: str | None) -> tuple[float, float]:
        """Exponenciálisan súlyozott liga-átlag. Kevés adat esetén az előző szezonnal kever."""
        query = f"SELECT Date, FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{season}'"
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"
        df = self.db.execute_query(query)

        if df.empty:
            return self._prev_season_means(season)

        df = df.copy()
        df["Date"]   = pd.to_datetime(df["Date"])
        ref_date     = pd.to_datetime(up_to_date) if up_to_date else df["Date"].max()
        df["weight"] = np.exp(-self.alpha * (ref_date - df["Date"]).dt.days)

        h_col  = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
        a_col  = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"
        w_sum  = df["weight"].sum()
        curr_h = float((df[h_col] * df["weight"]).sum() / w_sum)
        curr_a = float((df[a_col] * df["weight"]).sum() / w_sum)

        if len(df) >= MIN_MATCHES_BLEND:
            return curr_h, curr_a

        prev_h, prev_a = self._prev_season_means(season)
        w_curr = min(len(df) / 10.0, 1.0)
        w_prev = 1.0 - w_curr
        return (round(w_curr * curr_h + w_prev * prev_h, 4), round(w_curr * curr_a + w_prev * prev_a, 4))

    def _prev_season_means(self, current_season: str) -> tuple[float, float]:
        """Az előző szezon átlagos hazai/vendég gólszámát adja vissza."""
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
            df = self.db.execute_query(f"SELECT FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{prev_season}'")
            if not df.empty:
                h_col = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
                a_col = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"
                return float(df[h_col].mean()), float(df[a_col].mean())
        except Exception:
            pass
        return LEAGUE_FALLBACK_H, LEAGUE_FALLBACK_A