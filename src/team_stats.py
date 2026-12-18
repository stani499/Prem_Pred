import pandas as pd
import numpy as np
import logging

SEASON_START_FALLBACK = {
    "points": 0.6, "xg_gen": 0.90, "xg_con": 1.55,
    "shots": 9.0, "shots_on_target": 2.9, "goals_conceded": 1.55,
}

ROOKIE_FALLBACK = {
    "points": 0.90, "xg_gen": 0.85, "xg_con": 1.70,
    "shots": 8.5, "shots_on_target": 2.6, "goals_conceded": 1.70,
}

# A poisson.py-ból átemelt függvény
def is_promoted_team(db, team: str, season: str) -> bool:
    """Igaz, ha a csapat az előző PL szezonban egyetlen mérkőzésen sem szerepelt."""
    parts       = season.split("/")
    prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
    df = db.execute_query(
        "SELECT COUNT(*) as cnt FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?",
        [team, team, prev_season],
    )
    # A COUNT(*) mindig pontosan egy sort ad; hiba esetén az execute_query kivételt dob.
    # Ezért nincs "üres eredmény = újonc" ág: az adatbázishiba nem válhat csendes téves predikcióvá.
    return int(df.iloc[0]["cnt"]) == 0

class TeamStatsCalculator:
    """Közös osztály a statisztikák, döntetlenhajlam és a hiányzó adatok (újoncok) kezelésére."""
    def __init__(self, n_games=10, n_venue_games=5, max_days=400):
        self.n_games = n_games
        self.n_venue_games = n_venue_games
        self.max_days = max_days
        self._promoted_cache: dict = {} # A predictor.py-ból átemelve

    @staticmethod
    def _calc_window_stats(window: pd.DataFrame) -> dict | None:
        if window.empty: return None
        n = len(window)
        return {
            "points": float(window["pts"].sum() / n),
            "xg_gen": float(window["scored"].sum() / n),
            "xg_con": float(window["conceded"].sum() / n),
            "shots": float(window["shots"].sum() / n),
            "shots_on_target": float(window["shots_on"].sum() / n),
            "goals_conceded": float(window["conceded"].sum() / n),
        }

    @staticmethod
    def _prepare_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty: return pd.DataFrame()
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        h_xg = df["HxG"] if "HxG" in df.columns else df["FTHG"]
        a_xg = df["AxG"] if "AxG" in df.columns else df["FTAG"]
        home_rows = pd.DataFrame({
            "date": df["Date"], "team": df["HomeTeam"], "side": "home",
            "scored": h_xg.fillna(df["FTHG"]), "conceded": a_xg.fillna(df["FTAG"]),
            "shots": df.get("HS", pd.Series(0, index=df.index)).fillna(0),
            "shots_on": df.get("HST", pd.Series(0, index=df.index)).fillna(0),
            "ftr": df["FTR"], "is_home": True,
        })
        away_rows = pd.DataFrame({
            "date": df["Date"], "team": df["AwayTeam"], "side": "away",
            "scored": a_xg.fillna(df["FTAG"]), "conceded": h_xg.fillna(df["FTHG"]),
            "shots": df.get("AS_", pd.Series(0, index=df.index)).fillna(0),
            "shots_on": df.get("AST", pd.Series(0, index=df.index)).fillna(0),
            "ftr": df["FTR"], "is_home": False,
        })
        long = pd.concat([home_rows, away_rows], ignore_index=True).sort_values("date")
        long["pts"] = np.where(
            ((long["ftr"] == "H") & long["is_home"]) | ((long["ftr"] == "A") & (~long["is_home"])),
            3, np.where(long["ftr"] == "D", 1, 0)
        )
        return long

    def build_cache(self, df_all: pd.DataFrame) -> dict:
        cache = {}
        long = self._prepare_dataframe(df_all)
        if long.empty: return cache
        for team, grp in long.groupby("team", sort=False):
            grp = grp.sort_values("date").reset_index(drop=True)
            for i in range(len(grp)):
                ref_date = grp.loc[i, "date"]
                cutoff = ref_date - pd.Timedelta(days=self.max_days)
                past_in_days = grp.iloc[:i][grp.iloc[:i]["date"] >= cutoff]
                cache[(str(ref_date.date()), team, "all")] = self._calc_window_stats(past_in_days.tail(self.n_games))
        return cache

    def get_live_stats(self, db, team: str, date_str: str) -> dict | None:
        df = db.execute_query(f'''
            SELECT * FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?)
            AND Date < ? AND Date >= CAST(? AS DATE) - INTERVAL '{self.max_days} days' ORDER BY Date ASC
        ''', [team, team, date_str, date_str])
        long = self._prepare_dataframe(df)
        return self._calc_window_stats(long[long["team"] == team].tail(self.n_games)) if not long.empty else None

    @staticmethod
    def get_draw_tendency(db, home_team: str, away_team: str, date: str, n: int = 20, k: int = 10, prior: float = 0.25) -> float:
        """
        Bayes-simított döntetlenarány a két csapat utolsó n meccse alapján.

        Beta-prior: (döntetlenek + k * prior) / (meccsek + k). Kevés előzménynél a prior (liga-átlag ~25%)
        felé húz; üres előzménynél pontosan a priort adja vissza.
        """
        def rate(team: str) -> float:
            df = db.execute_query(
                "SELECT FTR FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Date < ? ORDER BY Date DESC LIMIT ?",
                [team, team, date, n],
            )
            draws = int((df["FTR"] == "D").sum()) if not df.empty else 0
            return (draws + k * prior) / (len(df) + k)
        return (rate(home_team) + rate(away_team)) / 2.0

    def get_prev_season_avg(self, db, team: str, current_season: str = None) -> dict:
        if current_season is None:
            from database import get_current_season
            current_season = get_current_season()
        if is_promoted_team(db, team, current_season):
            return ROOKIE_FALLBACK.copy()
        parts = current_season.split("/")
        prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        df = db.execute_query("""
            WITH all_matches AS (
                SELECT FTHG AS gf, FTAG AS ga FROM matches WHERE HomeTeam = ? AND Season = ?
                UNION ALL SELECT FTAG AS gf, FTHG AS ga FROM matches WHERE AwayTeam = ? AND Season = ?
            ) SELECT AVG(gf) AS gf, AVG(ga) AS ga FROM all_matches
        """, [team, prev_season, team, prev_season])
        gf = float(df.iloc[0]["gf"]) if not df.empty and pd.notnull(df.iloc[0]["gf"]) else 1.0
        ga = float(df.iloc[0]["ga"]) if not df.empty and pd.notnull(df.iloc[0]["ga"]) else 1.5
        return {"points": 1.2, "xg_gen": gf, "xg_con": ga, "shots": 10.0, "shots_on_target": 3.2, "goals_conceded": ga}

    # --- INNENTŐL LEFELÉ A PREDICTOR.PY-BÓL (RookieTeamHandler) ÁTEMELT KÓD ---

    def get_relegated_baseline(self, db, current_season: str = None) -> tuple[float, float]:
        if current_season is None:
            from database import get_current_season
            current_season = get_current_season()
        cache_key = f"relegated_{current_season}"
        if cache_key in self._promoted_cache: return self._promoted_cache[cache_key]

        try:
            parts = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
            query = """
            WITH all_results AS (
                SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA FROM matches WHERE Season = ?
                UNION ALL SELECT AwayTeam, FTAG, FTHG FROM matches WHERE Season = ?
            ), team_stats AS (
                SELECT Team, SUM(GF) AS total_gf, SUM(GA) AS total_ga, COUNT(*) AS mp,
                SUM(CASE WHEN GF > GA THEN 3 WHEN GF = GA THEN 1 ELSE 0 END) AS pts
                FROM all_results GROUP BY Team
            )
            SELECT (total_gf * 1.0 / mp) AS avg_s, (total_ga * 1.0 / mp) AS avg_c FROM team_stats ORDER BY pts ASC LIMIT 1
            """
            df = db.execute_query(query, [prev_season, prev_season])
            if not df.empty:
                result = float(df.iloc[0]["avg_s"]), float(df.iloc[0]["avg_c"])
                self._promoted_cache[cache_key] = result
                return result
        except Exception as e:
            logging.warning("get_relegated_baseline hiba: %s", e)
        
        self._promoted_cache[cache_key] = (0.9, 1.6)
        return 0.9, 1.6

    def get_promoted_baseline(self, db, current_season: str = None) -> tuple[float, float]:
        if current_season is None:
            from database import get_current_season
            current_season = get_current_season()
        if current_season in self._promoted_cache: return self._promoted_cache[current_season]

        try:
            parts = current_season.split("/")
            y0, y1 = int(parts[0]), int(parts[1])
            promoted_stats = []
            for season in [f"{y0 - i}/{y1 - i}" for i in range(1, 4)]:
                pp = season.split("/")
                prev_season = f"{int(pp[0]) - 1}/{int(pp[1]) - 1}"
                teams_sql = ("SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season = ? "
                             "UNION SELECT DISTINCT AwayTeam AS t FROM matches WHERE Season = ?")
                cur_teams  = set(db.execute_query(teams_sql, [season, season])["t"].tolist())
                prev_teams = set(db.execute_query(teams_sql, [prev_season, prev_season])["t"].tolist())
                rookies = [t for t in cur_teams - prev_teams if isinstance(t, str)]
                if not rookies: continue
                # Paraméteres IN-lista: az aposztróf (pl. Nott'm Forest) escape nélkül is biztonságos
                ph = ", ".join("?" * len(rookies))
                df = db.execute_query(
                    f"SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA FROM matches WHERE Season = ? AND HomeTeam IN ({ph}) "
                    f"UNION ALL SELECT AwayTeam, FTAG, FTHG FROM matches WHERE Season = ? AND AwayTeam IN ({ph})",
                    [season, *rookies, season, *rookies],
                )
                if not df.empty: promoted_stats.append({"avg_scored": df["GF"].mean(), "avg_conceded": df["GA"].mean()})

            if promoted_stats:
                avg_s = sum(x["avg_scored"] for x in promoted_stats) / len(promoted_stats)
                avg_c = sum(x["avg_conceded"] for x in promoted_stats) / len(promoted_stats)
                result = round(avg_s, 4), round(avg_c, 4)
                self._promoted_cache[current_season] = result
                return result
        except Exception as e:
            logging.warning("get_promoted_baseline hiba: %s", e)

        self._promoted_cache[current_season] = (1.00, 1.55)
        return 1.00, 1.55

    def is_rookie(self, db, team: str, current_season: str = None, up_to_date: str = None, min_played: int = 5) -> bool:
        if current_season is None:
            from database import get_current_season
            current_season = get_current_season()
        try:
            parts = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
            df_prev = db.execute_query("SELECT COUNT(*) AS cnt FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?", [team, team, prev_season])
            if (int(df_prev.iloc[0]["cnt"]) if not df_prev.empty else 0) > 0: return False

            if up_to_date:
                df_curr = db.execute_query("SELECT COUNT(*) AS cnt FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ? AND Date < ?", [team, team, current_season, str(up_to_date)[:10]])
            else:
                df_curr = db.execute_query("SELECT COUNT(*) AS cnt FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?", [team, team, current_season])
            return (int(df_curr.iloc[0]["cnt"]) if not df_curr.empty else 0) < min_played
        except Exception:
            return False
