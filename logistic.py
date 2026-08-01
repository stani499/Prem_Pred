"""
logistic.py – Logisztikus regressziós modell Premier League meccsekhez.

9 feature:
  1-2. xG-támadás vs. védelem különbség (hazai, vendég)
  3-6. Forma, xG-generálás, gólengedés, lövéspontosság különbsége
  7.   Poisson-alapú xPts különbség
  8.   Elo-rating különbség
  9.   xG-korszak jelző (0 = 2014–2016 visszaszámolt, 1 = 2017+ live tracking)
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.poisson import PoissonModel, is_promoted_team
from models.elo     import EloManager

ROLLING_WINDOW = 10
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(BASE_DIR, "saved")
MODEL_PATH     = os.path.join(MODEL_DIR, "logistic_model.pkl")
SCALER_PATH    = os.path.join(MODEL_DIR, "logistic_scaler.pkl")
RESULT_MAP     = {"H": 0, "D": 1, "A": 2}

# Fallback statisztikák szezon elején (nincs még rolling adat)
SEASON_START_FALLBACK = {
    "points": 0.6, "xg_gen": 0.90, "xg_con": 1.55,
    "shots": 9.0, "shots_on_target": 2.9, "goals_conceded": 1.55,
}
ROOKIE_FALLBACK = {
    "points": 0.4, "xg_gen": 0.70, "xg_con": 1.75,
    "shots": 7.5, "shots_on_target": 2.3, "goals_conceded": 1.75,
}


class LogisticModel:
    """Logisztikus regressziós meccs-eredmény előrejelző."""

    def __init__(self, db):
        self.db      = db
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db)
        self.scaler  = StandardScaler()
        self.model   = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)
        self._load()

    def _load(self) -> None:
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            self.model  = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
        else:
            self.model  = None
            self.scaler = None

    def _save(self) -> None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.model,  MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)

    def train(self) -> None:
        """Felépíti az Elo-történelmet, generálja a feature-mátrixot, betanítja és menti a modellt."""
        self.elo_mgr.build_history()
        X, y = self._prepare_dataset()
        if len(X) <= 10:
            print("Logisztikus tanítás sikertelen: túl kevés adat.")
            return
        self.scaler = StandardScaler()
        self.model  = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)
        self.model.fit(self.scaler.fit_transform(X), y)
        self._save()
        print(f"Logisztikus modell betanítva ({len(X)} minta).")

    def predict(self, home_team: str, away_team: str, date: str | None = None, elo_info: dict | None = None) -> dict | None:
        """Visszaadja a meccs kimenetelének valószínűségét. Jövőbeli dátumnál a mai napot használja."""
        if self.model is None or self.scaler is None:
            logging.warning("Logisztikus: model vagy scaler None")
            return None

        today       = datetime.now().strftime("%Y-%m-%d")
        target_date = date if (date and date <= today) else today
        h_stats = self._get_rolling_stats(home_team, target_date) or self._get_fallback_stats(home_team)
        a_stats = self._get_rolling_stats(away_team, target_date) or self._get_fallback_stats(away_team)
        row = self._build_feature_row(home_team, away_team, target_date, h_stats, a_stats, elo_info)
        if row is None:
            logging.warning("Logisztikus: feature row None")
            return None

        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except Exception as e:
            logging.warning("Logisztikus: scaler nincs fittelve → %s", e)
            return None

        probs = self.model.predict_proba(self.scaler.transform([row]))[0]
        return {
            "home_win_prob": round(probs[0] * 100, 2),
            "draw_prob":     round(probs[1] * 100, 2),
            "away_win_prob": round(probs[2] * 100, 2),
        }

    def _build_feature_row(
        self, home_team: str, away_team: str, date: str,
        h_stats: dict, a_stats: dict, elo_info: dict | None = None, season: str = "2025/2026",
    ) -> list | None:
        """
        9 feature-t számít. None-t ad vissza, ha bármelyik érték nem véges szám.
        A season paramétert a Poisson liga-átlag számításhoz és az xG-korszak jelzőhöz használja –
        tanításnál mindig a meccs szezonját kell átadni, különben téves xPts feature-ök keletkeznek.
        """
        try:
            att_def_diff_h = h_stats["xg_gen"]        - a_stats["xg_con"]
            att_def_diff_a = a_stats["xg_gen"]        - h_stats["xg_con"]
            form_diff      = h_stats["points"]         - a_stats["points"]
            xg_diff        = h_stats["xg_gen"]         - a_stats["xg_gen"]
            def_form_diff  = h_stats["goals_conceded"] - a_stats["goals_conceded"]
            h_acc          = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
            a_acc          = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
            acc_diff       = h_acc - a_acc

            p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
            if p_res:
                h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
                a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
            else:
                h_xpts, a_xpts = 1.0, 1.0
            xpts_diff = h_xpts - a_xpts

            if elo_info:
                elo_diff = elo_info["h"] - elo_info["a"]
            else:
                elo_diff = self.elo_mgr.get_rating(home_team, date) - self.elo_mgr.get_rating(away_team, date)

            # 2014–2016 közötti Understat xG értékek utólag visszaszámoltak, más skálán vannak
            # mint a 2017+ live tracking adatok – a modell tanulja meg a szisztematikus eltérést
            xg_era = 1.0 if int(season[:4]) >= 2017 else 0.0

            row = [att_def_diff_h, att_def_diff_a, form_diff, xg_diff, def_form_diff, acc_diff, xpts_diff, elo_diff, xg_era]
            return row if np.all(np.isfinite(row)) else None

        except Exception as e:
            logging.warning("Feature-összeállítás hiba (%s vs %s): %s", home_team, away_team, e)
            return None

    def _is_promoted_team(self, team: str, season: str | None = None) -> bool:
        """
        Tanításnál mindig add át a meccs szezonját; None esetén a live szezont használja.
        """
        if season is None:
            from datetime import datetime as _dt
            now    = _dt.now()
            season = f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"
        return is_promoted_team(self.db, team, season)

    def _get_fallback_stats(self, team: str, season: str | None = None) -> dict:
        return ROOKIE_FALLBACK.copy() if self._is_promoted_team(team, season) else SEASON_START_FALLBACK.copy()

    def _get_rolling_stats(self, team: str, date: str, n_games: int = ROLLING_WINDOW) -> dict | None:
        """Visszaadja az utolsó N meccs átlagos statisztikáját (mindkét helyszín, 400 napos ablak)."""
        safe = team.replace("'", "''")
        df = self.db.execute_query(f"""
            SELECT * FROM matches
            WHERE (HomeTeam = '{safe}' OR AwayTeam = '{safe}')
              AND Date < '{date}'
              AND Date >= CAST('{date}' AS DATE) - INTERVAL 400 DAY
            ORDER BY Date DESC LIMIT {n_games}
        """)
        if df.empty:
            return None

        stats = {"points": 0, "xg_gen": 0, "xg_con": 0, "shots": 0, "shots_on_target": 0, "goals_conceded": 0}
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                stats["points"] += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                stats["points"] += 3
            if is_home:
                stats["xg_gen"]          += row["HxG"] if pd.notnull(row["HxG"]) else row["FTHG"]
                stats["xg_con"]          += row["AxG"] if pd.notnull(row["AxG"]) else row["FTAG"]
                stats["shots"]           += row.get("HS",  0) or 0
                stats["shots_on_target"] += row.get("HST", 0) or 0
                stats["goals_conceded"]  += row["FTAG"]
            else:
                stats["xg_gen"]          += row["AxG"] if pd.notnull(row["AxG"]) else row["FTAG"]
                stats["xg_con"]          += row["HxG"] if pd.notnull(row["HxG"]) else row["FTHG"]
                stats["shots"]           += row.get("AS_", 0) or 0
                stats["shots_on_target"] += row.get("AST", 0) or 0
                stats["goals_conceded"]  += row["FTHG"]

        n = len(df)
        for key in stats:
            stats[key] /= n
        return stats

    def _prepare_dataset(self, seasons: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Az összes elérhető szezon meccseiből feature-mátrixot és célvektort épít."""
        if seasons is None:
            try:
                all_seasons = self.db.execute_query(
                    "SELECT DISTINCT Season FROM matches ORDER BY Season ASC"
                )["Season"].tolist()
                seasons = tuple(all_seasons)
            except Exception:
                seasons = ("2023/2024", "2024/2025")

        seasons_sql = ", ".join(f"'{s}'" for s in seasons)
        df_matches  = self.db.execute_query(
            f"SELECT * FROM matches WHERE Season IN ({seasons_sql}) ORDER BY Date ASC"
        )

        features, targets = [], []
        for _, match in df_matches.iterrows():
            h_team = match["HomeTeam"]
            a_team = match["AwayTeam"]
            date   = str(match["Date"])
            match_season = str(match.get("Season", "2025/2026"))

            h_stats = self._get_rolling_stats(h_team, date) or self._get_fallback_stats(h_team, season=match_season)
            a_stats = self._get_rolling_stats(a_team, date) or self._get_fallback_stats(a_team, season=match_season)
            elo_info = {
                "h": self.elo_mgr.get_rating(h_team, date),
                "a": self.elo_mgr.get_rating(a_team, date),
            }
            row = self._build_feature_row(h_team, a_team, date, h_stats, a_stats, elo_info, season=match_season)
            if row is not None:
                features.append(row)
                targets.append(RESULT_MAP[match["FTR"]])

        return np.array(features), np.array(targets)