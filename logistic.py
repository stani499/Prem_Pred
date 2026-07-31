"""
logistic.py
===========
Logisztikus regressziós modell Premier League meccsek kimenetelének előrejelzéséhez.

Feature-ök (8 db):
  1. Hazai xG-támadás vs. vendég xG-védekezés különbség
  2. Vendég xG-támadás vs. hazai xG-védekezés különbség
  3. Formaindex különbség (pontok alapján)
  4. xG-generálás különbség
  5. Gólengedés különbség
  6. Lövéspontosság különbség
  7. Poisson-alapú várható pontok különbség (xPts)
  8. Elo-rating különbség

Kimenet: hazai győzelem / döntetlen / vendég győzelem valószínűsége (%)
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


# ══════════════════════════════════════════════════════════════
#  Konstansok
# ══════════════════════════════════════════════════════════════

ROLLING_WINDOW   = 10                              # Utolsó N meccs a rolling statokhoz
                                                   # JAVÍTÁS: volt 5, XGBoost-tal egységesítve 10-re
MODEL_DIR        = "models/saved"
MODEL_PATH       = os.path.join(MODEL_DIR, "logistic_model.pkl")
SCALER_PATH      = os.path.join(MODEL_DIR, "logistic_scaler.pkl")
RESULT_MAP       = {"H": 0, "D": 1, "A": 2}       # FTR → célváltozó

# Fallback: bennmaradó csapat szezon elején (nincs még statisztika)
SEASON_START_FALLBACK = {
    "points":           0.6,
    "xg_gen":           0.90,
    "xg_con":           1.55,
    "shots":            9.0,
    "shots_on_target":  2.9,
    "goals_conceded":   1.55,
}

# Fallback: feljutott/újonc csapat – gyengébb a ligaátlagnál!
ROOKIE_FALLBACK = {
    "points":           0.4,
    "xg_gen":           0.70,
    "xg_con":           1.75,
    "shots":            7.5,
    "shots_on_target":  2.3,
    "goals_conceded":   1.75,
}


# ══════════════════════════════════════════════════════════════
#  LogisticModel
# ══════════════════════════════════════════════════════════════

class LogisticModel:
    """
    Logisztikus regressziós meccs-eredmény előrejelző.

    Attribútumok:
        db       : adatbázis-kapcsolat (DatabaseManager)
        elo_mgr  : megosztott EloManager (guard-dal védett, kétszeri build elkerüléséhez)
        poisson  : PoissonModel (xPts feature-höz)
        model    : sklearn LogisticRegression
        scaler   : StandardScaler a feature-normalizáláshoz
    """

    def __init__(self, db):
        self.db      = db
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db)
        self.scaler  = StandardScaler()
        self.model   = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)

        self._load()

    # ──────────────────────────────────────────────────────────
    #  Betöltés / mentés
    # ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Betölti a mentett modellt és scalert, ha léteznek."""
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            self.model  = joblib.load(MODEL_PATH)
            self.scaler = joblib.load(SCALER_PATH)
        else:
            self.model  = None
            self.scaler = None

    def _save(self) -> None:
        """Elmenti a betanított modellt és scalert."""
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(self.model,  MODEL_PATH)
        joblib.dump(self.scaler, SCALER_PATH)

    # ──────────────────────────────────────────────────────────
    #  Tanítás
    # ──────────────────────────────────────────────────────────

    def train(self) -> None:
        """
        Felépíti az Elo-történelmet, generálja a feature-mátrixot,
        betanítja és menti a modellt.
        """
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

    # ──────────────────────────────────────────────────────────
    #  Predikció
    # ──────────────────────────────────────────────────────────

    def predict(
        self,
        home_team: str,
        away_team: str,
        date: str | None = None,
        elo_info: dict | None = None,
    ) -> dict | None:
        """
        Visszaadja a meccs kimenetelének valószínűségét.

        Args:
            home_team : hazai csapat neve
            away_team : vendég csapat neve
            date      : meccs dátuma (YYYY-MM-DD); jövőbeli dátumnál a mai napot használja
            elo_info  : { 'h': float, 'a': float } – ha meg van adva, nem kérdezi le

        Returns:
            { home_win_prob, draw_prob, away_win_prob } (%), vagy None ha nem sikerül
        """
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

    # ──────────────────────────────────────────────────────────
    #  Feature-sor összeállítása
    # ──────────────────────────────────────────────────────────

    def _build_feature_row(
        self,
        home_team: str,
        away_team: str,
        date: str,
        h_stats: dict,
        a_stats: dict,
        elo_info: dict | None = None,
        season: str = "2025/2026",
    ) -> list | None:
        """
        9 feature-t számít a két csapat statisztikájából.
        None-t ad vissza, ha bármelyik érték nem véges szám.

        Args:
            season : a meccs szezónja – a Poisson liga-átlag számításhoz kötelező,
                     különben minden tanítósornál a 2025/2026 ligaátlag kerülne
                     alkalmazásra, ami téves xPts feature-öket eredményezne.

        Feature-ök (9 db):
          1. Hazai xG-támadás vs. vendég xG-védekezés különbség
          2. Vendég xG-támadás vs. hazai xG-védekezés különbség
          3. Formaindex különbség (pontok alapján)
          4. xG-generálás különbség
          5. Gólengedés különbség
          6. Lövéspontosság különbség
          7. Poisson-alapú várható pontok különbség (xPts)
          8. Elo-rating különbség
          9. xG-korszak jelző (0 = 2014–2016 visszaszámolt xG, 1 = 2017+ live tracking)
        """
        try:
            att_def_diff_h = h_stats["xg_gen"]        - a_stats["xg_con"]
            att_def_diff_a = a_stats["xg_gen"]        - h_stats["xg_con"]
            form_diff      = h_stats["points"]         - a_stats["points"]
            xg_diff        = h_stats["xg_gen"]         - a_stats["xg_gen"]
            def_form_diff  = h_stats["goals_conceded"] - a_stats["goals_conceded"]

            h_acc    = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
            a_acc    = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
            acc_diff = h_acc - a_acc

            # Poisson-alapú várható pontok különbség
            p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
            if p_res:
                h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
                a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
            else:
                h_xpts, a_xpts = 1.0, 1.0
            xpts_diff = h_xpts - a_xpts

            # Elo különbség
            if elo_info:
                elo_diff = elo_info["h"] - elo_info["a"]
            else:
                elo_diff = (
                    self.elo_mgr.get_rating(home_team, date)
                    - self.elo_mgr.get_rating(away_team, date)
                )

            # xG-korszak jelző: a 2014–2016 közötti Understat xG értékek utólag
            # visszaszámoltak és más "mértékegységen" vannak mint a 2017+ live tracking
            # adatok. Ez a bináris feature lehetővé teszi, hogy a modell maga tanulja
            # meg a két korszak közötti szisztematikus eltérést, nem mi döntjük el előre.
            xg_era = 1.0 if int(season[:4]) >= 2017 else 0.0

            row = [att_def_diff_h, att_def_diff_a, form_diff,
                   xg_diff, def_form_diff, acc_diff, xpts_diff, elo_diff,
                   xg_era]

            return row if np.all(np.isfinite(row)) else None

        except Exception as e:
            logging.warning("Feature-összeállítás hiba (%s vs %s): %s", home_team, away_team, e)
            return None

    # ──────────────────────────────────────────────────────────
    #  Újonc-detekció
    # ──────────────────────────────────────────────────────────

    def _is_promoted_team(self, team: str, season: str | None = None) -> bool:
        """
        Delegál a modul-szintű is_promoted_team()-hez.

        Args:
            season : ha meg van adva, azt a szezont használja az újonc-detektáláshoz.
                     Ha None, az aktuális (live) szezont veszi – csak predikciónál helyes,
                     tanításnál mindig a meccs szezonját kell átadni.
        """
        if season is None:
            from datetime import datetime as _dt
            now    = _dt.now()
            season = f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"
        return is_promoted_team(self.db, team, season)

    def _get_fallback_stats(self, team: str, season: str | None = None) -> dict:
        """
        Intelligens fallback: újonc → ROOKIE_FALLBACK, bennmaradó → SEASON_START_FALLBACK.

        Args:
            season : a meccs szezónja – ha None, live szezont használ (csak predikciónál OK).
                     Tanításnál kötelező átadni, különben egy 2021-es bennmaradó csapat
                     tévesen ROOKIE_FALLBACK-et kaphat, ha 2026/27-ben már nem szerepel a PL-ben.
        """
        return ROOKIE_FALLBACK.copy() if self._is_promoted_team(team, season) else SEASON_START_FALLBACK.copy()

    # ──────────────────────────────────────────────────────────
    #  Rolling statisztikák
    # ──────────────────────────────────────────────────────────

    def _get_rolling_stats(
        self,
        team: str,
        date: str,
        n_games: int = ROLLING_WINDOW,
    ) -> dict | None:
        """
        Visszaadja az utolsó N meccs átlagos statisztikáját (mindkét helyszín).

        Returns:
            dict (points, xg_gen, xg_con, shots, shots_on_target, goals_conceded)
            vagy None ha nincs adat
        """
        safe = team.replace("'", "''")
        df = self.db.execute_query(f"""
            SELECT * FROM matches
            WHERE (HomeTeam = '{safe}' OR AwayTeam = '{safe}')
              AND Date < '{date}'
              AND Date >= CAST('{date}' AS DATE) - INTERVAL 400 DAY
            ORDER BY Date DESC
            LIMIT {n_games}
        """)

        if df.empty:
            return None

        stats = {"points": 0, "xg_gen": 0, "xg_con": 0,
                 "shots": 0, "shots_on_target": 0, "goals_conceded": 0}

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

        # Átlagolás
        n = len(df)
        for key in stats:
            stats[key] /= n
        return stats

    # ──────────────────────────────────────────────────────────
    #  Tanítóhalmaz előkészítése
    # ──────────────────────────────────────────────────────────

    def _prepare_dataset(self, seasons: tuple | None = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Az összes elérhető szezon meccseiből feature-mátrixot és célvektort épít.

        Args:
            seasons : szűkítés adott szezonokra; None esetén az összes szezon

        Returns:
            (X, y) : feature mátrix és célvektor numpy tömbök
        """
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

            h_stats = self._get_rolling_stats(h_team, date)
            a_stats = self._get_rolling_stats(a_team, date)

            match_season = str(match.get("Season", "2025/2026"))
            if not h_stats:
                h_stats = self._get_fallback_stats(h_team, season=match_season)
            if not a_stats:
                a_stats = self._get_fallback_stats(a_team, season=match_season)

            elo_info = {
                "h": self.elo_mgr.get_rating(h_team, date),
                "a": self.elo_mgr.get_rating(a_team, date),
            }

            row = self._build_feature_row(h_team, a_team, date, h_stats, a_stats, elo_info,
                                          season=str(match.get("Season", "2025/2026")))
            if row is not None:
                features.append(row)
                targets.append(RESULT_MAP[match["FTR"]])

        return np.array(features), np.array(targets)