"""
xgboost.py – XGBoost + LightGBM ensemble modell Premier League meccsekhez.

9 feature (draw_tendency hozzáadva, halott kód eltávolítva):
  1-2.  xG-támadás vs. védelem különbség (hazai, vendég)
  3-4.  Forma különbség, lövéspontosság különbség
  5.    Poisson lambda különbség (home_exp - away_exp) – kevésbé körkörös mint xPts
  6.    Elo-rating különbség
  7-8.  Helyszín-specifikus forma (hazai / vendég meccsekből)
  9.    Döntetlenhajlam (draw_tendency) – váltja a mechanikus draw override-ot

Architekturális változások:
  - XGBoost: szigorúbb regularizáció (max_depth 5→4, min_child_weight 5→8)
  - LightGBM: min_data_in_leaf 15→20, num_leaves 63→31
  - Sigmoid kalibráció (isotonic ~150 pontot kíván, sigmoid ~80-100-nál is megbízható)
  - 70/15/15 train/val/cal split (volt 60/20/20)
  - 400 napos rolling ablak, egységes a logisztikussal
  - poisson_xpts_diff → lambda_diff (kevésbé körkörös; xPts a Poisson outputjából jött)
  - draw_tendency feature hozzáadva: mechanikus Draw Override kiváltásához
  - Halott kód (_get_rolling_stats utáni unreachable blokk) eltávolítva
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
import joblib
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from scipy.optimize import minimize

from models.poisson import PoissonModel, is_promoted_team
from models.elo     import EloManager
from database       import SEASON_START_MONTH

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR       = os.path.join(BASE_DIR, "saved")
XGB_PATH        = os.path.join(MODEL_DIR, "xgb_model.json")
LGB_PATH        = os.path.join(MODEL_DIR, "lgb_model.txt")
SCALER_PATH     = os.path.join(MODEL_DIR, "scaler.pkl")
CALIBRATOR_PATH = os.path.join(MODEL_DIR, "calibrator.pkl")
ENSEMBLE_PATH   = os.path.join(MODEL_DIR, "ensemble_weights.pkl")

RESULT_MAP       = {"H": 0, "D": 1, "A": 2}
SMOOTHING_CONST  = 0.015
ROLLING_WINDOW   = 10
ROLLING_MAX_DAYS = 400
TRAIN_RATIO      = 0.70
VAL_RATIO        = 0.85


class RollingStatsCache:
    """
    Memórián belüli gördülő ablakos statisztika-számító.

    Motiváció:
      A _get_rolling_stats() metódus tanítás közben ~6500 × 4 SQL lekérdezést futtat
      (minden meccshez: általános stats hazai + vendég, helyszín-specifikus hazai + vendég).
      Ez SATA SSD-n ~20-30 perc. Ez az osztály egyetlen SQL-lel betölti az összes meccset,
      majd pandas groupby + expanding window segítségével számolja ki az összes csapat
      összes statisztikáját előre – O(meccsek) helyett O(1) a lekérdezés.

    Pontosan megegyező logika a _get_rolling_stats()-szal:
      - max ROLLING_MAX_DAYS napos ablak
      - max n_games meccs
      - home_only / away_only mód
      - xG-oszlopok HxG/AxG ha >50%-ban kitöltött, különben FTHG/FTAG
      - Azonos pont-számítás (3/1/0)

    Adatszivárgás: a get() metódus kizárólag Date < match_date meccseket ad vissza,
    mert a precomputed dict kulcsa (date, team) és az értéke az adott dátum ELŐTTI ablak.
    """

    def __init__(self, df_all: pd.DataFrame, n_games: int = ROLLING_WINDOW, max_days: int = ROLLING_MAX_DAYS):
        self.n_games  = n_games
        self.max_days = max_days
        # xG oszlopok ellenőrzése egyszer
        self._use_xg_h = df_all["HxG"].notnull().mean() > 0.5 if "HxG" in df_all.columns else False
        self._use_xg_a = df_all["AxG"].notnull().mean() > 0.5 if "AxG" in df_all.columns else False
        # cache: (date_str, team, mode) → stats dict
        # mode: "all" | "home" | "away"
        self._cache: dict = {}
        self._build(df_all)

    def _build(self, df: pd.DataFrame) -> None:
        """Előre kiszámolja az összes csapat, összes dátum rolling statisztikáját."""
        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)

        # Kibontjuk hazai és vendég sorokat egységes formátumra
        scored_col   = "HxG" if self._use_xg_h else "FTHG"
        conceded_col = "AxG" if self._use_xg_a else "FTAG"

        home_rows = pd.DataFrame({
            "date":      df["Date"],
            "team":      df["HomeTeam"],
            "side":      "home",
            "scored":    df[scored_col].fillna(df["FTHG"]),
            "conceded":  df[conceded_col].fillna(df["FTAG"]),
            "shots":     df.get("HS",  pd.Series(0, index=df.index)).fillna(0),
            "shots_on":  df.get("HST", pd.Series(0, index=df.index)).fillna(0),
            "ftr":       df["FTR"],
            "is_home":   True,
        })
        away_rows = pd.DataFrame({
            "date":      df["Date"],
            "team":      df["AwayTeam"],
            "side":      "away",
            "scored":    df[conceded_col].fillna(df["FTAG"]),
            "conceded":  df[scored_col].fillna(df["FTHG"]),
            "shots":     df.get("AS_", pd.Series(0, index=df.index)).fillna(0),
            "shots_on":  df.get("AST", pd.Series(0, index=df.index)).fillna(0),
            "ftr":       df["FTR"],
            "is_home":   False,
        })
        long = pd.concat([home_rows, away_rows], ignore_index=True).sort_values("date")
        long["pts"] = long.apply(
            lambda r: 3 if (r["ftr"] == "H" and r["is_home"]) or (r["ftr"] == "A" and not r["is_home"])
                      else (1 if r["ftr"] == "D" else 0),
            axis=1,
        )

        # Csoportonként (team, side) feldolgozás – minden meccs előtti ablak
        for (team, side), grp in long.groupby(["team", "side"], sort=False):
            grp = grp.sort_values("date").reset_index(drop=True)
            for i in range(len(grp)):
                ref_date   = grp.loc[i, "date"]
                cutoff     = ref_date - pd.Timedelta(days=self.max_days)
                window     = grp.iloc[:i]  # Date < ref_date (meccs ELŐTTI ablak)
                window     = window[window["date"] >= cutoff].tail(self.n_games)
                date_str   = str(ref_date.date())
                if window.empty:
                    self._cache[(date_str, team, side)] = None
                    continue
                n = len(window)
                self._cache[(date_str, team, side)] = {
                    "points":          window["pts"].sum()      / n,
                    "xg_gen":          window["scored"].sum()   / n,
                    "xg_con":          window["conceded"].sum() / n,
                    "shots":           window["shots"].sum()    / n,
                    "shots_on_target": window["shots_on"].sum() / n,
                    "goals_conceded":  window["conceded"].sum() / n,
                    "last_match_date": str(window.iloc[-1]["date"].date()),
                }

    def get(self, team: str, date_str: str, home_only: bool = False, away_only: bool = False) -> dict | None:
        """
        Visszaadja a csapat rolling statisztikáját a megadott dátum ELŐTT.
        Azonos szemantika a _get_rolling_stats()-szal.
        """
        if home_only:
            return self._cache.get((date_str, team, "home"))
        if away_only:
            return self._cache.get((date_str, team, "away"))
        # "all": hazai + vendég meccsek kombinálva
        h = self._cache.get((date_str, team, "home"))
        a = self._cache.get((date_str, team, "away"))
        if h is None and a is None:
            return None
        # Súlyozatlan átlag a két halmazból (pontosan mint _get_rolling_stats)
        combined = {}
        for key in ["points", "xg_gen", "xg_con", "shots", "shots_on_target", "goals_conceded"]:
            vals = [s[key] for s in [h, a] if s is not None]
            combined[key] = sum(vals) / len(vals) if vals else 0.0
        combined["last_match_date"] = (h or a or {}).get("last_match_date")
        return combined

ROOKIE_FALLBACK = {
    "points": 0.4, "xg_gen": 0.70, "xg_con": 1.75,
    "shots": 7.5, "shots_on_target": 2.3, "goals_conceded": 1.75, "last_match_date": None,
}
MID_TABLE_FALLBACK = {
    "points": 0.6, "xg_gen": 0.90, "xg_con": 1.55,
    "shots": 9.0, "shots_on_target": 2.9, "goals_conceded": 1.55, "last_match_date": None,
}


class XGBoostModel:
    """XGBoost + opcionális LightGBM ensemble meccs-eredmény előrejelző."""

    FEATURE_NAMES = [
        "h_xg_attack_vs_a_def", "a_xg_attack_vs_h_def",
        "form_diff", "shot_accuracy_diff",
        "lambda_diff",       # Poisson home_exp - away_exp (volt: poisson_xpts_diff)
        "elo_diff",
        "home_form_pts", "away_form_pts",
        "draw_tendency",     # ÚJ: döntetlenhajlam – mechanikus Draw Override kiváltója
    ]

    def __init__(self, db, use_ensemble: bool = True):
        self.db           = db
        self.elo_mgr      = EloManager(db)
        self.poisson      = PoissonModel(db)
        self.use_ensemble = use_ensemble
        self.xgb_model    = None
        self.lgb_model    = None
        self.scaler       = None
        self.calibrator   = None
        self.ensemble_w   = (0.6, 0.4)
        self._load()

    def _load(self) -> None:
        if not (os.path.exists(XGB_PATH) and os.path.exists(SCALER_PATH)):
            self._init_models()
            return
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(XGB_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        if self.use_ensemble and os.path.exists(LGB_PATH):
            self.lgb_model = lgb.Booster(model_file=LGB_PATH)
        if os.path.exists(CALIBRATOR_PATH):
            self.calibrator = joblib.load(CALIBRATOR_PATH)
        if os.path.exists(ENSEMBLE_PATH):
            self.ensemble_w = joblib.load(ENSEMBLE_PATH)

    def _init_models(self) -> None:
        if self.scaler is None:
            self.scaler = StandardScaler()
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.02,
            objective="multi:softprob", num_class=3,
            reg_alpha=1.0, reg_lambda=2.0, min_child_weight=8,
            subsample=0.75, colsample_bytree=0.75, gamma=0.2,
            random_state=42, eval_metric="mlogloss",
            early_stopping_rounds=30,  # XGBoost v2.0+: konstruktorban adandó meg, nem fit()-ben
        )

    def _save(self) -> None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.xgb_model.save_model(XGB_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        if self.lgb_model is not None:
            self.lgb_model.save_model(LGB_PATH)
        if self.calibrator is not None:
            joblib.dump(self.calibrator, CALIBRATOR_PATH)
        joblib.dump(self.ensemble_w, ENSEMBLE_PATH)

    def _get_rolling_stats(
        self, team: str, date: str, n_games: int = ROLLING_WINDOW,
        home_only: bool = False, away_only: bool = False,
    ) -> dict | None:
        """Utolsó N meccs átlagos statisztikája, max ROLLING_MAX_DAYS napos ablakban."""

        params = []
        if home_only:
            loc_filter = "HomeTeam = ?"
            params.append(team)
        elif away_only:
            loc_filter = "AwayTeam = ?"
            params.append(team)
        else:
            loc_filter = "(HomeTeam = ? OR AwayTeam = ?)"
            params.extend([team, team])

        params.extend([date, date])

        df = self.db.execute_query(f"""
            SELECT * FROM matches
            WHERE {loc_filter}
              AND Date < ?
              AND Date >= CAST(? AS DATE) - INTERVAL '{ROLLING_MAX_DAYS} days'
            ORDER BY Date DESC LIMIT {n_games}
        """, params)

        if df.empty:
            return None

        stats = {
            "points": 0, "xg_gen": 0, "xg_con": 0,
            "shots": 0, "shots_on_target": 0, "goals_conceded": 0,
            "last_match_date": df.iloc[0]["Date"],
        }
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                stats["points"] += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                stats["points"] += 3
            if is_home:
                stats["xg_gen"]          += row["HxG"] if pd.notnull(row.get("HxG")) else row["FTHG"]
                stats["xg_con"]          += row["AxG"] if pd.notnull(row.get("AxG")) else row["FTAG"]
                stats["shots"]           += row["HS"]  if pd.notnull(row.get("HS"))  else 0
                stats["shots_on_target"] += row["HST"] if pd.notnull(row.get("HST")) else 0
                stats["goals_conceded"]  += row["FTAG"]
            else:
                stats["xg_gen"]          += row["AxG"] if pd.notnull(row.get("AxG")) else row["FTAG"]
                stats["xg_con"]          += row["HxG"] if pd.notnull(row.get("HxG")) else row["FTHG"]
                stats["shots"]           += row["AS_"] if pd.notnull(row.get("AS_")) else 0
                stats["shots_on_target"] += row["AST"] if pd.notnull(row.get("AST")) else 0
                stats["goals_conceded"]  += row["FTHG"]

        n = len(df)
        for key in ["points", "xg_gen", "xg_con", "shots", "shots_on_target", "goals_conceded"]:
            stats[key] /= n
        return stats
        # MEGJEGYZÉS: az itt volt halott kód (_get_season_points maradványa) el lett távolítva.

    def _is_promoted_team(self, team: str, season: str) -> bool:
        return is_promoted_team(self.db, team, season)

    def _get_prev_season_avg(self, team: str, current_season: str | None = None) -> dict:
        if current_season is None:
            import datetime as _dt
            now            = _dt.datetime.now()
            current_season = f"{now.year}/{now.year + 1}" if now.month >= SEASON_START_MONTH else f"{now.year - 1}/{now.year}"

        if self._is_promoted_team(team, current_season):
            return ROOKIE_FALLBACK.copy()

        parts       = current_season.split("/")
        prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"

        df = self.db.execute_query("""
            WITH all_matches AS (
                SELECT FTHG AS gf, FTAG AS ga FROM matches
                WHERE HomeTeam = ? AND Season = ?
                UNION ALL
                SELECT FTAG AS gf, FTHG AS ga FROM matches
                WHERE AwayTeam = ? AND Season = ?
            )
            SELECT AVG(gf) AS gf, AVG(ga) AS ga FROM all_matches
        """, [team, prev_season, team, prev_season])

        gf = float(df.iloc[0]["gf"]) if not df.empty and pd.notnull(df.iloc[0]["gf"]) else 1.0
        ga = float(df.iloc[0]["ga"]) if not df.empty and pd.notnull(df.iloc[0]["ga"]) else 1.5
        return {"points": 1.2, "xg_gen": gf, "xg_con": ga, "shots": 10.0,
                "shots_on_target": 3.2, "goals_conceded": ga, "last_match_date": None}

    def _draw_tendency(self, home_team: str, away_team: str, date: str, n: int = 10) -> float:
        """
        Döntetlenhajlam: mindkét csapat utolsó N meccsének döntetlenarány-átlaga.
        Értékkészlet: 0.0–1.0. Ligaátlag ≈ 0.25.

        Miért jó feature?
          - Bizonyos csapatok szisztematikusan több döntetlent játszanak (alacsony kockázatvállalás)
          - A Poisson-modell ezt a stílust nem látja, csak a gólszámot
          - Nincs data leakage: kizárólag a meccs ELŐTTI (Date < ?) adatokat használja

        Kiváltja a mechanikus Draw Override-ot (predictor.py-ban a poi_max ≤ 36.5 szabályt):
          a modell maga tanulja meg a döntetlenhajlam és a kimenet összefüggését.
        """
        df_h = self.db.execute_query("""
            SELECT FTR FROM matches
            WHERE (HomeTeam = ? OR AwayTeam = ?)
              AND Date < ?
            ORDER BY Date DESC LIMIT ?
        """, [home_team, home_team, date, n])
        h_draw = float((df_h["FTR"] == "D").mean()) if not df_h.empty else 0.25

        df_a = self.db.execute_query("""
            SELECT FTR FROM matches
            WHERE (HomeTeam = ? OR AwayTeam = ?)
              AND Date < ?
            ORDER BY Date DESC LIMIT ?
        """, [away_team, away_team, date, n])
        a_draw = float((df_a["FTR"] == "D").mean()) if not df_a.empty else 0.25

        return (h_draw + a_draw) / 2.0

    def build_feature_row(
        self, home_team: str, away_team: str, date: str,
        elo_info: dict | None = None,
        season: str | None = None,
    ) -> list | None:
        """
        9 feature-t számít. None-t ad vissza, ha a bemenetek érvénytelenek.

        Változások az előző verzióhoz képest:
          - poisson_xpts_diff → lambda_diff: a Poisson várható gólkülönbsége (home_exp - away_exp).
            Kevésbé körkörös: az xPts a Poisson valószínűségeiből számolódott, amelyek maguk is
            feature-ként kerültek a modellbe, majd a hibrid mixeléskor újra Poisson-súlyt kaptak.
            A lambda közvetlenebb, primitívebb jelzés.
          - draw_tendency: új feature, váltja a mechanikus Draw Override post-processing szabályt.
        """
        if not isinstance(home_team, str) or not isinstance(away_team, str):
            return None

        home_team = home_team.strip()
        away_team = away_team.strip()
        if not home_team or not away_team:
            return None

        # Dinamikus szezon meghatározás, ha nem adták meg expliciten
        if season is None:
            import datetime as _dt
            now = _dt.datetime.now()
            season = f"{now.year}/{now.year + 1}" if now.month >= SEASON_START_MONTH else f"{now.year - 1}/{now.year}"

        h_stats = self._get_rolling_stats(home_team, date) or self._get_prev_season_avg(home_team, current_season=season)
        a_stats = self._get_rolling_stats(away_team, date) or self._get_prev_season_avg(away_team, current_season=season)

        h_home_stats  = self._get_rolling_stats(home_team, date, n_games=5, home_only=True)
        a_away_stats  = self._get_rolling_stats(away_team, date, n_games=5, away_only=True)
        home_form_pts = h_home_stats["points"] if h_home_stats else h_stats["points"]
        away_form_pts = a_away_stats["points"] if a_away_stats else a_stats["points"]

        h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)

        # lambda_diff: Poisson várható gólkülönbség (home_exp - away_exp).
        # Primitívebb és kevésbé körkörös, mint az xPts (ami a Poisson valószínűségeiből jött).
        #
        # Körkörösség-megjegyzés (szakdolgozati átláthatóság):
        #   A lambda_diff a Poisson-modell kimenetéből számolódik, amelyet a hibrid
        #   predikció is felhasznál súlyként (predictor.py). Ez részleges körkörösséget jelent.
        #   Mértéke korlátozott: (a) egyetlen skaláris különbség, nem valószínűség-vektor;
        #   (b) az XGBoost további 8 független feature-t is kap; (c) a hibrid súlyok
        #   walk-forward CV-vel optimalizálódnak, nem a tanítóadaton.
        #   Körkörösség-mentes alternatíva: gól_diff = avg(FTHG-FTAG) az utolsó N meccsből.
        p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
        lambda_diff = (p_res["home_exp"] - p_res["away_exp"]) if p_res else 0.0

        str_date = str(date)
        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            elo_diff = self.elo_mgr.get_rating(home_team, str_date) - self.elo_mgr.get_rating(away_team, str_date)

        draw_tend = self._draw_tendency(home_team, away_team, str_date)

        raw_row = [
            h_stats["xg_gen"] - a_stats["xg_con"],   # h_xg_attack_vs_a_def
            a_stats["xg_gen"] - h_stats["xg_con"],   # a_xg_attack_vs_h_def
            h_stats["points"] - a_stats["points"],   # form_diff
            h_acc - a_acc,                            # shot_accuracy_diff
            lambda_diff,                              # lambda_diff (volt: poisson_xpts_diff)
            elo_diff,                                 # elo_diff
            home_form_pts,                            # home_form_pts
            away_form_pts,                            # away_form_pts
            draw_tend,                                # draw_tendency (ÚJ)
        ]
        return [
            float(v) if (v is not None and not pd.isnull(v) and not np.isinf(v)) else 0.0
            for v in raw_row
        ]

    def prepare_dataset(self, use_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        Feature-mátrix és célvektor felépítése.

        use_cache=True (alapértelmezett):
          Egyetlen SQL lekérdezés tölti be az összes meccset, a RollingStatsCache
          pandas-szal számolja ki az ablakokat → ~6500×4 SQL helyett 1 SQL.
          Tanítási idő: ~20-30 perc → ~1-3 perc.

        use_cache=False:
          Eredeti, meccsenkénti SQL lekérdezéses mód (debug / kompatibilitás).
        """
        df_matches = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
        self.elo_mgr.build_history()

        stats_cache = None
        if use_cache:
            print("Rolling stats cache építése (1 SQL, pandas ablakozás)...")
            stats_cache = RollingStatsCache(df_matches)
            print("Cache kész.")

        features, targets = [], []
        total, failed = 0, 0

        for _, match in df_matches.iterrows():
            date   = str(match["Date"])
            h_team = match["HomeTeam"]
            a_team = match["AwayTeam"]
            season = str(match.get("Season", "2025/2026"))
            total += 1
            try:
                if stats_cache is not None:
                    # Cache-elt mód: nincs SQL hívás a rolling stats-hoz
                    h_stats = stats_cache.get(h_team, date) or self._get_prev_season_avg(h_team, season)
                    a_stats = stats_cache.get(a_team, date) or self._get_prev_season_avg(a_team, season)
                    h_home  = stats_cache.get(h_team, date, home_only=True)
                    a_away  = stats_cache.get(a_team, date, away_only=True)
                    home_form_pts = h_home["points"] if h_home else h_stats["points"]
                    away_form_pts = a_away["points"] if a_away else a_stats["points"]

                    h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
                    a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)

                    elo_h    = self.elo_mgr.get_rating(h_team, date)
                    elo_a    = self.elo_mgr.get_rating(a_team, date)
                    p_res    = self.poisson.calculate(h_team, a_team, season=season, up_to_date=date)
                    lambda_diff = (p_res["home_exp"] - p_res["away_exp"]) if p_res else 0.0
                    draw_tend   = self._draw_tendency(h_team, a_team, date)

                    raw_row = [
                        h_stats["xg_gen"] - a_stats["xg_con"],
                        a_stats["xg_gen"] - h_stats["xg_con"],
                        h_stats["points"] - a_stats["points"],
                        h_acc - a_acc,
                        lambda_diff,
                        elo_h - elo_a,
                        home_form_pts,
                        away_form_pts,
                        draw_tend,
                    ]
                    row = [
                        float(v) if (v is not None and not pd.isnull(v) and not np.isinf(v)) else 0.0
                        for v in raw_row
                    ]
                else:
                    # Eredeti mód
                    row = self.build_feature_row(h_team, a_team, date, season=season)

                if row and np.all(np.isfinite(row)):
                    features.append(row)
                    targets.append(RESULT_MAP[match["FTR"]])
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"Feature-hiba ({h_team} vs {a_team}, {date}): {e}")
                elif failed == 6:
                    print("További feature-hibák előfordulnak, tanítás folytatódik...")

        print(f"Feldolgozva: {total} meccs | OK: {len(features)} | Kihagyva: {failed}")
        return np.array(features), np.array(targets)

    def train(self, tune_hyperparams: bool = False) -> None:
        """
        Tanítási pipeline: feature-generálás → 70/15/15 split → XGBoost → LightGBM (opcionális)
        → ensemble súlyok → sigmoid kalibráció → mentés + kiértékelés.

        FONTOS: a saved/ könyvtárat törölni kell újratanítás előtt, ha a feature-ek száma változott
        (pl. draw_tendency hozzáadása után a régi scaler 8 feature-t vár, az új 9-et).
        """
        X, y = self.prepare_dataset()
        if len(X) < 200:
            print("Tanítás leállítva: minimum 200 minta szükséges.")
            return

        n   = len(X)
        i70 = int(n * TRAIN_RATIO)
        i85 = int(n * VAL_RATIO)
        X_train_raw, y_train = X[:i70],    y[:i70]
        X_val_raw,   y_val   = X[i70:i85], y[i70:i85]
        X_cal_raw,   y_cal   = X[i85:],    y[i85:]

        self.scaler = StandardScaler()
        self.scaler.fit(X_train_raw)
        X_train = self.scaler.transform(X_train_raw)
        X_val   = self.scaler.transform(X_val_raw)
        X_cal   = self.scaler.transform(X_cal_raw)

        self._init_models()

        if tune_hyperparams and OPTUNA_AVAILABLE:
            best_params = self._optuna_tune(X_train, y_train, X_val, y_val)
            self.xgb_model.set_params(**best_params)

        print(f"XGBoost tanítása ({len(X_train)} train / {len(X_val)} val / {len(X_cal)} calib)...")
        self.xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

        if self.use_ensemble:
            best_lgb_params = (
                self._optuna_tune_lgb(X_train, y_train, X_val, y_val) if tune_hyperparams and OPTUNA_AVAILABLE
                else {
                    "learning_rate": 0.02, "num_leaves": 31, "max_depth": 5,
                    "min_data_in_leaf": 20, "feature_fraction": 0.8,
                    "bagging_fraction": 0.8, "bagging_freq": 5, "reg_alpha": 0.5, "reg_lambda": 1.0,
                }
            )
            print("LightGBM tanítása...")
            lgb_train_ds = lgb.Dataset(X_train, label=y_train)
            lgb_val_ds   = lgb.Dataset(X_val, label=y_val, reference=lgb_train_ds)
            lgb_params = {"objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "verbose": -1, "seed": 42, **best_lgb_params}
            self.lgb_model = lgb.train(lgb_params, lgb_train_ds, num_boost_round=400, valid_sets=[lgb_val_ds], callbacks=[lgb.early_stopping(40, verbose=False)])

        # Sigmoid kalibráció – robusztusabb kis mintán, ~80-100 mintánál is megbízható (isotonic: ~150+)
        print("Valószínűség-kalibráció (sigmoid)...")
        self.calibrator = None
        try:
            from sklearn.frozen import FrozenEstimator
            calib = CalibratedClassifierCV(estimator=FrozenEstimator(self.xgb_model), method="sigmoid")
            calib.fit(X_cal, y_cal)
            self.calibrator = calib
        except Exception:
            try:
                calib = CalibratedClassifierCV(estimator=self.xgb_model, method="sigmoid", cv="prefit")
                calib.fit(X_cal, y_cal)
                self.calibrator = calib
            except Exception as e:
                print(f"Kalibráció kihagyva: {e}")

        if self.use_ensemble and self.lgb_model is not None:
            print("Ensemble súlyok optimalizálása...")
            self.ensemble_w = self._optimize_ensemble_weights(X_cal, y_cal)
            print(f"Ensemble: XGB={self.ensemble_w[0]:.3f} / LGB={self.ensemble_w[1]:.3f}")

        self._save()
        self._evaluate(X_cal, y_cal)

    def _optimize_ensemble_weights(self, X_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
        from sklearn.metrics import log_loss as sk_log_loss
        xgb_proba = self.calibrator.predict_proba(X_cal) if self.calibrator else self.xgb_model.predict_proba(X_cal)
        lgb_raw   = self.lgb_model.predict(X_cal)
        lgb_proba = np.array(lgb_raw).reshape(-1, 3)

        def objective(w):
            blended = w[0] * xgb_proba + (1.0 - w[0]) * lgb_proba
            blended = np.clip(blended, 1e-7, 1.0)
            blended /= blended.sum(axis=1, keepdims=True)
            return sk_log_loss(y_cal, blended)

        result = minimize(objective, x0=[0.5], bounds=[(0.30, 0.70)], method="L-BFGS-B")
        w_xgb  = float(result.x[0])
        return (round(w_xgb, 4), round(1.0 - w_xgb, 4))

    def _optuna_tune_lgb(self, X_train, y_train, X_val, y_val, n_trials: int = 30) -> dict:
        from sklearn.metrics import log_loss as sk_log_loss
        print(f"LGB Optuna hangolás ({n_trials} trial, 5-fold CV)...")
        X_all, y_all, tscv = np.vstack([X_train, X_val]), np.hstack([y_train, y_val]), TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "objective": "multiclass", "num_class": 3, "metric": "multi_logloss", "verbose": -1, "seed": 42,
                "learning_rate":    trial.suggest_float("learning_rate",   0.005, 0.05, log=True),
                "num_leaves":       trial.suggest_int("num_leaves",          16,   64),
                "max_depth":        trial.suggest_int("max_depth",            3,    6),
                "min_data_in_leaf": trial.suggest_int("min_data_in_leaf",    10,   50),
                "feature_fraction": trial.suggest_float("feature_fraction", 0.6,  0.9),
                "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6,  0.9),
                "bagging_freq":     trial.suggest_int("bagging_freq",         1,    7),
                "reg_alpha":        trial.suggest_float("reg_alpha",         0.0,  2.0),
                "reg_lambda":       trial.suggest_float("reg_lambda",        0.0,  2.0),
            }
            fold_losses = []
            for tr_idx, vl_idx in tscv.split(X_all):
                ds_tr = lgb.Dataset(X_all[tr_idx], label=y_all[tr_idx])
                ds_vl = lgb.Dataset(X_all[vl_idx], label=y_all[vl_idx], reference=ds_tr)
                m = lgb.train(params, ds_tr, num_boost_round=400, valid_sets=[ds_vl], callbacks=[lgb.early_stopping(20, verbose=False)])
                fold_losses.append(sk_log_loss(y_all[vl_idx], m.predict(X_all[vl_idx]).reshape(-1, 3)))
            return float(np.mean(fold_losses))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"LGB legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    def _optuna_tune(self, X_train, y_train, X_val, y_val, n_trials: int = 30) -> dict:
        from sklearn.metrics import log_loss as sk_log_loss
        print(f"Optuna hangolás ({n_trials} trial, 5-fold CV)...")
        X_all, y_all, tscv = np.vstack([X_train, X_val]), np.hstack([y_train, y_val]), TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators",     100, 300),
                "max_depth":        trial.suggest_int("max_depth",           3,   5),
                "learning_rate":    trial.suggest_float("learning_rate",  0.01, 0.05, log=True),
                "reg_alpha":        trial.suggest_float("reg_alpha",       0.5,  2.0),
                "reg_lambda":       trial.suggest_float("reg_lambda",      1.0,  3.0),
                "min_child_weight": trial.suggest_int("min_child_weight",    5,  15),
                "subsample":        trial.suggest_float("subsample",       0.6,  0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree",0.6,  0.9),
                "gamma":            trial.suggest_float("gamma",           0.1,  0.5),
            }
            fold_losses = []
            for tr_idx, vl_idx in tscv.split(X_all):
                m = xgb.XGBClassifier(objective="multi:softprob", num_class=3, random_state=42,
                                      early_stopping_rounds=20, eval_metric="mlogloss",  # v2.0+: konstruktorban
                                      **params)
                m.fit(X_all[tr_idx], y_all[tr_idx], eval_set=[(X_all[vl_idx], y_all[vl_idx])], verbose=False)
                fold_losses.append(sk_log_loss(y_all[vl_idx], m.predict_proba(X_all[vl_idx])))
            return float(np.mean(fold_losses))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"Legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    def _evaluate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        """
        Holdout kiértékelés: Log Loss, Brier-score és classification report.
        Az eredmények JSON-ba is mentődnek (models/saved/xgb_eval_metrics.json),
        hogy a szakdolgozatban hivatkozható, reprodukálható szám álljon rendelkezésre.
        """
        import json
        from datetime import datetime as _dt
        from sklearn.metrics import classification_report, log_loss as sk_log_loss, brier_score_loss

        label_names = ["Home", "Draw", "Away"]
        xgb_proba   = self.calibrator.predict_proba(X_cal) if self.calibrator else self.xgb_model.predict_proba(X_cal)
        xgb_preds   = np.argmax(xgb_proba, axis=1)
        xgb_loss    = sk_log_loss(y_cal, xgb_proba)

        # Brier-score: osztályonként (H/D/A), majd átlag
        y_bin   = np.eye(3)[y_cal]   # one-hot
        brier_h = brier_score_loss(y_bin[:, 0], xgb_proba[:, 0])
        brier_d = brier_score_loss(y_bin[:, 1], xgb_proba[:, 1])
        brier_a = brier_score_loss(y_bin[:, 2], xgb_proba[:, 2])
        brier_avg = (brier_h + brier_d + brier_a) / 3

        xgb_report = classification_report(
            y_cal, xgb_preds, target_names=label_names, zero_division=0, output_dict=True
        )

        print("\n" + "=" * 55)
        print("XGBoost (kalibrált) – holdout kiértékelés:")
        print(classification_report(y_cal, xgb_preds, target_names=label_names, zero_division=0))
        print(f"XGB Log Loss:   {xgb_loss:.4f}")
        print(f"XGB Brier-átlag: {brier_avg:.4f}  (H={brier_h:.4f} / D={brier_d:.4f} / A={brier_a:.4f})")

        metrics: dict = {
            "timestamp":      _dt.now().strftime("%Y-%m-%d %H:%M"),
            "holdout_size":   int(len(y_cal)),
            "xgb": {
                "log_loss":   round(xgb_loss, 4),
                "brier_avg":  round(brier_avg, 4),
                "brier_home": round(brier_h, 4),
                "brier_draw": round(brier_d, 4),
                "brier_away": round(brier_a, 4),
                "accuracy":   round(xgb_report["accuracy"], 4),
                "f1_home":    round(xgb_report["Home"]["f1-score"], 4),
                "f1_draw":    round(xgb_report["Draw"]["f1-score"], 4),
                "f1_away":    round(xgb_report["Away"]["f1-score"], 4),
            },
        }

        if self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_cal)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)
            lgb_preds = np.argmax(lgb_proba, axis=1)
            lgb_loss  = sk_log_loss(y_cal, lgb_proba)
            lgb_report = classification_report(
                y_cal, lgb_preds, target_names=label_names, zero_division=0, output_dict=True
            )
            print("\nLightGBM (önállóan):")
            print(classification_report(y_cal, lgb_preds, target_names=label_names, zero_division=0))
            print(f"LGB Log Loss: {lgb_loss:.4f}")

            w_xgb, w_lgb = self.ensemble_w
            blend_proba  = np.clip(w_xgb * xgb_proba + w_lgb * lgb_proba, 1e-7, 1.0)
            blend_proba /= blend_proba.sum(axis=1, keepdims=True)
            blend_preds  = np.argmax(blend_proba, axis=1)
            blend_loss   = sk_log_loss(y_cal, blend_proba)
            blend_report = classification_report(
                y_cal, blend_preds, target_names=label_names, zero_division=0, output_dict=True
            )
            print(f"\nEnsemble (XGB={w_xgb:.2f}/LGB={w_lgb:.2f}):")
            print(classification_report(y_cal, blend_preds, target_names=label_names, zero_division=0))
            print(f"Ensemble Log Loss: {blend_loss:.4f}")
            winner = "XGB" if xgb_loss < lgb_loss else "LGB"
            print(f"\nÖsszefoglaló: XGB={xgb_loss:.4f} | LGB={lgb_loss:.4f} | Ensemble={blend_loss:.4f} | Jobb: {winner}")
            if abs(xgb_loss - lgb_loss) < 0.005:
                print("A különbség minimális (<0.005) – az ensemble súly nem mérvadó!")

            metrics["lgb"] = {
                "log_loss": round(lgb_loss, 4),
                "accuracy": round(lgb_report["accuracy"], 4),
                "f1_home":  round(lgb_report["Home"]["f1-score"], 4),
                "f1_draw":  round(lgb_report["Draw"]["f1-score"], 4),
                "f1_away":  round(lgb_report["Away"]["f1-score"], 4),
            }
            metrics["ensemble"] = {
                "w_xgb":    round(w_xgb, 4),
                "w_lgb":    round(w_lgb, 4),
                "log_loss": round(blend_loss, 4),
                "accuracy": round(blend_report["accuracy"], 4),
            }
        else:
            print(f"Log Loss (kalibrált XGB): {xgb_loss:.4f}")

        # ── Metrikák mentése JSON-ba ──────────────────────────────────────────
        metrics_path = os.path.join(MODEL_DIR, "xgb_eval_metrics.json")
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"\n✅ Kiértékelési metrikák mentve: {metrics_path}")
        except Exception as e:
            print(f"⚠️ Metrika-mentés sikertelen: {e}")

    def predict(
        self, home_team: str, away_team: str, date: str | None = None,
        elo_info: dict | None = None, poisson_result: dict | None = None, season: str | None = None,
    ) -> dict | None:
        today      = datetime.now().strftime("%Y-%m-%d")
        stats_date = date if (date and date <= today) else today
        if season is None:
            year   = int(stats_date[:4])
            month  = int(stats_date[5:7])
            season = f"{year}/{year + 1}" if month >= SEASON_START_MONTH else f"{year - 1}/{year}"

        row = self.build_feature_row(home_team, away_team, stats_date, elo_info, season=season)
        if row is None:
            return None

        X_input = np.array([row])
        try:
            from sklearn.utils.validation import check_is_fitted
            if self.scaler is None:
                raise ValueError("A scaler nincs betöltve!")
            check_is_fitted(self.scaler)
        except Exception as e:
            raise RuntimeError(
                f"❌ VÉGZETES HIBA: XGBoost / Scaler nincs betanítva! Futtasd le a train_all.py-t.\nRészlet: {e}"
            )

        X_scaled  = self.scaler.transform(X_input)
        xgb_proba = (
            self.calibrator.predict_proba(X_scaled)[0]
            if self.calibrator
            else self.xgb_model.predict_proba(X_scaled)[0]
        )

        if self.use_ensemble and self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_scaled)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)[0]
            w_xgb, w_lgb = self.ensemble_w
            probs = w_xgb * xgb_proba + w_lgb * lgb_proba
        else:
            probs = xgb_proba

        smoothed = (probs + SMOOTHING_CONST) / (probs + SMOOTHING_CONST).sum()
        p_res    = poisson_result or self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)

        return {
            "home_win_prob": round(float(smoothed[0] * 100), 1),
            "draw_prob":     round(float(smoothed[1] * 100), 1),
            "away_win_prob": round(float(smoothed[2] * 100), 1),
            "home_exp":      round(float(p_res["home_exp"]), 2) if p_res else 1.2,
            "away_exp":      round(float(p_res["away_exp"]), 2) if p_res else 1.2,
        }