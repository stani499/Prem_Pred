"""
xgboost.py – XGBoost + LightGBM ensemble modell Premier League meccsekhez.

11 feature (zajos 4 eltávolítva: log_rest_days_diff, home/away_draw_rate, h2h_draw_rate):
  1-2.  xG-támadás vs. védelem különbség (hazai, vendég)
  3-6.  Forma, xG-generálás, gólengedés, lövéspontosság különbsége
  7.    Poisson-alapú xPts különbség
  8.    Elo-rating különbség
  9-10. Helyszín-specifikus forma (hazai / vendég meccsekből)
  11.   Szezonos pontszám különbség

Architekturális változások:
  - XGBoost: szigorúbb regularizáció (max_depth 5→4, min_child_weight 5→8)
  - LightGBM: min_data_in_leaf 15→20, num_leaves 63→31
  - Sigmoid kalibráció (isotonic ~150 pontot kíván, sigmoid ~80-100-nál is megbízható)
  - 70/15/15 train/val/cal split (volt 60/20/20)
  - 400 napos rolling ablak, egységes a logisztikussal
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

RESULT_MAP      = {"H": 0, "D": 1, "A": 2}
SMOOTHING_CONST = 0.015
ROLLING_WINDOW  = 10
ROLLING_MAX_DAYS = 400
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.85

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
        "form_diff", "xg_gen_diff", "goals_conceded_diff", "shot_accuracy_diff",
        "poisson_xpts_diff", "elo_diff",
        "home_form_pts", "away_form_pts", "season_pts_diff",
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
            random_state=42, early_stopping_rounds=30, eval_metric="mlogloss",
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
        safe_team = str(team).replace("'", "''")
        if home_only:
            loc_filter = f"HomeTeam = '{safe_team}'"
        elif away_only:
            loc_filter = f"AwayTeam = '{safe_team}'"
        else:
            loc_filter = f"HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}'"

        df = self.db.execute_query(f"""
            SELECT * FROM matches
            WHERE ({loc_filter})
              AND Date < '{date}'
              AND Date >= CAST('{date}' AS DATE) - INTERVAL {ROLLING_MAX_DAYS} DAY
            ORDER BY Date DESC LIMIT {n_games}
        """)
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
                stats["shots"]           += row.get("HS",  0) or 0
                stats["shots_on_target"] += row.get("HST", 0) or 0
                stats["goals_conceded"]  += row["FTAG"]
            else:
                stats["xg_gen"]          += row["AxG"] if pd.notnull(row.get("AxG")) else row["FTAG"]
                stats["xg_con"]          += row["HxG"] if pd.notnull(row.get("HxG")) else row["FTHG"]
                stats["shots"]           += row.get("AS_", 0) or 0
                stats["shots_on_target"] += row.get("AST", 0) or 0
                stats["goals_conceded"]  += row["FTHG"]

        n = len(df)
        for key in ["points", "xg_gen", "xg_con", "shots", "shots_on_target", "goals_conceded"]:
            stats[key] /= n
        return stats

    def _get_season_points(self, team: str, date: str) -> int:
        safe_team   = str(team).replace("'", "''")
        str_date    = str(date)
        year        = int(str_date[:4])
        month       = int(str_date[5:7])
        season_year = year if month >= 7 else year - 1
        df = self.db.execute_query(f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
              AND Date >= '{season_year}-07-01' AND Date < '{str_date}'
        """)
        pts = 0
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                pts += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                pts += 3
        return pts

    def _is_promoted_team(self, team: str, season: str) -> bool:
        return is_promoted_team(self.db, team, season)

    def _get_prev_season_avg(self, team: str, current_season: str | None = None) -> dict:
        if current_season is None:
            import datetime as _dt
            now            = _dt.datetime.now()
            current_season = f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"
        if self._is_promoted_team(team, current_season):
            return ROOKIE_FALLBACK.copy()
        parts       = current_season.split("/")
        prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        safe_team   = str(team).replace("'", "''")
        df = self.db.execute_query(f"""
            SELECT AVG(FTHG) as gf, AVG(FTAG) as ga FROM matches
            WHERE HomeTeam = '{safe_team}' AND Season = '{prev_season}'
        """)
        gf = float(df.iloc[0]["gf"]) if not df.empty and pd.notnull(df.iloc[0]["gf"]) else 1.0
        ga = float(df.iloc[0]["ga"]) if not df.empty and pd.notnull(df.iloc[0]["ga"]) else 1.5
        return {"points": 1.2, "xg_gen": gf, "xg_con": ga, "shots": 10.0,
                "shots_on_target": 3.2, "goals_conceded": ga, "last_match_date": None}

    def build_feature_row(
        self, home_team: str, away_team: str, date: str,
        elo_info: dict | None = None,
        season_pts_override: tuple[int, int] | None = None,
        season: str = "2025/2026",
    ) -> list | None:
        """11 feature-t számít. None-t ad vissza, ha a bemenetek érvénytelenek."""
        if not isinstance(home_team, str) or not isinstance(away_team, str):
            return None
        home_team = home_team.strip()
        away_team = away_team.strip()
        if not home_team or not away_team:
            return None

        h_stats = self._get_rolling_stats(home_team, date) or self._get_prev_season_avg(home_team, current_season=season)
        a_stats = self._get_rolling_stats(away_team, date) or self._get_prev_season_avg(away_team, current_season=season)

        h_home_stats  = self._get_rolling_stats(home_team, date, n_games=5, home_only=True)
        a_away_stats  = self._get_rolling_stats(away_team, date, n_games=5, away_only=True)
        home_form_pts = h_home_stats["points"] if h_home_stats else h_stats["points"]
        away_form_pts = a_away_stats["points"] if a_away_stats else a_stats["points"]

        h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)

        p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
        if p_res:
            h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
            a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
        else:
            h_xpts, a_xpts = 1.0, 1.0

        str_date = str(date)
        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            elo_diff = self.elo_mgr.get_rating(home_team, str_date) - self.elo_mgr.get_rating(away_team, str_date)

        if season_pts_override is not None:
            season_pts_h, season_pts_a = season_pts_override
        else:
            season_pts_h = self._get_season_points(home_team, str_date)
            season_pts_a = self._get_season_points(away_team, str_date)

        raw_row = [
            h_stats["xg_gen"]         - a_stats["xg_con"],
            a_stats["xg_gen"]         - h_stats["xg_con"],
            h_stats["points"]         - a_stats["points"],
            h_stats["xg_gen"]         - a_stats["xg_gen"],
            h_stats["goals_conceded"] - a_stats["goals_conceded"],
            h_acc                     - a_acc,
            h_xpts                    - a_xpts,
            elo_diff,
            home_form_pts,
            away_form_pts,
            season_pts_h              - season_pts_a,
        ]
        return [
            float(v) if (v is not None and not pd.isnull(v) and not np.isinf(v)) else 0.0
            for v in raw_row
        ]

    def _build_season_points_cache(self, df_matches: pd.DataFrame) -> dict[str, dict[str, int]]:
        """Előre kiszámolja az összes meccs előtti szezonos pontszámot (cache), elkerülve az N*2 DB hívást."""
        df = df_matches.sort_values("Date").copy()
        df["Date"] = df["Date"].astype(str)
        running: dict[str, dict[str, int]] = {}
        cache:   dict[str, dict[str, int]] = {}
        for _, row in df.iterrows():
            date, season, h, a, ftr = str(row["Date"]), row.get("Season", ""), row["HomeTeam"], row["AwayTeam"], row["FTR"]
            season_pts = running.setdefault(season, {})
            if date not in cache:
                cache[date] = {}
            cache[date][h] = season_pts.get(h, 0)
            cache[date][a] = season_pts.get(a, 0)
            if ftr == "D":
                season_pts[h] = season_pts.get(h, 0) + 1
                season_pts[a] = season_pts.get(a, 0) + 1
            elif ftr == "H":
                season_pts[h] = season_pts.get(h, 0) + 3
            elif ftr == "A":
                season_pts[a] = season_pts.get(a, 0) + 3
        return cache

    def prepare_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        df_matches = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
        self.elo_mgr.build_history()
        season_pts_cache = self._build_season_points_cache(df_matches)
        features, targets = [], []
        total, failed = 0, 0
        for _, match in df_matches.iterrows():
            date, h_team, a_team = str(match["Date"]), match["HomeTeam"], match["AwayTeam"]
            total += 1
            try:
                day_cache    = season_pts_cache.get(date, {})
                row = self.build_feature_row(
                    h_team, a_team, date,
                    season_pts_override=(day_cache.get(h_team, 0), day_cache.get(a_team, 0)),
                    season=str(match.get("Season", "2025/2026")),
                )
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
        """
        self.db.update_data()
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
        lgb_proba = lgb_raw if len(lgb_raw.shape) > 1 else lgb_raw.reshape(-1, 3)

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
                                      early_stopping_rounds=20, eval_metric="mlogloss", **params)
                m.fit(X_all[tr_idx], y_all[tr_idx], eval_set=[(X_all[vl_idx], y_all[vl_idx])], verbose=False)
                fold_losses.append(sk_log_loss(y_all[vl_idx], m.predict_proba(X_all[vl_idx])))
            return float(np.mean(fold_losses))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"Legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    def _evaluate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        from sklearn.metrics import classification_report, log_loss as sk_log_loss
        xgb_proba = self.calibrator.predict_proba(X_cal) if self.calibrator else self.xgb_model.predict_proba(X_cal)
        xgb_preds = np.argmax(xgb_proba, axis=1)
        xgb_loss  = sk_log_loss(y_cal, xgb_proba)
        print("\n" + "="*55)
        print("XGBoost (kalibrált) – holdout kiértékelés:")
        print(classification_report(y_cal, xgb_preds, target_names=["Home", "Draw", "Away"]))
        print(f"XGB Log Loss: {xgb_loss:.4f}")

        if self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_cal)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)
            lgb_preds = np.argmax(lgb_proba, axis=1)
            lgb_loss  = sk_log_loss(y_cal, lgb_proba)
            print("\nLightGBM (önállóan):")
            print(classification_report(y_cal, lgb_preds, target_names=["Home", "Draw", "Away"]))
            print(f"LGB Log Loss: {lgb_loss:.4f}")

            w_xgb, w_lgb = self.ensemble_w
            blend_proba  = np.clip(w_xgb * xgb_proba + w_lgb * lgb_proba, 1e-7, 1.0)
            blend_proba /= blend_proba.sum(axis=1, keepdims=True)
            blend_preds  = np.argmax(blend_proba, axis=1)
            blend_loss   = sk_log_loss(y_cal, blend_proba)
            print(f"\nEnsemble (XGB={w_xgb:.2f}/LGB={w_lgb:.2f}):")
            print(classification_report(y_cal, blend_preds, target_names=["Home", "Draw", "Away"]))
            print(f"Ensemble Log Loss: {blend_loss:.4f}")
            winner = "XGB" if xgb_loss < lgb_loss else "LGB"
            print(f"\nÖsszefoglaló: XGB={xgb_loss:.4f} | LGB={lgb_loss:.4f} | Ensemble={blend_loss:.4f} | Jobb: {winner}")
            if abs(xgb_loss - lgb_loss) < 0.005:
                print("A különbség minimális (<0.005) – az ensemble súly nem mérvadó!")
        else:
            print(f"Log Loss (kalibrált XGB): {xgb_loss:.4f}")

    def predict(
        self, home_team: str, away_team: str, date: str | None = None,
        elo_info: dict | None = None, poisson_result: dict | None = None, season: str | None = None,
    ) -> dict | None:
        today      = datetime.now().strftime("%Y-%m-%d")
        stats_date = date if (date and date <= today) else today
        if season is None:
            year   = int(stats_date[:4])
            month  = int(stats_date[5:7])
            season = f"{year}/{year + 1}" if month >= 7 else f"{year - 1}/{year}"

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
            # Backtest közben TILOS fallback – azonnal le kell állni, hogy ne mérhessük
            # fals Poisson-eredményeket XGBoost névvel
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
        p_res    = poisson_result or self.poisson.calculate(home_team, away_team, up_to_date=date)

        return {
            "home_win_prob": round(float(smoothed[0] * 100), 1),
            "draw_prob":     round(float(smoothed[1] * 100), 1),
            "away_win_prob": round(float(smoothed[2] * 100), 1),
            "home_exp":      round(float(p_res["home_exp"]), 2) if p_res else 1.2,
            "away_exp":      round(float(p_res["away_exp"]), 2) if p_res else 1.2,
        }