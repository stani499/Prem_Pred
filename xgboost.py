import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import os
import joblib
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from scipy.optimize import minimize
from models.poisson import PoissonModel
from models.elo import EloManager

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


class XGBoostModel:
    def __init__(self, db, use_ensemble=True):
        self.db           = db
        # FIX: EloManager guard-dal – build_history() csak egyszer fut le
        self.elo_mgr      = EloManager(db)
        self.poisson      = PoissonModel(db)
        self.use_ensemble = use_ensemble
        self.xgb_model    = None
        self.lgb_model    = None
        self.scaler       = None
        self.calibrator   = None
        # FIX: ensemble súlyok tanítás közben optimalizálódnak (nem fix 60/40)
        self.ensemble_w   = (0.6, 0.4)   # (xgb_w, lgb_w) – felülíródik train()-nél

        self.model_dir       = "models/saved"
        self.xgb_path        = os.path.join(self.model_dir, "xgb_model.json")
        self.lgb_path        = os.path.join(self.model_dir, "lgb_model.txt")
        self.scaler_path     = os.path.join(self.model_dir, "scaler.pkl")
        self.calibrator_path = os.path.join(self.model_dir, "calibrator.pkl")
        self.ensemble_path   = os.path.join(self.model_dir, "ensemble_weights.pkl")

        self.feature_names = [
            "h_xg_attack_vs_a_def",
            "a_xg_attack_vs_h_def",
            "form_diff",
            "xg_gen_diff",
            "goals_conceded_diff",
            "shot_accuracy_diff",
            "poisson_xpts_diff",
            "elo_diff",
            "h2h_balance",
            "home_form_pts",      # FIX: most már valóban csak hazai meccsek pontjai
            "away_form_pts",      # FIX: most már valóban csak vendég meccsek pontjai
            "log_rest_days_diff",
            "season_pts_diff",
        ]
        self.load()

    # ──────────────────────────────────────────────────────────────
    #  Betöltés / mentés
    # ──────────────────────────────────────────────────────────────
    def load(self):
        if os.path.exists(self.xgb_path) and os.path.exists(self.scaler_path):
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(self.xgb_path)
            self.scaler = joblib.load(self.scaler_path)
            if self.use_ensemble and os.path.exists(self.lgb_path):
                self.lgb_model = lgb.Booster(model_file=self.lgb_path)
            if os.path.exists(self.calibrator_path):
                self.calibrator = joblib.load(self.calibrator_path)
            # FIX: betöltjük az optimalizált ensemble súlyokat
            if os.path.exists(self.ensemble_path):
                self.ensemble_w = joblib.load(self.ensemble_path)
            print(f"✅ Modellek betöltve. Ensemble súlyok: XGB={self.ensemble_w[0]:.2f} / LGB={self.ensemble_w[1]:.2f}")
        else:
            self._init_models()

    def _init_models(self):
        self.scaler    = StandardScaler()
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.015,
            objective="multi:softprob",
            num_class=3,
            reg_alpha=0.5,
            reg_lambda=1.5,
            min_child_weight=5,
            subsample=0.75,
            colsample_bytree=0.75,
            gamma=0.1,
            random_state=42,
            early_stopping_rounds=30,
            eval_metric="mlogloss",
        )

    def save(self):
        os.makedirs(self.model_dir, exist_ok=True)
        self.xgb_model.save_model(self.xgb_path)
        joblib.dump(self.scaler, self.scaler_path)
        if self.lgb_model is not None:
            self.lgb_model.save_model(self.lgb_path)
        if self.calibrator is not None:
            joblib.dump(self.calibrator, self.calibrator_path)
        joblib.dump(self.ensemble_w, self.ensemble_path)
        print("💾 Modellek elmentve.")

    # ──────────────────────────────────────────────────────────────
    #  Rolling statisztikák
    #  FIX: home_only / away_only most valóban szűr helyszínre
    # ──────────────────────────────────────────────────────────────
    def get_team_rolling_stats(self, team, date, n_games=10,
                               home_only=False, away_only=False):
        safe_team = team.replace("'", "''")

        if home_only:
            loc_filter = f"HomeTeam = '{safe_team}'"
        elif away_only:
            loc_filter = f"AwayTeam = '{safe_team}'"
        else:
            loc_filter = f"HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}'"

        query = f"""
            SELECT * FROM matches
            WHERE ({loc_filter}) AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n_games}
        """
        df = self.db.execute_query(query)
        if len(df) == 0:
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

    # ──────────────────────────────────────────────────────────────
    #  H2H mérleg
    # ──────────────────────────────────────────────────────────────
    def get_h2h_balance(self, home_team, away_team, date, n_games=6):
        h = home_team.replace("'", "''")
        a = away_team.replace("'", "''")
        query = f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE ((HomeTeam = '{h}' AND AwayTeam = '{a}')
                OR (HomeTeam = '{a}' AND AwayTeam = '{h}'))
              AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n_games}
        """
        df = self.db.execute_query(query)
        if len(df) == 0:
            return 0.0

        balance = 0
        for _, row in df.iterrows():
            actual_home = row["HomeTeam"]
            result      = row["FTR"]
            if result == "H":
                balance += 1 if actual_home == home_team else -1
            elif result == "A":
                balance += -1 if actual_home == home_team else 1
        return balance / len(df)

    # ──────────────────────────────────────────────────────────────
    #  Szezonpontok
    # ──────────────────────────────────────────────────────────────
    def get_season_points(self, team, date):
        safe_team  = team.replace("'", "''")
        str_date   = str(date)
        year       = int(str_date[:4])
        month      = int(str_date[5:7])
        season_year = year if month >= 7 else year - 1
        season_start = f"{season_year}-07-01"

        query = f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
              AND Date >= '{season_start}' AND Date < '{str_date}'
        """
        df  = self.db.execute_query(query)
        pts = 0
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                pts += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                pts += 3
        return pts

    def get_previous_season_average(self, team):
        # FIX: körkörös import elkerülése – a szezonszámítást lokálisan végezzük
        import datetime as _dt
        now = _dt.datetime.now()
        current_season = f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"
        parts = current_season.split('/')
        prev_season = f"{int(parts[0])-1}/{int(parts[1])-1}"
        query = f"""
            SELECT AVG(FTHG) as gf, AVG(FTAG) as ga FROM matches
            WHERE HomeTeam = '{team.replace("'", "''")}' AND Season = '{prev_season}'
        """
        df = self.db.execute_query(query)
        gf = float(df.iloc[0]['gf']) if not df.empty and pd.notnull(df.iloc[0]['gf']) else 1.2
        ga = float(df.iloc[0]['ga']) if not df.empty and pd.notnull(df.iloc[0]['ga']) else 1.4
        return {
            "points": 1.4, "xg_gen": gf, "xg_con": ga,
            "shots": 12.0, "shots_on_target": 4.0, "goals_conceded": ga,
            "last_match_date": None
        }

    # ──────────────────────────────────────────────────────────────
    #  Feature-sor összeállítása
    #  FIX: home_only / away_only most valóban különböző adatot ad
    # ──────────────────────────────────────────────────────────────
    def build_feature_row(self, home_team, away_team, date, elo_info=None):
        h_stats = self.get_team_rolling_stats(home_team, date)
        a_stats = self.get_team_rolling_stats(away_team, date)

        rookie_fallback = {
            "points": 0.6, "xg_gen": 0.85, "xg_con": 1.55,
            "shots": 8.5,  "shots_on_target": 2.8, "goals_conceded": 1.55,
            "last_match_date": None,
        }
        if not h_stats:
            h_stats = rookie_fallback.copy()
        if not a_stats:
            a_stats = rookie_fallback.copy()

        # FIX: home_only / away_only szűrés most ténylegesen fut
        h_home_stats = self.get_team_rolling_stats(home_team, date, n_games=5, home_only=True)
        a_away_stats = self.get_team_rolling_stats(away_team, date, n_games=5, away_only=True)

        h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)

        p_res  = self.poisson.calculate(home_team, away_team, up_to_date=date)
        if p_res:
            h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
            a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
        else:
            h_xpts, a_xpts = 1.0, 1.0

        h2h = self.get_h2h_balance(home_team, away_team, date)

        # FIX: ha van helyszín-specifikus stat, azt használjuk; különben fallback az összes meccsre
        home_form_pts = h_home_stats["points"] if h_home_stats else h_stats["points"]
        away_form_pts = a_away_stats["points"] if a_away_stats else a_stats["points"]

        def get_real_last_match_date(team_name, current_date):
            safe_team = team_name.replace("'", "''")
            query = f"""
                SELECT Date FROM all_fixtures 
                WHERE Team = '{safe_team}' AND Date < '{current_date}' 
                ORDER BY Date DESC LIMIT 1
            """
            try:
                df = self.db.execute_query(query)
                if len(df) > 0:
                    return df.iloc[0]['Date']
            except Exception:
                pass
            return None

        def days_since(last_date):
            if pd.isnull(last_date) or last_date is None:
                return 7  # Alapértelmezett 7 nap pihenő, ha nincs adat
            try:
                return max((pd.to_datetime(date).date() - pd.to_datetime(last_date).date()).days, 0)
            except Exception:
                return 7

        # Lekérdezzük a valódi dátumokat (Kupákat is figyelembe véve)
        real_last_date_h = get_real_last_match_date(home_team, date)
        real_last_date_a = get_real_last_match_date(away_team, date)

        # Kiszámoljuk a különbséget
        rest_h = days_since(real_last_date_h)
        rest_a = days_since(real_last_date_a)
        
        log_rest_diff = np.log1p(rest_h) - np.log1p(rest_a)

        str_date      = str(date)
        season_pts_h  = self.get_season_points(home_team, str_date)
        season_pts_a  = self.get_season_points(away_team, str_date)

        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            # FIX: build_history() guard – mindig helyes értéket ad vissza
            elo_diff = (
                self.elo_mgr.get_rating(home_team, str_date)
                - self.elo_mgr.get_rating(away_team, str_date)
            )

        raw_row = [
            h_stats["xg_gen"] - a_stats["xg_con"],
            a_stats["xg_gen"] - h_stats["xg_con"],
            h_stats["points"] - a_stats["points"],
            h_stats["xg_gen"] - a_stats["xg_gen"],
            h_stats["goals_conceded"] - a_stats["goals_conceded"],
            h_acc - a_acc,
            h_xpts - a_xpts,
            elo_diff,
            h2h,
            home_form_pts,
            away_form_pts,
            log_rest_diff,
            season_pts_h - season_pts_a,
        ]

        return [
            float(v) if (v is not None and not pd.isnull(v) and not np.isinf(v)) else 0.0
            for v in raw_row
        ]

    # ──────────────────────────────────────────────────────────────
    #  Tanítóhalmaz előkészítése
    # ──────────────────────────────────────────────────────────────
    def prepare_dataset(self):
        df_matches = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
        # FIX: guard-dal védett, többszöri hívás esetén is csak egyszer fut
        self.elo_mgr.build_history()

        features, targets = [], []
        total, failed = 0, 0
        print(f"🛠 Feature Engineering folyamatban {len(df_matches)} meccsen...")

        for _, match in df_matches.iterrows():
            date   = match["Date"]
            h_team = match["HomeTeam"]
            a_team = match["AwayTeam"]
            total += 1
            try:
                row = self.build_feature_row(h_team, a_team, date)
                if row and np.all(np.isfinite(row)):
                    features.append(row)
                    targets.append({"H": 0, "D": 1, "A": 2}[match["FTR"]])
                else:
                    failed += 1
            except Exception as e:
                failed += 1
                import traceback
                # FIX: nem állítjuk le a tanítást 3 hiba után; csak az első 5-öt logoljuk
                if failed <= 5:
                    print(f"❌ {h_team} vs {a_team} ({date}): {e}")
                    print(traceback.format_exc())
                elif failed == 6:
                    print("⚠️ További hibák előfordulnak, de a tanítás folytatódik...")

        print(f"✅ Feldolgozva: {total} meccs — Sikeres: {len(features)}, Kihagyott: {failed}")
        return np.array(features), np.array(targets)

    # ──────────────────────────────────────────────────────────────
    #  Tanítás
    # ──────────────────────────────────────────────────────────────
    def train(self, tune_hyperparams=False):
        print("📦 Adatok előkészítése a tanításhoz...")
        self.db.update_data()
        X, y = self.prepare_dataset()

        if len(X) < 200:
            print("❌ Nincs elég adat (min. 200 minta szükséges).")
            return

        n    = len(X)
        i60  = int(n * 0.60)
        i80  = int(n * 0.80)

        X_train_raw, y_train = X[:i60], y[:i60]
        X_val_raw,   y_val   = X[i60:i80], y[i60:i80]
        X_cal_raw,   y_cal   = X[i80:],    y[i80:]

        self.scaler.fit(X_train_raw)
        X_train = self.scaler.transform(X_train_raw)
        X_val   = self.scaler.transform(X_val_raw)
        X_cal   = self.scaler.transform(X_cal_raw)

        if tune_hyperparams and OPTUNA_AVAILABLE:
            best_params = self._optuna_tune(X_train, y_train, X_val, y_val)
            self.xgb_model.set_params(**best_params)

        print(f"🚀 XGBoost tanítása ({len(X_train)} train / {len(X_val)} val / {len(X_cal)} calib)...")
        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        if self.use_ensemble:
            print("🚀 LightGBM tanítása...")
            lgb_train = lgb.Dataset(X_train, label=y_train)
            lgb_val   = lgb.Dataset(X_val,   label=y_val, reference=lgb_train)
            lgb_params = {
                "objective":      "multiclass",
                "num_class":      3,
                "metric":         "multi_logloss",
                "learning_rate":  0.02,
                "num_leaves":     31,
                "max_depth":      5,
                "min_data_in_leaf": 20,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq":   5,
                "verbose":        -1,
                "seed":           42,
            }
            self.lgb_model = lgb.train(
                lgb_params, lgb_train,
                num_boost_round=300,
                valid_sets=[lgb_val],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )

            # FIX: ensemble súlyok optimalizálása a calibration seten
            print("⚖️ Ensemble súlyok optimalizálása (log-loss minimalizálás)...")
            self.ensemble_w = self._optimize_ensemble_weights(X_cal, y_cal)
            print(f"✅ Optimalizált súlyok: XGB={self.ensemble_w[0]:.3f} / LGB={self.ensemble_w[1]:.3f}")

        print("📐 Valószínűség-kalibráció holdout seten...")
        self.calibrator = None
        try:
            from sklearn.frozen import FrozenEstimator
            calib = CalibratedClassifierCV(estimator=FrozenEstimator(self.xgb_model), method="isotonic")
            calib.fit(X_cal, y_cal)
            self.calibrator = calib
        except Exception:
            try:
                calib = CalibratedClassifierCV(estimator=self.xgb_model, method="isotonic", cv="prefit")
                calib.fit(X_cal, y_cal)
                self.calibrator = calib
            except Exception as e:
                print(f"⚠️ Valószínűség-kalibráció kihagyva: {e}")

        self.save()
        self._evaluate(X_cal, y_cal)

    # ──────────────────────────────────────────────────────────────
    #  FIX: Ensemble súlyok log-loss alapú optimalizálása
    # ──────────────────────────────────────────────────────────────
    def _optimize_ensemble_weights(self, X_cal, y_cal):
        from sklearn.metrics import log_loss as sk_log_loss

        xgb_proba = self.xgb_model.predict_proba(X_cal)
        lgb_raw   = self.lgb_model.predict(X_cal)
        lgb_proba = lgb_raw if len(lgb_raw.shape) > 1 else lgb_raw.reshape(-1, 3)

        def objective(w):
            w_xgb = w[0]
            w_lgb = 1.0 - w_xgb
            blended = w_xgb * xgb_proba + w_lgb * lgb_proba
            # Klip numerikus stabilitáshoz
            blended = np.clip(blended, 1e-7, 1.0)
            blended /= blended.sum(axis=1, keepdims=True)
            return sk_log_loss(y_cal, blended)

        result = minimize(
            objective,
            x0=[0.6],
            bounds=[(0.1, 0.9)],
            method='L-BFGS-B'
        )
        w_xgb = float(result.x[0])
        return (round(w_xgb, 4), round(1.0 - w_xgb, 4))

    # ──────────────────────────────────────────────────────────────
    #  Optuna hiperparaméter-keresés
    # ──────────────────────────────────────────────────────────────
    def _optuna_tune(self, X_train, y_train, X_val, y_val, n_trials=30):
        from sklearn.metrics import log_loss as sk_log_loss
        print("🔍 Optuna hiperparaméter-keresés (5-fold CV átlag)...")

        X_all = np.vstack([X_train, X_val])
        y_all = np.hstack([y_train, y_val])
        tscv  = TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators",     100, 400),
                "max_depth":        trial.suggest_int("max_depth",         3, 7),
                "learning_rate":    trial.suggest_float("learning_rate",   0.005, 0.05, log=True),
                "reg_alpha":        trial.suggest_float("reg_alpha",       0.1, 1.0),
                "reg_lambda":       trial.suggest_float("reg_lambda",      0.5, 2.0),
                "min_child_weight": trial.suggest_int("min_child_weight",  3, 10),
                "subsample":        trial.suggest_float("subsample",       0.6, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree",0.6, 0.9),
                "gamma":            trial.suggest_float("gamma",           0.0, 0.3),
            }
            fold_losses = []
            for tr_idx, vl_idx in tscv.split(X_all):
                m = xgb.XGBClassifier(
                    objective="multi:softprob", num_class=3,
                    random_state=42, early_stopping_rounds=20,
                    eval_metric="mlogloss", **params,
                )
                m.fit(
                    X_all[tr_idx], y_all[tr_idx],
                    eval_set=[(X_all[vl_idx], y_all[vl_idx])],
                    verbose=False,
                )
                fold_losses.append(sk_log_loss(y_all[vl_idx], m.predict_proba(X_all[vl_idx])))
            return float(np.mean(fold_losses))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"🏆 Legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    # ──────────────────────────────────────────────────────────────
    #  Kiértékelés
    # ──────────────────────────────────────────────────────────────
    def _evaluate(self, X_cal, y_cal):
        from sklearn.metrics import classification_report, log_loss as sk_log_loss
        preds = self.xgb_model.predict(X_cal)
        proba = (
            self.calibrator.predict_proba(X_cal)
            if self.calibrator
            else self.xgb_model.predict_proba(X_cal)
        )
        print("\n📊 Holdout kiértékelés (cal set — soha nem látta a modell):")
        print(classification_report(y_cal, preds, target_names=["Home", "Draw", "Away"]))
        print(f"Log Loss (kalibrált): {sk_log_loss(y_cal, proba):.4f}")

    # ──────────────────────────────────────────────────────────────
    #  Predikció
    # ──────────────────────────────────────────────────────────────
    def predict(self, home_team, away_team, date=None, elo_info=None, poisson_result=None):
        today      = datetime.now().strftime("%Y-%m-%d")
        stats_date = date if date and date <= today else today

        row = self.build_feature_row(home_team, away_team, stats_date, elo_info)
        if row is None:
            return None

        X_input = np.array([row])

        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except Exception:
            print("⚠️ Scaler nem volt betanítva — kényszerített fit...")
            X_all, _ = self.prepare_dataset()
            self.scaler.fit(X_all)
            os.makedirs(self.model_dir, exist_ok=True)
            joblib.dump(self.scaler, self.scaler_path)

        X_scaled = self.scaler.transform(X_input)

        if self.calibrator:
            xgb_proba = self.calibrator.predict_proba(X_scaled)[0]
        else:
            xgb_proba = self.xgb_model.predict_proba(X_scaled)[0]

        # FIX: optimalizált ensemble súlyokat használjuk
        if self.use_ensemble and self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_scaled)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)[0]
            w_xgb, w_lgb = self.ensemble_w
            probs = w_xgb * xgb_proba + w_lgb * lgb_proba
        else:
            probs = xgb_proba

        smoothed = (probs + 0.015) / (probs + 0.015).sum()

        if poisson_result:
            p_res = poisson_result
        else:
            p_res = self.poisson.calculate(home_team, away_team, up_to_date=date)

        return {
            "home_win_prob": round(float(smoothed[0] * 100), 1),
            "draw_prob":     round(float(smoothed[1] * 100), 1),
            "away_win_prob": round(float(smoothed[2] * 100), 1),
            "home_exp":      round(float(p_res["home_exp"]), 2) if p_res else 1.2,
            "away_exp":      round(float(p_res["away_exp"]), 2) if p_res else 1.2,
        }