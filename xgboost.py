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
from models.poisson import PoissonModel
from models.elo import EloManager
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
class XGBoostModel:
    def __init__(self, db, use_ensemble=True):
        self.db = db
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db)
        self.use_ensemble = use_ensemble
        self.xgb_model = None
        self.lgb_model = None
        self.scaler = None
        self.calibrator = None
        self.model_dir = "models/saved"
        self.xgb_path = os.path.join(self.model_dir, "xgb_model.json")
        self.lgb_path = os.path.join(self.model_dir, "lgb_model.txt")
        self.scaler_path = os.path.join(self.model_dir, "scaler.pkl")
        self.calibrator_path = os.path.join(self.model_dir, "calibrator.pkl")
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
            "home_form_pts",
            "away_form_pts",
            "rest_days_diff",
            "season_pts_diff",
        ]
        self.load()
    # ─────────────────────────────────────────────
    # Betöltés / mentés
    # ─────────────────────────────────────────────
    def load(self):
        if os.path.exists(self.xgb_path) and os.path.exists(self.scaler_path):
            self.xgb_model = xgb.XGBClassifier()
            self.xgb_model.load_model(self.xgb_path)
            self.scaler = joblib.load(self.scaler_path)
            if self.use_ensemble and os.path.exists(self.lgb_path):
                self.lgb_model = lgb.Booster(model_file=self.lgb_path)
            if os.path.exists(self.calibrator_path):
                self.calibrator = joblib.load(self.calibrator_path)
            print("✅ Modellek sikeresen betöltve.")
        else:
            self._init_models()
    def _init_models(self):
        self.scaler = StandardScaler()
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
        print("💾 Modellek elmentve.")
    # ─────────────────────────────────────────────
    # Feature Engineering
    # ─────────────────────────────────────────────
    def get_team_rolling_stats(self, team, date, n_games=5, home_only=False, away_only=False):
        safe_team = team.replace("'", "''")
        conditions = []
        if home_only:
            conditions.append(f"HomeTeam = '{safe_team}'")
        elif away_only:
            conditions.append(f"AwayTeam = '{safe_team}'")
        else:
            conditions.append(f"(HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')")
        query = f"""
            SELECT * FROM matches
            WHERE {conditions[0]} AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n_games}
        """
        df = self.db.con.execute(query).df()
        if len(df) == 0:
            return None
        stats = {
            "points": 0,
            "xg_gen": 0,
            "xg_con": 0,
            "shots": 0,
            "shots_on_target": 0,
            "goals_conceded": 0,
            "last_match_date": df.iloc[0]["Date"],
        }
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                stats["points"] += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                stats["points"] += 3
            if is_home:
                stats["xg_gen"] += row["HxG"] if pd.notnull(row.get("HxG")) else row["FTHG"]
                stats["xg_con"] += row["AxG"] if pd.notnull(row.get("AxG")) else row["FTAG"]
                stats["shots"] += row.get("HS", 0)
                stats["shots_on_target"] += row.get("HST", 0)
                stats["goals_conceded"] += row["FTAG"]
            else:
                stats["xg_gen"] += row["AxG"] if pd.notnull(row.get("AxG")) else row["FTAG"]
                stats["xg_con"] += row["HxG"] if pd.notnull(row.get("HxG")) else row["FTHG"]
                stats["shots"] += row.get("AS_", 0)
                stats["shots_on_target"] += row.get("AST", 0)
                stats["goals_conceded"] += row["FTHG"]
        n = len(df)
        for key in ["points", "xg_gen", "xg_con", "shots", "shots_on_target", "goals_conceded"]:
            stats[key] /= n
        return stats
    def get_h2h_balance(self, home_team, away_team, date, n_games=6):
        """Head-to-head mérleg: pozitív = hazai előny, negatív = vendég előny."""
        h = home_team.replace("'", "''")
        a = away_team.replace("'", "''")
        query = f"""
            SELECT FTR FROM matches
            WHERE ((HomeTeam = '{h}' AND AwayTeam = '{a}')
                OR (HomeTeam = '{a}' AND AwayTeam = '{h}'))
              AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n_games}
        """
        df = self.db.con.execute(query).df()
        if len(df) == 0:
            return 0.0
        balance = 0
        for _, row in df.iterrows():
            if row["FTR"] == "H":
                balance += 1 if row.get("HomeTeam") == home_team else -1
            elif row["FTR"] == "A":
                balance += -1 if row.get("HomeTeam") == home_team else 1
        return balance / len(df)
    def get_season_points(self, team, date):
        """Szezonbeli összesített pontszám a dátum előtt."""
        safe_team = team.replace("'", "''")
        
        # --- 🛠️ FIX: Kényszerítjük a dátumot szöveggé, hogy lehessen szeletelni [:4] ---
        str_date = str(date) 
        season_start = f"{str_date[:4]}-07-01"
        # ──────────────────────────────────────────────────────────────────────────────
        
        query = f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
              AND Date >= '{season_start}' AND Date < '{str_date}'
        """
        df = self.db.con.execute(query).df()
        pts = 0
        for _, row in df.iterrows():
            is_home = row["HomeTeam"] == team
            if row["FTR"] == "D":
                pts += 1
            elif (is_home and row["FTR"] == "H") or (not is_home and row["FTR"] == "A"):
                pts += 3
        return pts
    
    
    def build_feature_row(self, home_team, away_team, date, elo_info=None):
        h_stats = self.get_team_rolling_stats(home_team, date)
        a_stats = self.get_team_rolling_stats(away_team, date)
        
        # --- 🛠️ HELYETTESÍTŐ MENTŐÖV: Ha nincs még rolling adat (szezon eleje), kapnak alapértelmezett 0-kat ---
        if not h_stats:
            h_stats = {'points': 1.0, 'xg_gen': 1.2, 'xg_con': 1.2, 'shots': 10, 'shots_on_target': 3.5, 'goals_conceded': 1.2, 'last_match_date': None}
        if not a_stats:
            a_stats = {'points': 1.0, 'xg_gen': 1.2, 'xg_con': 1.2, 'shots': 10, 'shots_on_target': 3.5, 'goals_conceded': 1.2, 'last_match_date': None}
        # ──────────────────────────────────────────────────────────────────────────────────────────────────────

        h_home_stats = self.get_team_rolling_stats(home_team, date, home_only=True)
        a_away_stats = self.get_team_rolling_stats(away_team, date, away_only=True)
        
        h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
        
        p_res = self.poisson.calculate(home_team, away_team, up_to_date=date)
        h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
        a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
        
        h2h = self.get_h2h_balance(home_team, away_team, date)
        
        home_form_pts = h_home_stats["points"] if h_home_stats else h_stats["points"]
        away_form_pts = a_away_stats["points"] if a_away_stats else a_stats["points"]
        
        # Pihenőnapok különbsége
        def days_since(last_date):
            if pd.isnull(last_date) or last_date is None:
                return 7
            try:
                ld = pd.to_datetime(last_date).date()
                cd = pd.to_datetime(date).date()
                return max((cd - ld).days, 0)
            except:
                return 7
                
        rest_h = days_since(h_stats.get("last_match_date"))
        rest_a = days_since(a_stats.get("last_match_date"))
        
        str_date = str(date)
        season_pts_h = self.get_season_points(home_team, str_date)
        season_pts_a = self.get_season_points(away_team, str_date)
        
        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            elo_diff = self.elo_mgr.get_rating(home_team, str_date) - self.elo_mgr.get_rating(away_team, str_date)
            
        # Összeállítjuk a nyers tömböt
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
            rest_h - rest_a,
            season_pts_h - season_pts_a,
        ]
        
        # --- ÚJ, BIZTONSÁGI TISZTÍTÁS: Ha bármi NaN vagy None maradt a matek után, kitöltjük 0-val ---
        clean_row = []
        for val in raw_row:
            if val is None or pd.isnull(val) or np.isinf(val):
                clean_row.append(0.0)
            else:
                clean_row.append(float(val))
                
        return clean_row
    
    def prepare_dataset(self):
        """Végigmegy a 6 szezonon és felépíti a 13-feature alapú tanító táblát"""
        df_matches = self.db.con.execute("SELECT * FROM matches ORDER BY Date ASC").df()
        self.elo_mgr.build_history()
        
        features, targets = [], []
        print(f"🛠 Feature Engineering folyamatban {len(df_matches)} meccsen...")

        # --- DIAGNOSZTIKAI SZÁMLÁLÓK ---
        total_processed = 0
        failed_count = 0

        for _, match in df_matches.iterrows():
            date = match["Date"]
            h_team, a_team = match["HomeTeam"], match["AwayTeam"]
            total_processed += 1
            
            try:
                row = self.build_feature_row(h_team, a_team, date)
                if row and np.all(np.isfinite(row)):
                    features.append(row)
                    targets.append({"H": 0, "D": 1, "A": 2}[match["FTR"]])
                else:
                    failed_count += 1
                    # Ha a row nem véges (pl. NaN érték van benne), kiírjuk
                    if total_processed <= 5: 
                        print(f"⚠️ Nem véges adatsor ({h_team} vs {a_team}): {row}")
            except Exception as e:
                failed_count += 1
                # !!! EZ MUTATJA MEG A VALÓDI HIBÁT !!!
                import traceback
                print(f"❌ KRITIKUS GENERÁLÁSI HIBA itt: {h_team} vs {a_team} ({date})")
                print(f"Hiba oka: {str(e)}")
                print(traceback.format_exc()) # Kiírja a pontos sorszámot a build_feature_row-ból
                print("-----------------------------------------------------")
                if failed_count >= 3:
                    print("🛑 Az első 3 hiba után leállítjuk a logolást, hogy ne teljen meg a képernyő.")
                    return np.array([]), np.array([]) # Gyors kilépés az első hibáknál

        print(f"✅ Feldolgozva: {total_processed} meccs. Sikeres: {len(features)}, Hibás/Kihagyott: {failed_count}")
        return np.array(features), np.array(targets)
    # ─────────────────────────────────────────────
    # Tanítás
    # ─────────────────────────────────────────────
    def train(self, tune_hyperparams=False):
        print("📦 Ellenőrizzük a nyers adatokat a tanításhoz...")
        self.db.update_data()
        X, y = self.prepare_dataset()
        if len(X) < 200:
            print("❌ Nincs elég adat (min. 200 minta szükséges).")
            return
        X_scaled = self.scaler.fit_transform(X)
        tscv = TimeSeriesSplit(n_splits=5)
        train_idx, val_idx = list(tscv.split(X_scaled))[-1]
        X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        if tune_hyperparams and OPTUNA_AVAILABLE:
            best_params = self._optuna_tune(X_train, y_train, X_val, y_val)
            self.xgb_model.set_params(**best_params)
        print(f"🚀 XGBoost tanítása ({len(X_train)} train / {len(X_val)} val)...")
        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        if self.use_ensemble:
            print("🚀 LightGBM tanítása...")
            lgb_train = lgb.Dataset(X_train, label=y_train)
            lgb_val = lgb.Dataset(X_val, label=y_val, reference=lgb_train)
            lgb_params = {
                "objective": "multiclass",
                "num_class": 3,
                "metric": "multi_logloss",
                "learning_rate": 0.02,
                "num_leaves": 31,
                "max_depth": 5,
                "min_data_in_leaf": 20,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "verbose": -1,
                "seed": 42,
            }
            self.lgb_model = lgb.train(
                lgb_params,
                lgb_train,
                num_boost_round=300,
                valid_sets=[lgb_val],
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
        # Kalibráció
        print("📐 Valószínűség-kalibráció...")
        self.calibrator = CalibratedClassifierCV(ensemble=False)
        self.calibrator.fit(X_val, y_val)
        self.save()
        self._evaluate(X_val, y_val)
    def _optuna_tune(self, X_train, y_train, X_val, y_val, n_trials=30):
        print("🔍 Optuna hiperparaméter-keresés...")
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 7),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.05, log=True),
                "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 2.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 3, 10),
                "subsample": trial.suggest_float("subsample", 0.6, 0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 0.9),
                "gamma": trial.suggest_float("gamma", 0.0, 0.3),
            }
            model = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                random_state=42,
                early_stopping_rounds=20,
                eval_metric="mlogloss",
                **params,
            )
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            preds = model.predict(X_val)
            from sklearn.metrics import log_loss
            proba = model.predict_proba(X_val)
            return log_loss(y_val, proba)
        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"🏆 Legjobb log_loss: {study.best_value:.4f}")
        return study.best_params
    def _evaluate(self, X_val, y_val):
        from sklearn.metrics import classification_report, log_loss
        preds = self.xgb_model.predict(X_val)
        proba = self.calibrator.predict_proba(X_val) if self.calibrator else self.xgb_model.predict_proba(X_val)
        print("\n📊 Validációs eredmények:")
        print(classification_report(y_val, preds, target_names=["Home", "Draw", "Away"]))
        print(f"Log Loss: {log_loss(y_val, proba):.4f}")
    # ─────────────────────────────────────────────
    # Predikció
    # ─────────────────────────────────────────────
    def predict(self, home_team, away_team, date=None, elo_info=None):
        today = datetime.now().strftime("%Y-%m-%d")
        # Ha a meccs dátuma a jövőben van, a statisztikákat a mai napig számítjuk
        # (nincs értelme jövőbeli dátumra keresni, mert az adatbázisban nincs adat)
        stats_date = date if date and date <= today else today
        row = self.build_feature_row(home_team, away_team, stats_date, elo_info)
        if row is None:
            return None
        X_input = np.array([row])

        # --- 🛠️ ÚJ BIZTONSÁGI MENTŐÖV ---
        # Ha a scaler még nem látott adatot, itt helyben betanítjuk a meglévő adatokon
        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except:
            print("⚠️ A Scaler nem volt betanítva! Kényszerített helyi tanítás...")
            X, _ = self.prepare_dataset()
            self.scaler.fit(X)
            # El is mentjük, hogy legközelebb már jó legyen
            os.makedirs(self.model_dir, exist_ok=True)
            joblib.dump(self.scaler, self.scaler_path)
        # ────────────────────────────────

        X_scaled = self.scaler.transform(X_input)
        # XGBoost proba
        if self.calibrator:
            xgb_proba = self.calibrator.predict_proba(X_scaled)[0]
        else:
            xgb_proba = self.xgb_model.predict_proba(X_scaled)[0]
        # Ensemble átlagolás LightGBM-mel
        if self.use_ensemble and self.lgb_model is not None:
            # Biztosítjuk, hogy a LightGBM megfelelő 2D formát kapjon
            lgb_proba = self.lgb_model.predict(X_scaled)
            if len(lgb_proba.shape) > 1:
                lgb_proba = lgb_proba[0]
            probs = (xgb_proba + lgb_proba) / 2
        else:
            probs = xgb_proba
        # Enyhe smoothing
        smoothed = (probs + 0.015) / (probs + 0.015).sum()
        p_res = self.poisson.calculate(home_team, away_team, up_to_date=date)
        return {
            "home_win_prob": round(float(smoothed[0] * 100), 1),
            "draw_prob": round(float(smoothed[1] * 100), 1),
            "away_win_prob": round(float(smoothed[2] * 100), 1),
            "home_exp": round(float(p_res["home_exp"]), 2),
            "away_exp": round(float(p_res["away_exp"]), 2),
        }