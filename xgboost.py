"""
xgboost.py – Regularizált XGBoost modell Premier League meccsekhez.

19 feature (a sorrendet a FEATURE_NAMES rögzíti, a POI_COLS a Poisson 1X2 valószínűségekre mutat):
  0-1.   xG-támadás vs. védelem különbség (hazai, vendég)
  2-3.   Forma különbség, lövéspontosság különbség
  4.     Poisson lambda különbség (home_exp - away_exp)
  5.     Elo-rating különbség
  6-7.   Poisson várható gólok (hazai, vendég)
  8-13.  Hazai / vendég xG-támadás, xG-védekezés, forma (nyers profilok)
  14-16. Poisson 1X2 valószínűségek
  17.    xG-korszak jelző (0 = 2017 előtt, 1 = 2017+ live tracking)
  18.    Bayes-simított döntetlenhajlam (draw_tendency)

Modell és validáció:
  - XGBoost (hist, max_depth=2, min_child_weight=40, L1/L2 regularizáció)
  - Exponenciális időbeli súlyozás (HALF_LIFE = 1500 meccs)
  - 1-paraméteres Temperature Scaling kalibráció (65-80% validációs szeleten)
  - Idősoros felosztás: 0-65% Train | 65-80% Val + TempScaling | 80-90% Hibrid OOS | 90-100% érintetlen Test
  - walk_forward_predict(): expanding-window OOS predikciók a hibrid-keverés illesztéséhez

"""

import os
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import joblib
from datetime import datetime
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, log_loss as sk_log_loss, brier_score_loss
from src.team_stats import TeamStatsCalculator, ROOKIE_FALLBACK, is_promoted_team
from models.poisson import PoissonModel
from models.elo     import EloManager
from database import SEASON_START_MONTH, get_current_season



BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR        = os.path.join(BASE_DIR, "saved")
XGB_PATH         = os.path.join(MODEL_DIR, "xgb_model.json")
SCALER_PATH      = os.path.join(MODEL_DIR, "scaler.pkl")
TEMP_PATH        = os.path.join(MODEL_DIR, "xgb_temp.pkl")

RESULT_MAP       = {"H": 0, "D": 1, "A": 2}
TRAIN_RATIO      = 0.65
VAL_RATIO        = 0.80
TEST_RATIO       = 0.90
HALF_LIFE        = 1500 


POI_COLS = [14, 15, 16]

MIN_TEMPERATURE   = 1.12   

DEFAULT_XGB_PARAMS = {
    "n_estimators":      260,
    "max_depth":         2,
    "learning_rate":     0.03,
    "objective":         "multi:softprob",
    "num_class":         3,
    "tree_method":       "hist",
    "reg_alpha":         3.0,
    "reg_lambda":        10.0,
    "min_child_weight":  40,
    "subsample":         0.70,
    "colsample_bytree":  0.75,
    "colsample_bylevel": 0.75,
    "gamma":             0.8,
    "random_state":      42,
    "eval_metric":       "mlogloss",
}



class XGBoostModel:
    """Regularizált XGBoost meccs-eredmény előrejelző Temperature Scaling kalibrációval."""

    def __init__(self, db):
        self.db              = db
        self.stats_calc = TeamStatsCalculator()
        self.elo_mgr         = EloManager(db)
        self.poisson         = PoissonModel(db)
        self.xgb_model       = None
        self.scaler          = None
        self.temperature     = 1.0
        self._load()

    def _load(self) -> None:
        if not (os.path.exists(XGB_PATH) and os.path.exists(SCALER_PATH)):
            self._init_models()
            return
        self.xgb_model = xgb.XGBClassifier()
        self.xgb_model.load_model(XGB_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        if os.path.exists(TEMP_PATH):
            try:
                self.temperature = float(joblib.load(TEMP_PATH))
            except Exception:
                self.temperature = 1.0

    def _init_models(self) -> None:
        if self.scaler is None:
            self.scaler = StandardScaler()
        self.xgb_model   = xgb.XGBClassifier(**DEFAULT_XGB_PARAMS, early_stopping_rounds=30)
        self.temperature = 1.0

    def _save(self) -> None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.xgb_model.save_model(XGB_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.temperature, TEMP_PATH)

    @staticmethod
    def _apply_temp(proba: np.ndarray, T: float) -> np.ndarray:
        """1-paraméteres Temperature Scaling: T > 1.0 lágyítja a túl magabiztos becsléseket."""
        z = np.log(np.clip(proba, 1e-6, 1.0)) / max(float(T), 0.1)
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        return p / p.sum(axis=1, keepdims=True)

    @classmethod
    def _find_temperature(cls, proba: np.ndarray, y_cal: np.ndarray) -> float:
        """Optimális T >= 1.0 hőmérséklet keresése (csak lágyítás/regularizáció engedélyezett)."""
        res = minimize_scalar(
            lambda T: sk_log_loss(y_cal, cls._apply_temp(proba, T), labels=[0, 1, 2]),
            bounds=(1.0, 1.5),
            method="bounded",
        )
        return float(res.x)


    def _proba(self, X_raw: np.ndarray) -> np.ndarray:
        """Kalibrált valószínűségek NYERS (skálázatlan) feature-mátrixból."""
        return self._proba_from(self.scaler, self.xgb_model, self.temperature, X_raw)

    @staticmethod
    def _proba_from(scaler, model, T: float, X_raw: np.ndarray) -> np.ndarray:
        return XGBoostModel._apply_temp(model.predict_proba(scaler.transform(X_raw)), T)

    def _install(self, fit: dict) -> None:
        self.scaler      = fit["scaler"]
        self.xgb_model   = fit["model"]
        self.temperature = fit["temperature"]

    def _fit_final(self, X_raw: np.ndarray, y: np.ndarray, params: dict, n_estimators: int):
        """Fix fa-számú tanítás a megadott ablak 100%-án (scaler + XGB). Nem módosítja self-et."""
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X_raw)
        w      = 0.5 ** ((len(X_sc) - 1 - np.arange(len(X_sc))) / HALF_LIFE)
        model  = xgb.XGBClassifier(**{**params, "n_estimators": n_estimators})
        model.fit(X_sc, y, sample_weight=w, verbose=False)
        return scaler, model

    def _fit_window(self, X_raw: np.ndarray, y: np.ndarray, n_fit: int, params: dict) -> dict:
        """
        Egy időablak teljes tanítási folyamata (nem módosítja self-et):
          1. [:n_fit] train / [n_fit:] val -> early stopping (fa-szám) + Temperature Scaling
          2. a TELJES ablakon refit a megtalált fix fa-számmal
        Ugyanez fut a train()-ben (ablak = 0-80%) és a walk_forward_predict()-ben (több ablak).
        """
        X_fit_raw, y_fit = X_raw[:n_fit], y[:n_fit]
        X_val_raw, y_val = X_raw[n_fit:], y[n_fit:]

        sc    = StandardScaler()
        X_fit = sc.fit_transform(X_fit_raw)
        X_val = sc.transform(X_val_raw)
        w_fit = 0.5 ** ((len(X_fit) - 1 - np.arange(len(X_fit))) / HALF_LIFE)

        es = xgb.XGBClassifier(**params, early_stopping_rounds=30)
        es.fit(X_fit, y_fit, sample_weight=w_fit, eval_set=[(X_val, y_val)], verbose=False)

        best_it    = getattr(es, "best_iteration", None)
        best_iters = (best_it + 1) if best_it is not None else 150
        T          = max(self._find_temperature(es.predict_proba(X_val), y_val), MIN_TEMPERATURE)

        scaler, model = self._fit_final(X_raw, y, params, best_iters)
        return {"scaler": scaler, "model": model, "temperature": T, "best_iters": best_iters}

    def walk_forward_predict(self, X: np.ndarray, y: np.ndarray, cuts: list[int], params: dict | None = None) -> np.ndarray:
        """
        Expanding-window OOS predikciók. cuts = [c0, c1, ..., cK] (növekvő indexek):
        az i-edik lépésben a modell az X[:c_i] ablakon tanul (early stopping + T + refit), és az
        X[c_i:c_{i+1}] szeletet jósolja. Visszatér: a [c0:cK] sorok kalibrált valószínűségei (n, 3).
        """
        params = (params or getattr(self, "_last_xgb_params", None) or DEFAULT_XGB_PARAMS).copy()
        out = []
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            fit = self._fit_window(X[:c0], y[:c0], int(c0 * TRAIN_RATIO / VAL_RATIO), params)
            out.append(self._proba_from(fit["scaler"], fit["model"], fit["temperature"], X[c0:c1]))
        return np.vstack(out)

    @staticmethod
    def _assemble_row(h_stats: dict, a_stats: dict, p_res: dict | None, elo_diff: float, xg_era: float, draw_tend: float) -> list:
        """
        Valódi fa-alapú (Tabular ML) feature-vektor:
        Külön hazai és vendég támadó/védekező profilok + kulcs-különbségek.
        """
        h_acc = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
        h_exp = p_res["home_exp"] if p_res else 1.4
        a_exp = p_res["away_exp"] if p_res else 1.2
        p_h   = (p_res["home_win_prob"] / 100.0) if (p_res and "home_win_prob" in p_res) else 0.45
        p_d   = (p_res["draw_prob"]     / 100.0) if (p_res and "draw_prob"     in p_res) else 0.25
        p_a   = (p_res["away_win_prob"] / 100.0) if (p_res and "away_win_prob" in p_res) else 0.30

        raw = [
            h_stats["xg_gen"] - a_stats["xg_con"],
            a_stats["xg_gen"] - h_stats["xg_con"],
            h_stats["points"] - a_stats["points"],
            h_acc - a_acc,
            h_exp - a_exp,
            elo_diff,
            h_exp,
            a_exp,
            h_stats["xg_gen"],
            h_stats["xg_con"],
            a_stats["xg_gen"],
            a_stats["xg_con"],
            h_stats["points"],
            a_stats["points"],
            p_h,
            p_d,
            p_a,
            xg_era,
            draw_tend,
        ]
        return [float(v) if (v is not None and np.isfinite(v)) else 0.0 for v in raw]
    
    


    def build_feature_row(
        self, home_team: str, away_team: str, date: str,
        elo_info: dict | None = None,
        season: str | None = None,
    ) -> list | None:
        if not isinstance(home_team, str) or not isinstance(away_team, str):
            return None

        home_team = home_team.strip()
        away_team = away_team.strip()
        if not home_team or not away_team:
            return None

        str_date = str(date)[:10]
        if season is None:
            season = get_current_season()

        h_stats = self.stats_calc.get_live_stats(self.db, home_team, str_date) or self.stats_calc.get_prev_season_avg(self.db, home_team, current_season=season)
        a_stats = self.stats_calc.get_live_stats(self.db, away_team, str_date) or self.stats_calc.get_prev_season_avg(self.db, away_team, current_season=season)
        p_res   = self.poisson.calculate(home_team, away_team, season=season, up_to_date=str_date)

        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            elo_diff = self.elo_mgr.get_rating(home_team, str_date) - self.elo_mgr.get_rating(away_team, str_date)

        draw_tend = self.stats_calc.get_draw_tendency(self.db, home_team, away_team, date)
        xg_era    = 1.0 if int(season[:4]) >= 2017 else 0.0

        return self._assemble_row(h_stats, a_stats, p_res, elo_diff, xg_era, draw_tend)

    def prepare_dataset(self, use_cache: bool = True, max_season: str | None = None, return_keys: bool = False):
        """(X, y) vagy return_keys=True esetén (X, y, keys); keys[i] = (dátum, hazai, vendég) – a modellek közti illesztéshez."""
        df_matches = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
        self.elo_mgr.build_history()

        stats_cache = None
        if use_cache:
            print("Rolling stats cache építése (1 SQL, pandas ablakozás)...")
            stats_cache = self.stats_calc.build_cache(df_matches)
            print("Cache kész.")

        if max_season is not None:
            df_matches = df_matches[df_matches["Season"] <= max_season]

        features, targets, keys = [], [], []
        total, failed, cache_hits = 0, 0, 0

        for _, match in df_matches.iterrows():
            date   = str(match["Date"])[:10]
            h_team = match["HomeTeam"]
            a_team = match["AwayTeam"]
            season = str(match.get("Season", "2025/2026"))
            total += 1
            try:
                if stats_cache is not None:
                    h_cached = stats_cache.get((date, h_team, "all"))
                    a_cached = stats_cache.get((date, a_team, "all"))
                    if h_cached is not None and a_cached is not None:
                        cache_hits += 1
                    # A cache-ből olvasunk (nincs meccsenkénti SQL); a vendég a SAJÁT statisztikáját kapja.
                    # Ha nincs elég előzmény, ugyanaz az előző szezonos fallback, mint élesben (build_feature_row).
                    h_stats = h_cached or self.stats_calc.get_prev_season_avg(self.db, h_team, current_season=season)
                    a_stats = a_cached or self.stats_calc.get_prev_season_avg(self.db, a_team, current_season=season)
                    elo_diff  = self.elo_mgr.get_rating(h_team, date) - self.elo_mgr.get_rating(a_team, date)
                    p_res     = self.poisson.calculate(h_team, a_team, season=season, up_to_date=date)
                    draw_tend = self.stats_calc.get_draw_tendency(self.db, h_team, a_team, date)
                    xg_era    = 1.0 if int(season[:4]) >= 2017 else 0.0
                    row       = self._assemble_row(h_stats, a_stats, p_res, elo_diff, xg_era, draw_tend)
                else:
                    row = self.build_feature_row(h_team, a_team, date, season=season)

                if row and np.all(np.isfinite(row)):
                    features.append(row)
                    targets.append(RESULT_MAP[match["FTR"]])
                    keys.append((date, h_team, a_team))
                else:
                    failed += 1
            except Exception:
                failed += 1

        print(f"Feldolgozva: {total} meccs | OK: {len(features)} | Cache találat: {cache_hits} | Kihagyva: {failed}")
        if return_keys:
            return np.array(features), np.array(targets), keys
        return np.array(features), np.array(targets)

    def train(self, tune_hyperparams: bool = False, fit_full_after_eval: bool = True) -> None:
        """
        Időalapú felosztás:
          1. 0-65% Train + 65-80% Val -> Early stopping (optimális fa-szám) és Temperature Scaling (T).
          2. 0-80% Refit -> a megtalált fix fa-számmal a modell rátanul a teljes 0-80%-ra.
          3. 80-90% Hibrid OOS (optimize_hybrid_weights, walk-forward) | 90-100% érintetlen Test Holdout.
        Az 1-2. lépést a _fit_window() végzi (ugyanaz fut a walk-forward ablakokra is).
        """
        X, y, keys = self.prepare_dataset(return_keys=True)
        if len(X) < 200:
            print("Tanítás leállítva: minimum 200 minta szükséges.")
            return

        n   = len(X)
        i65 = int(n * TRAIN_RATIO)
        i80 = int(n * VAL_RATIO)
        i90 = int(n * TEST_RATIO)

        params = DEFAULT_XGB_PARAMS.copy()

        print(f"XGBoost: early stopping + TempScaling ({i65} train / {i80 - i65} val), majd refit 0-80%-on ({i80} meccs)...")
        fit = self._fit_window(X[:i80], y[:i80], i65, params)
        print(f"🎯 Early stopping megállt: {fit['best_iters']}. fánál | T={fit['temperature']:.3f}")

        self._install(fit)
        self._save()

        # Kiértékelés az érintetlen utolsó 10%-on (90-100%)
        self._evaluate(X[i90:], y[i90:])

        self._last_X, self._last_y, self._last_keys = X, y, keys
        self._best_xgb_iters  = fit["best_iters"]
        self._last_xgb_params = params

        if fit_full_after_eval:
            self.fit_full_production(X, y)

    def fit_full_production(self, X: np.ndarray | None = None, y: np.ndarray | None = None) -> None:
        """Éles (produkciós) modell: a Logisztikus modellel szimmetrikusan a teljes (100%) adaton tanul."""
        if X is None or y is None:
            X = getattr(self, "_last_X", None)
            y = getattr(self, "_last_y", None)
        if X is None or len(X) < 200:
            X, y = self.prepare_dataset()

        best_xgb_iters = getattr(self, "_best_xgb_iters", 130)
        params = (getattr(self, "_last_xgb_params", None) or DEFAULT_XGB_PARAMS).copy()

        self.scaler, self.xgb_model = self._fit_final(X, y, params, best_xgb_iters)
        self._save()
        print(f"✅ [Produkciós] XGBoost 100% adaton újratanítva (fix fa-szám: {best_xgb_iters}, T={self.temperature:.3f}).")

    def adopt(self, other: "XGBoostModel") -> None:
        """Máshol betanított modell állapotának átvétele (hívó: PredictionEngine.model_lock alatt)."""
        self.scaler      = other.scaler
        self.xgb_model   = other.xgb_model
        self.temperature = getattr(other, "temperature", 1.0)



    def _evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> None:
        """Holdout kiértékelés az érintetlen utolsó 10%-on, Bootstrap CI-vel és mentéssel JSON-ba."""
        label_names = ["Home", "Draw", "Away"]
        xgb_proba   = self._proba(X_test)   # X_test NYERS (skálázatlan); a skálázás/margin/T a _proba-ban van
        xgb_preds   = np.argmax(xgb_proba, axis=1)
        xgb_loss    = sk_log_loss(y_test, xgb_proba, labels=[0, 1, 2])

        # Baseline (osztálygyakoriság alapú vak tippelés) és Bootstrap CI
        prior   = np.bincount(y_test, minlength=3) / len(y_test)
        base_ll = sk_log_loss(y_test, np.tile(prior, (len(y_test), 1)), labels=[0, 1, 2])
        rng     = np.random.default_rng(0)
        boots   = []
        for _ in range(500):
            idx = rng.integers(0, len(y_test), len(y_test))
            boots.append(sk_log_loss(y_test[idx], xgb_proba[idx], labels=[0, 1, 2]))
        ci_low, ci_high = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))

        y_bin     = np.eye(3)[y_test]
        brier_h   = brier_score_loss(y_bin[:, 0], xgb_proba[:, 0])
        brier_d   = brier_score_loss(y_bin[:, 1], xgb_proba[:, 1])
        brier_a   = brier_score_loss(y_bin[:, 2], xgb_proba[:, 2])
        brier_avg = (brier_h + brier_d + brier_a) / 3

        xgb_report = classification_report(
            y_test, xgb_preds, target_names=label_names, zero_division=0, output_dict=True
        )

        print("\n" + "=" * 55)
        print("XGBoost – érintetlen test kiértékelés (utolsó 10%):")
        print(classification_report(y_test, xgb_preds, target_names=label_names, zero_division=0))
        print(f"XGB Log Loss:    {xgb_loss:.4f}  (95% CI: [{ci_low:.4f}, {ci_high:.4f}] | Baseline: {base_ll:.4f})")
        print(f"XGB Brier-átlag: {brier_avg:.4f}  (H={brier_h:.4f} / D={brier_d:.4f} / A={brier_a:.4f})")

        metrics = {
            "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M"),
            "holdout_size": int(len(y_test)),
            "temperature":  round(float(getattr(self, "temperature", 1.0)), 4),
            "baseline_ll":  round(float(base_ll), 4),
            "xgb": {
                "log_loss":   round(xgb_loss, 4),
                "ci_95_low":  round(ci_low, 4),
                "ci_95_high": round(ci_high, 4),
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

        metrics_path = os.path.join(MODEL_DIR, "xgb_eval_metrics.json")
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"✅ Kiértékelési metrikák mentve: {metrics_path}")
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
                f"❌ VÉGZETES HIBA: A modellek nincsenek betanítva! Nyisd meg az oldalsávban az Admin felületet (jelszó szükséges), és kattints a 'Teljes újratanítás + Súlyoptimalizálás' gombra.\nRészlet: {e}"
            )

        probs = self._proba(X_input)[0]

        smoothed = np.clip(probs, 1e-4, 1.0)
        smoothed = smoothed / smoothed.sum()
        p_res    = poisson_result or self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)

        return {
            "home_win_prob": round(float(smoothed[0] * 100), 2),
            "draw_prob":     round(float(smoothed[1] * 100), 2),
            "away_win_prob": round(float(smoothed[2] * 100), 2),
            "home_exp":      round(float(p_res["home_exp"]), 2) if p_res else 1.2,
            "away_exp":      round(float(p_res["away_exp"]), 2) if p_res else 1.2,
        }