"""
logistic.py – Logisztikus regressziós modell Premier League meccsekhez.

8 feature:
  1-2. xG-támadás vs. védelem különbség (hazai, vendég)
  3-4. Forma különbség, lövéspontosság különbség
  5.   Poisson lambda különbség (home_exp - away_exp)
  6.   Elo-rating különbség
  7.   xG-korszak jelző (0 = 2017 előtt: 2010–13 xG nélkül, 2014–16 visszaszámolt xG; 1 = 2017+ live tracking)
  8.   Döntetlenhajlam (draw_tendency)
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.poisson  import PoissonModel
from models.elo      import EloManager
from src.team_stats import TeamStatsCalculator
from database import SEASON_START_MONTH, get_current_season

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR      = os.path.join(BASE_DIR, "saved")
MODEL_PATH     = os.path.join(MODEL_DIR, "logistic_model.pkl")
SCALER_PATH    = os.path.join(MODEL_DIR, "logistic_scaler.pkl")
RESULT_MAP     = {"H": 0, "D": 1, "A": 2}
LOGISTIC_C     = 0.1   # erős L2 regularizáció


class LogisticModel:
    """Logisztikus regressziós meccs-eredmény előrejelző."""

    def __init__(self, db):
        self.db      = db
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db)
        self.stats_calc = TeamStatsCalculator()
        self.scaler  = StandardScaler()
        self.model   = LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=1000)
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

    def train(self, fit_full_after_eval: bool = True) -> None:
        """
        Idősoros felosztás: 0-80% tanítás | 80-90% hibrid-keverés OOS | 90-100% érintetlen teszt.
        A tanító (0-80% refit) és a teszt (90-100%) ablak megegyezik az XGBoostéval.
        A hibrid-keverés illesztése walk-forward OOS predikciókon fut (lásd walk_forward_predict).
        """
        import json
        from datetime import datetime as _dt
        from sklearn.metrics import classification_report, log_loss as sk_log_loss, brier_score_loss

        self.elo_mgr.build_history()
        X, y, keys = self._prepare_dataset(return_keys=True)
        if len(X) <= 10:
            print("Logisztikus tanítás sikertelen: túl kevés adat.")
            return

        i80 = int(len(X) * 0.80)
        i90 = int(len(X) * 0.90)
        X_train,   y_train   = X[:i80], y[:i80] 
        X_holdout, y_holdout = X[i90:], y[i90:]
        new_scaler = StandardScaler()
        new_model  = LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=1000)
        X_train_sc = new_scaler.fit_transform(X_train)
        X_hold_sc  = new_scaler.transform(X_holdout)

        new_model.fit(X_train_sc, y_train)

        self.scaler = new_scaler
        self.model  = new_model
        self._save()
        print(f"Logisztikus modell betanítva ({len(X_train)} train / {len(X_holdout)} érintetlen test minta).")

        label_names = ["Home", "Draw", "Away"]
        proba       = self.model.predict_proba(X_hold_sc)
        preds       = np.argmax(proba, axis=1)
        log_loss_v  = sk_log_loss(y_holdout, proba)
        y_bin       = np.eye(3)[y_holdout]
        brier_h     = brier_score_loss(y_bin[:, 0], proba[:, 0])
        brier_d     = brier_score_loss(y_bin[:, 1], proba[:, 1])
        brier_a     = brier_score_loss(y_bin[:, 2], proba[:, 2])
        brier_avg   = (brier_h + brier_d + brier_a) / 3
        report_dict = classification_report(
            y_holdout, preds, target_names=label_names, zero_division=0, output_dict=True
        )

        print("\n" + "=" * 55)
        print("Logisztikus Regresszió – érintetlen test kiértékelés (utolsó 10%):")
        print(classification_report(y_holdout, preds, target_names=label_names, zero_division=0))
        print(f"Log Loss:    {log_loss_v:.4f}")
        print(f"Brier-átlag: {brier_avg:.4f}  (H={brier_h:.4f} / D={brier_d:.4f} / A={brier_a:.4f})")

        metrics = {
            "timestamp":    _dt.now().strftime("%Y-%m-%d %H:%M"),
            "train_size":   int(len(X_train)),
            "holdout_size": int(len(X_holdout)),
            "log_loss":     round(log_loss_v, 4),
            "brier_avg":    round(brier_avg, 4),
            "brier_home":   round(brier_h, 4),
            "brier_draw":   round(brier_d, 4),
            "brier_away":   round(brier_a, 4),
            "accuracy":     round(report_dict["accuracy"], 4),
            "f1_home":      round(report_dict["Home"]["f1-score"], 4),
            "f1_draw":      round(report_dict["Draw"]["f1-score"], 4),
            "f1_away":      round(report_dict["Away"]["f1-score"], 4),
        }

        metrics_path = os.path.join(MODEL_DIR, "logistic_eval_metrics.json")
        try:
            os.makedirs(MODEL_DIR, exist_ok=True)
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            print(f"✅ Kiértékelési metrikák mentve: {metrics_path}")
        except Exception as e:
            print(f"⚠️ Metrika-mentés sikertelen: {e}")

        self._last_X, self._last_y, self._last_keys = X, y, keys
        if fit_full_after_eval:
            self.fit_full_production(X, y)

    def fit_full_production(self, X: np.ndarray | None = None, y: np.ndarray | None = None) -> None:
        """Éles (produkciós) modell: 100% adaton tanul a tiszta kiértékelés UTÁN."""
        if X is None or y is None:
            X = getattr(self, "_last_X", None)
            y = getattr(self, "_last_y", None)
        if X is None or len(X) <= 10:
            X, y = self._prepare_dataset()

        prod_scaler = StandardScaler()
        X_all_sc    = prod_scaler.fit_transform(X)
        prod_model  = LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=1000)
        prod_model.fit(X_all_sc, y)

        self.scaler = prod_scaler
        self.model  = prod_model
        self._save()
        print("✅ [Produkciós] Logisztikus modell 100% adaton újratanítva és elmentve.")


    def walk_forward_predict(self, X: np.ndarray, y: np.ndarray, cuts: list[int]) -> np.ndarray:
        """
        Expanding-window OOS predikciók. cuts = [c0, c1, ..., cK] (növekvő indexek):
        az i-edik lépésben X[:c_i]-n tanul (új scaler + modell), és X[c_i:c_{i+1}]-t jósolja.
        Visszatér: a [c0:cK] sorok valószínűségei (n, 3). Nem módosítja az éles modellt.
        """
        out = []
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            sc = StandardScaler()
            m  = LogisticRegression(C=LOGISTIC_C, solver="lbfgs", max_iter=1000)
            m.fit(sc.fit_transform(X[:c0]), y[:c0])
            out.append(m.predict_proba(sc.transform(X[c0:c1])))
        return np.vstack(out)

    def adopt(self, other: "LogisticModel") -> None:
        """Máshol betanított modell állapotának átvétele (hívó: PredictionEngine.model_lock alatt)."""
        self.model  = other.model
        self.scaler = other.scaler

    def predict(
        self, home_team: str, away_team: str, date: str | None = None,
        elo_info: dict | None = None, season: str | None = None
    ) -> dict | None:
        """Predikció a megadott dátumra; a season a Poisson liga-átlaghoz és az xG-korszak jelzőhöz kell."""
        if self.model is None or self.scaler is None:
            return None

        today       = datetime.now().strftime("%Y-%m-%d")
        target_date = str(date)[:10] if (date and str(date)[:10] <= today) else today
        if season is None:
            year   = int(target_date[:4])
            month  = int(target_date[5:7])
            season = f"{year}/{year + 1}" if month >= SEASON_START_MONTH else f"{year - 1}/{year}"

        h_stats = self.stats_calc.get_live_stats(self.db, home_team, target_date) or self._get_fallback_stats(home_team, season=season)
        a_stats = self.stats_calc.get_live_stats(self.db, away_team, target_date) or self._get_fallback_stats(away_team, season=season)
        row = self._build_feature_row(home_team, away_team, target_date, h_stats, a_stats, elo_info, season=season)
        if row is None:
            return None

        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except Exception:
            return None

        probs = self.model.predict_proba(self.scaler.transform([row]))[0]
        return {
            "home_win_prob": round(probs[0] * 100, 2),
            "draw_prob":     round(probs[1] * 100, 2),
            "away_win_prob": round(probs[2] * 100, 2),
        }

   

    def _build_feature_row(
        self, home_team: str, away_team: str, date: str,
        h_stats: dict, a_stats: dict, elo_info: dict | None = None, season: str | None = None,
    ) -> list | None:
        """
        8 feature-t számít. None-t ad vissza, ha bármelyik érték nem véges szám.

        A season paramétert a Poisson liga-átlag számításhoz és az xG-korszak jelzőhöz használja.
        Tanításnál mindig a meccs szezonját kell átadni.
        """
        if season is None:
            season = get_current_season()
        try:
            att_def_diff_h = h_stats["xg_gen"]         - a_stats["xg_con"]
            att_def_diff_a = a_stats["xg_gen"]         - h_stats["xg_con"]
            form_diff      = h_stats["points"]          - a_stats["points"]
            h_acc          = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
            a_acc          = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
            acc_diff       = h_acc - a_acc

            # lambda_diff: Poisson várható gólkülönbség (home_exp - away_exp).
            # A hibrid a Poissont súlyként is használja, ezért részleges körkörösség van:
            # a feature egyetlen skalár, a többi 7 feature pedig a Poissontól független.
            p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
            lambda_diff = (p_res["home_exp"] - p_res["away_exp"]) if p_res else 0.0

            if elo_info:
                elo_diff = elo_info["h"] - elo_info["a"]
            else:
                elo_diff = self.elo_mgr.get_rating(home_team, date) - self.elo_mgr.get_rating(away_team, date)

            # 2014–2016 közötti Understat xG értékek utólag visszaszámoltak, más skálán vannak
            # mint a 2017+ live tracking adatok – a modell tanulja meg a szisztematikus eltérést
            xg_era = 1.0 if int(season[:4]) >= 2017 else 0.0

            draw_tend = self.stats_calc.get_draw_tendency(self.db, home_team, away_team, date)

            row = [att_def_diff_h, att_def_diff_a, form_diff, acc_diff, lambda_diff, elo_diff, xg_era, draw_tend]
            return row if np.all(np.isfinite(row)) else None

        except Exception as e:
            logging.warning("Feature-összeállítás hiba (%s vs %s): %s", home_team, away_team, e)
            return None

    def _get_fallback_stats(self, team: str, season: str | None = None) -> dict:
        return self.stats_calc.get_prev_season_avg(self.db, team, current_season=season)

    def _prepare_dataset(self, seasons: tuple | None = None, use_cache: bool = True, return_keys: bool = False):
        """(X, y) vagy return_keys=True esetén (X, y, keys); keys[i] = (dátum, hazai, vendég)."""
        if seasons is None:
            try:
                all_seasons = self.db.execute_query(
                    "SELECT DISTINCT Season FROM matches ORDER BY Season ASC"
                )["Season"].tolist()
                seasons = tuple(all_seasons)
            except Exception:
                seasons = ("2023/2024", "2024/2025")

        if not seasons:
            return (np.array([]), np.array([]), []) if return_keys else (np.array([]), np.array([]))

        placeholders = ", ".join("?" * len(seasons))
        df_matches   = self.db.execute_query(
            f"SELECT * FROM matches WHERE Season IN ({placeholders}) ORDER BY Date ASC", list(seasons)
        )

        stats_cache = None
        if use_cache:
            print("Logisztikus: rolling stats cache építése...")
            stats_cache = self.stats_calc.build_cache(df_matches)
            print("Cache kész.")

        features, targets, keys = [], [], []
        total, cache_hits = 0, 0
        for _, match in df_matches.iterrows():
            h_team       = match["HomeTeam"]
            a_team       = match["AwayTeam"]
            date         = str(match["Date"])[:10]
            match_season = str(match.get("Season", "2025/2026"))
            total += 1

            if stats_cache is not None:
                h_cached = stats_cache.get((date, h_team, "all"))
                a_cached = stats_cache.get((date, a_team, "all"))
                if h_cached is not None and a_cached is not None:
                    cache_hits += 1
                h_stats = h_cached or self._get_fallback_stats(h_team, season=match_season)
                a_stats = a_cached or self._get_fallback_stats(a_team, season=match_season)
            else:
                h_stats = self.stats_calc.get_live_stats(self.db, h_team, date) or self._get_fallback_stats(h_team, season=match_season)
                a_stats = self.stats_calc.get_live_stats(self.db, a_team, date) or self._get_fallback_stats(a_team, season=match_season)

            elo_info = {
                "h": self.elo_mgr.get_rating(h_team, date),
                "a": self.elo_mgr.get_rating(a_team, date),
            }
            row = self._build_feature_row(h_team, a_team, date, h_stats, a_stats, elo_info, season=match_season)
            if row is not None:
                features.append(row)
                targets.append(RESULT_MAP[match["FTR"]])
                keys.append((date, h_team, a_team))

        print(f"Logisztikus feldolgozva: {total} meccs | OK: {len(features)} | Cache találat: {cache_hits}")
        if return_keys:
            return np.array(features), np.array(targets), keys
        return np.array(features), np.array(targets)