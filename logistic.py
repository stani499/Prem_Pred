"""
logistic.py – Logisztikus regressziós modell Premier League meccsekhez.

9 feature:
  1-2. xG-támadás vs. védelem különbség (hazai, vendég)
  3-4. Forma különbség, lövéspontosság különbség
  5.   Poisson lambda különbség (home_exp - away_exp) – kevésbé körkörös mint xPts volt
  6.   Elo-rating különbség
  7.   xG-korszak jelző (0 = 2014–2016 visszaszámolt, 1 = 2017+ live tracking)
  8.   Döntetlenhajlam (draw_tendency) – váltja a mechanikus draw override-ot
  9.   [eltávolítva: xg_gen/xg_con/shots különbsége – redundáns volt a form_diff-fel]

Változások:
  - poisson_xpts_diff → lambda_diff (home_exp - away_exp): kevésbé körkörös
  - draw_tendency feature hozzáadva (mechanikus Draw Override kiváltásához)
  - DuckDB INTERVAL szintaxis javítva: ?::DATE → CAST(? AS DATE)
"""

import os
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from models.poisson  import PoissonModel, is_promoted_team
from models.elo      import EloManager
from models.xgboost  import RollingStatsCache   # megosztott cache – nem duplikálunk logikát
from database        import SEASON_START_MONTH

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
        """
        Felépíti az Elo-történelmet, generálja a feature-mátrixot, betanítja és menti a modellt.

        Kiértékelés: idő-alapú 80/20 train/holdout split (nem véletlenszerű!).
        A metrikák (Log Loss, Brier-score, classification report) JSON-ba mentődnek
        (models/saved/logistic_eval_metrics.json) a szakdolgozati hivatkozhatóság érdekében.
        """
        import json
        from datetime import datetime as _dt
        from sklearn.model_selection import cross_val_score
        from sklearn.metrics import classification_report, log_loss as sk_log_loss, brier_score_loss

        self.elo_mgr.build_history()
        X, y = self._prepare_dataset()
        if len(X) <= 10:
            print("Logisztikus tanítás sikertelen: túl kevés adat.")
            return

        # Idő-alapú split: az első 80% tanítás, az utolsó 20% holdout
        # (a meccslista időrendben van, ezért a sorrend megőrzése kritikus)
        split_idx  = int(len(X) * 0.80)
        X_train, X_holdout = X[:split_idx], X[split_idx:]
        y_train, y_holdout = y[:split_idx], y[split_idx:]

        self.scaler = StandardScaler()
        self.model  = LogisticRegression(C=0.1, solver="lbfgs", max_iter=1000)
        X_train_sc  = self.scaler.fit_transform(X_train)
        X_hold_sc   = self.scaler.transform(X_holdout)

        self.model.fit(X_train_sc, y_train)
        self._save()
        print(f"Logisztikus modell betanítva ({len(X_train)} train / {len(X_holdout)} holdout minta).")

        # ── Holdout kiértékelés ───────────────────────────────────────────────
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
        print("Logisztikus Regresszió – holdout kiértékelés (utolsó 20%):")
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
            if self.scaler is None:
                logging.warning("Logisztikus: scaler None")
                return None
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

    @staticmethod
    def _current_season() -> str:
        """Az aktuális PL szezon sztring, SEASON_START_MONTH alapján (pl. '2026/2027')."""
        from datetime import datetime as _dt
        now = _dt.now()
        y = now.year
        return f"{y}/{y+1}" if now.month >= SEASON_START_MONTH else f"{y-1}/{y}"

    def _draw_tendency(self, home_team: str, away_team: str, date: str, n: int = 10) -> float:
        """
        Döntetlenhajlam: mindkét csapat utolsó N meccsének döntetlenarány-átlaga.
        Értékkészlet: 0.0–1.0. Ligaátlag ≈ 0.25.

        Nincs data leakage: kizárólag Date < ? filterrel dolgozik.
        Megfelel az XGBoostModel._draw_tendency() implementációjának.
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

    def _build_feature_row(
        self, home_team: str, away_team: str, date: str,
        h_stats: dict, a_stats: dict, elo_info: dict | None = None, season: str | None = None,
    ) -> list | None:
        """
        8 feature-t számít. None-t ad vissza, ha bármelyik érték nem véges szám.

        Változások:
          - poisson_xpts_diff → lambda_diff (home_exp - away_exp): primitívebb, kevésbé körkörös.
            Az xPts a Poisson valószínűségeiből jött, amelyek maguk is feature-ként kerültek a
            modellbe, majd a hibrid mixeléskor újra Poisson-súlyt kaptak → amplifikált körkörösség.
          - draw_tendency hozzáadva: a modell maga tanulja meg, mikor érdemes döntetlent jósolni,
            nem egy mechanikus küszöbszabály dönti el.
          - xg_era megmaradt: a 2014–2016 visszaszámolt xG adatok szisztematikus eltérést mutatnak.

        A season paramétert a Poisson liga-átlag számításhoz és az xG-korszak jelzőhöz használja.
        Tanításnál mindig a meccs szezonját kell átadni.
        """
        if season is None:
            season = self._current_season()
        try:
            att_def_diff_h = h_stats["xg_gen"]         - a_stats["xg_con"]
            att_def_diff_a = a_stats["xg_gen"]         - h_stats["xg_con"]
            form_diff      = h_stats["points"]          - a_stats["points"]
            h_acc          = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
            a_acc          = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)
            acc_diff       = h_acc - a_acc

            # lambda_diff: Poisson várható gólkülönbség (home_exp - away_exp).
            #
            # Körkörösség-megjegyzés (szakdolgozati átláthatóság):
            #   A lambda_diff a Poisson-modell kimenetéből számolódik, amelyet a hibrid
            #   predikció is felhasznál súlyként. Ez részleges körkörösséget jelent:
            #   Poisson → lambda_diff feature → Logisztikus output → Hibrid (Poisson-súllyal mixelve).
            #   Mértéke azonban korlátozott, mert:
            #     (a) lambda_diff egyetlen skaláris különbség, nem valószínűség-vektor;
            #     (b) a Logisztikus modell más 7 feature-t is kap, amelyek a Poissontól függetlenek;
            #     (c) a hibrid súly optimalizálása walk-forward CV-vel történik (predictor.py),
            #         nem azon az adaton, amelyen a modellek tanultak.
            #   Alternatíva körkörösség nélkül: az utolsó N meccs gólkülönbségének átlaga.
            #   A lambda_diff-et megtartottuk, mert empirikusan jobb CV log-loss-t ad.
            p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
            lambda_diff = (p_res["home_exp"] - p_res["away_exp"]) if p_res else 0.0

            if elo_info:
                elo_diff = elo_info["h"] - elo_info["a"]
            else:
                elo_diff = self.elo_mgr.get_rating(home_team, date) - self.elo_mgr.get_rating(away_team, date)

            # 2014–2016 közötti Understat xG értékek utólag visszaszámoltak, más skálán vannak
            # mint a 2017+ live tracking adatok – a modell tanulja meg a szisztematikus eltérést
            xg_era = 1.0 if int(season[:4]) >= 2017 else 0.0

            draw_tend = self._draw_tendency(home_team, away_team, date)

            row = [att_def_diff_h, att_def_diff_a, form_diff, acc_diff, lambda_diff, elo_diff, xg_era, draw_tend]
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
            season = f"{now.year}/{now.year + 1}" if now.month >= SEASON_START_MONTH else f"{now.year - 1}/{now.year}"
        return is_promoted_team(self.db, team, season)

    def _get_fallback_stats(self, team: str, season: str | None = None) -> dict:
        return ROOKIE_FALLBACK.copy() if self._is_promoted_team(team, season) else SEASON_START_FALLBACK.copy()

    def _get_rolling_stats(self, team: str, date: str, n_games: int = ROLLING_WINDOW) -> dict | None:
        """
        Visszaadja az utolsó N meccs átlagos statisztikáját (mindkét helyszín, 400 napos ablak).

        Javítás: DuckDB-kompatibilis INTERVAL szintaxis.
          Volt:  AND Date >= ?::DATE - INTERVAL '400 days'   ← DuckDB-ben hibát dob
          Most:  AND Date >= CAST(? AS DATE) - INTERVAL 400 DAY
        """
        df = self.db.execute_query("""
            SELECT * FROM matches
            WHERE (HomeTeam = ? OR AwayTeam = ?)
              AND Date < ?
              AND Date >= CAST(? AS DATE) - INTERVAL 400 DAY
            ORDER BY Date DESC LIMIT ?
        """, [team, team, date, date, n_games])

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
        for key in stats:
            stats[key] /= n
        return stats

    def _prepare_dataset(self, seasons: tuple | None = None, use_cache: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """
        Az összes elérhető szezon meccseiből feature-mátrixot és célvektort épít.

        use_cache=True (alapértelmezett):
          A RollingStatsCache (xgboost.py-ból importálva) egyetlen SQL-lel
          betölti az összes meccset, és pandas ablakozással számolja a statokat.
          ~6500×2 SQL helyett 1 SQL → tanítás: percekről ~1 percre csökken.

        use_cache=False:
          Eredeti meccsenkénti SQL mód (debug / kompatibilitás).
        """
        if seasons is None:
            try:
                all_seasons = self.db.execute_query(
                    "SELECT DISTINCT Season FROM matches ORDER BY Season ASC"
                )["Season"].tolist()
                seasons = tuple(all_seasons)
            except Exception:
                seasons = ("2023/2024", "2024/2025")

        if not seasons:
            return np.array([]), np.array([])

        seasons_sql = ", ".join(f"'{s}'" for s in seasons)
        df_matches  = self.db.execute_query(
            f"SELECT * FROM matches WHERE Season IN ({seasons_sql}) ORDER BY Date ASC"
        )

        stats_cache = None
        if use_cache:
            # Az összes meccs kell a cache-hez (nem csak a kiválasztott szezonok),
            # hogy a szezon elején is legyen rolling adat az előző szezonból.
            df_all = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
            print("Logisztikus: rolling stats cache építése...")
            stats_cache = RollingStatsCache(df_all)
            print("Cache kész.")

        features, targets = [], []
        for _, match in df_matches.iterrows():
            h_team       = match["HomeTeam"]
            a_team       = match["AwayTeam"]
            date         = str(match["Date"])
            match_season = str(match.get("Season", "2025/2026"))

            if stats_cache is not None:
                h_stats = stats_cache.get(h_team, date) or self._get_fallback_stats(h_team, season=match_season)
                a_stats = stats_cache.get(a_team, date) or self._get_fallback_stats(a_team, season=match_season)
            else:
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