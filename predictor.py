"""
predictor.py – Predikciós motor

Tartalmaz:
  - _empirical_stats(): BTTS statisztikák egyetlen DB-lekérdezéssel
  - build_extended_markets(): fogadási piacok 
  - PredictionEngine: összefogja az összes modellt egy egységes API mögé
"""

import datetime
import math
import logging
import os
import threading
import joblib
import numpy as np
from scipy.optimize import minimize
from src.team_stats import TeamStatsCalculator
from models.poisson  import PoissonModel
from models.logistic import LogisticModel
from models.elo      import EloManager, PROMOTED_RATING
from models.xgboost  import XGBoostModel, POI_COLS
from database import get_current_season

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
HYBRID_WEIGHTS_PATH  = os.path.join(BASE_DIR, "models", "saved", "hybrid_weights.pkl")
DEFAULT_HYBRID_W     = (0.30, 0.55, 0.15)   # (w_xgb, w_log, w_poi) – fallback, ha nincs mentett

OOS_CUT_FRACS  = (0.60, 0.70, 0.80, 0.90)   # walk-forward ablakok: 0-60%->60-70%, 0-70%->70-80%, 0-80%->80-90%, 0-90%->TEST
MIN_OOS        = 400                        # ennél kevesebb OOS mintán nem illesztünk súlyokat
SELECT_MARGIN  = 0.0005                     # az illesztett súlyok csak ennyi CV log-loss javulásért cserélik le az egyenlőt


def _poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) ahol X ~ Poisson(lam). Ha lam ≤ 0, 0.01-re korrigál."""
    lam = max(lam or 0.01, 0.01)
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def _empirical_stats(db, home_team: str, away_team: str, date: str, n: int = 10) -> float:
    """
    Paraméteres (?) lekérdezés: az aposztróf (pl. Nott'm Forest) escape nélkül is biztonságos.
    """
    str_date = str(date)[:10]
    df = db.execute_query("""
        WITH home_matches AS (
            SELECT FTHG AS gf, FTAG AS ga, 'home' AS side, ? AS team
            FROM matches WHERE HomeTeam = ? AND Date < ? ORDER BY Date DESC LIMIT ?
        ),
        away_matches AS (
            SELECT FTAG AS gf, FTHG AS ga, 'away' AS side, ? AS team
            FROM matches WHERE AwayTeam = ? AND Date < ? ORDER BY Date DESC LIMIT ?
        ),
        home_opp AS (
            SELECT FTHG AS gf, FTAG AS ga, 'home_opp' AS side, ? AS team
            FROM matches WHERE HomeTeam = ? AND Date < ? ORDER BY Date DESC LIMIT ?
        ),
        away_opp AS (
            SELECT FTAG AS gf, FTHG AS ga, 'away_opp' AS side, ? AS team
            FROM matches WHERE AwayTeam = ? AND Date < ? ORDER BY Date DESC LIMIT ?
        )
        SELECT * FROM home_matches UNION ALL SELECT * FROM away_matches
        UNION ALL SELECT * FROM home_opp UNION ALL SELECT * FROM away_opp
    """, [
        home_team, home_team, str_date, n,
        away_team, away_team, str_date, n,
        away_team, away_team, str_date, n,
        home_team, home_team, str_date, n,
    ])

    if df is None or df.empty:
        return 0.65 * 0.65

    h_rows = df[(df["team"] == home_team) & (df["side"].isin(["home", "away_opp"]))].head(n)
    a_rows = df[(df["team"] == away_team) & (df["side"].isin(["away", "home_opp"]))].head(n)

    def scored_rate(rows):
        return float((rows["gf"] >= 1).mean()) if len(rows) > 0 else 0.65

    return scored_rate(h_rows) * scored_rate(a_rows)


def build_extended_markets(
    home_exp: float, away_exp: float, max_goals: int = 7,
    db=None, home_team: str = None, away_team: str = None, date: str = None,
    rho: float = -0.18, predicted_outcome: str = None
) -> dict:
    """
    predicted_outcome ('H', 'D', 'A') esetén a legelső ajánlott pontos végeredmény
    (top_scores[0]) garantáltan konzisztens a kimenetellel.
    """
    lambda_h = max(float(home_exp), 0.2)
    lambda_a = max(float(away_exp), 0.2)

    def tau(x, y, lh, la, rho):
        if x == 0 and y == 0: return 1 - lh * la * rho
        if x == 1 and y == 0: return 1 + la * rho
        if x == 0 and y == 1: return 1 + lh * rho
        if x == 1 and y == 1: return 1 - rho
        return 1.0

    matrix = []
    for h in range(max_goals + 1):
        row = []
        for a in range(max_goals + 1):
            p = _poisson_pmf(h, lambda_h) * _poisson_pmf(a, lambda_a)
            if h <= 1 and a <= 1:
                p *= tau(h, a, lambda_h, lambda_a, rho)
            row.append(p)
        matrix.append(row)

    total = sum(sum(r) for r in matrix)
    if total > 0:
        matrix = [[v / total for v in row] for row in matrix]

    poisson_btts = sum(matrix[h][a] for h in range(1, max_goals + 1) for a in range(1, max_goals + 1))
    emp_btts = None
    if db and home_team and away_team and date:
        try:
            emp_btts = _empirical_stats(db, home_team, away_team, date)
        except Exception as e:
            logging.warning("Empirikus BTTS hiba: %s", e)

    blended_btts = (0.70 * poisson_btts + 0.30 * emp_btts) if emp_btts is not None else poisson_btts
    btts_yes = max(0.0, min(1.0, blended_btts))

    flat = [((h, a), matrix[h][a]) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    flat_total = sum(p for _, p in flat)
    if flat_total > 0:
        flat = [((h, a), p / flat_total) for (h, a), p in flat]
    flat.sort(key=lambda x: x[1], reverse=True)

    # A top_scores[0] a megjósolt kimenetellel konzisztens eredmény
    if predicted_outcome in ("H", "D", "A"):
        def _matches_outcome(h_g, a_g, out):
            if out == "H": return h_g > a_g
            if out == "A": return a_g > h_g
            return h_g == a_g

        matching = [item for item in flat if _matches_outcome(item[0][0], item[0][1], predicted_outcome)]
        others   = [item for item in flat if not _matches_outcome(item[0][0], item[0][1], predicted_outcome)]
        if matching:
            flat = [matching[0]] + sorted(matching[1:] + others, key=lambda x: x[1], reverse=True)

    top_scores = [{"score": f"{h}-{a}", "prob": round(p * 100, 1)} for (h, a), p in flat[:8]]

    return {
        "top_scores": top_scores,
        "btts_yes":   round(btts_yes * 100, 1),
        "btts_no":    round((1.0 - btts_yes) * 100, 1),
    }



class PredictionEngine:
    """
    Az összes predikciós modell összefogója.

    Algoritmusok:
      - Poisson (Matematikai)
      - Logisztikus Regresszió
      - XGBoost
      - Hibrid (Profi): számtani keverés, súlyok walk-forward OOS adaton illesztve (vagy egyenlő súly, ha az
        időbeli CV szerint nem jobb); az éles ág UGYANAZT a _blend()-et használja, mint az illesztés

    Feljutók: ROOKIE_ELO (1380) prior-t kapnak; a rolling stats fallback a modell belsejében kezeli a hiányzó adatot.

    Hibrid súlyok:
      - Betöltés: models/saved/hybrid_weights.pkl (ha létezik), különben DEFAULT_HYBRID_W
      - Generálás: retrain(optimize_weights=True) – a súlyok a még nem 100%-ra felhúzott modellekkel optimalizálódnak
      - A döntetlenhajlamot a draw_tendency feature kezeli az XGB és Logisztikus modellekben
    """

   

    ROOKIE_ELO          = PROMOTED_RATING
    HOME_ADVANTAGE      = 1.05  

    def __init__(self, db):
        self.db      = db
        self.model_lock = threading.RLock()
        self.CURRENT_SEASON = get_current_season()
        self.poisson  = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb      = XGBoostModel(db)
        self.elo      = EloManager(db)
        self.team_stats = TeamStatsCalculator()
        self.elo.build_history()

        # Az ML-modellek megosztják az engine Elo- és Poisson-példányát,
        # így az azonos (home, away, dátum) Poisson-számítás csak egyszer fut le
        self.logistic.elo_mgr = self.elo
        self.xgb.elo_mgr      = self.elo
        self.logistic.poisson = self.poisson
        self.xgb.poisson      = self.poisson

        # Hibrid súlyok betöltése (ha nincs mentett fájl, a DEFAULT_HYBRID_W az alapértelmezett)
        self._hybrid_w = self._load_hybrid_weights()

    def _load_hybrid_weights(self) -> tuple[float, float, float]:
        """Betölti a mentett hibrid súlyokat, vagy visszaadja az alapértelmezést."""
        if os.path.exists(HYBRID_WEIGHTS_PATH):
            try:
                w = joblib.load(HYBRID_WEIGHTS_PATH)
                if isinstance(w, (tuple, list)) and len(w) == 3:
                    logging.info("Hibrid súlyok betöltve: XGB=%.3f / LOG=%.3f / POI=%.3f", *w)
                    return tuple(w)
            except Exception as e:
                logging.warning("Hibrid súlyok betöltése sikertelen: %s → alapértelmezett", e)
        return DEFAULT_HYBRID_W

    # ------------------------------------------------------------------ hibrid keverés
    @staticmethod
    def _logloss(P: np.ndarray, y: np.ndarray) -> float:
        P = np.clip(P, 1e-7, 1.0)
        P = P / P.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(P[np.arange(len(y)), y])))

    @staticmethod
    def _blend(Ps, w) -> np.ndarray:
        """Számtani keverés (egy meccsre (3,) vagy tömbre (n, 3)). Az illesztés és az éles ág is ezt hívja."""
        p = np.clip(sum(wi * P for wi, P in zip(w, Ps)), 1e-7, 1.0)
        return p / p.sum(axis=-1, keepdims=True)

    @staticmethod
    def _prob_vec(d: dict) -> np.ndarray:
        """{'home_win_prob', 'draw_prob', 'away_win_prob'} (százalék) -> normalizált (3,) vektor."""
        v = np.array([d.get("home_win_prob", 33.3), d.get("draw_prob", 33.3), d.get("away_win_prob", 33.3)], dtype=float) / 100.0
        s = v.sum()
        return v / s if s > 0 else np.full(3, 1 / 3)

    def _fit_weights(self, Ps, y) -> tuple[float, float, float]:
        """Szimplex-súlyok (Σw = 1, w >= 0) log-loss minimalizálásával."""
        res = minimize(
            lambda w: self._logloss(self._blend(Ps, w), y), x0=np.full(3, 1 / 3), method="SLSQP",
            bounds=[(0.0, 1.0)] * 3, constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
            options={"ftol": 1e-9, "maxiter": 500},
        )
        w = np.clip(res.x, 0.0, 1.0)
        return tuple(round(float(x), 4) for x in w / w.sum())

    def _select_weights(self, Ps, y, verbose: bool = True) -> tuple[float, float, float]:
        """
        Időbeli CV az OOS mintán: illesztés a korábbi, teszt a későbbi szeleten.
        Az illesztett súlyok csak akkor nyernek, ha SELECT_MARGIN-nal jobbak az egyenlő súlyú átlagnál.
        """
        n, eq = len(y), (1 / 3,) * 3
        folds = [(int(n * 0.50), int(n * 0.75)), (int(n * 0.75), n)]
        cv = {"equal": [], "fitted": []}
        for a, b in folds:
            w = self._fit_weights([P[:a] for P in Ps], y[:a])
            for name, wt in (("equal", eq), ("fitted", w)):
                cv[name].append(self._logloss(self._blend([P[a:b] for P in Ps], wt), y[a:b]))
        sizes = [b - a for a, b in folds]
        cv = {k: float(np.average(v, weights=sizes)) for k, v in cv.items()}
        use_fitted = cv["fitted"] < cv["equal"] - SELECT_MARGIN
        if verbose:
            print(f"[Hibrid] Időbeli CV log-loss: egyenlő={cv['equal']:.4f} | illesztett={cv['fitted']:.4f} -> "
                  f"{'illesztett' if use_fitted else 'egyenlő'} súlyok")
        return self._fit_weights(Ps, y) if use_fitted else tuple(round(x, 4) for x in eq)

    def _walk_forward_oos(self, xgb_m, log_m) -> dict | None:
        """
        A két modell feature-mátrixait meccs-kulcs alapján illeszti, majd expanding-window predikciókat készít
        a 60-100% tartományra (60-90% = illesztő OOS, 90-100% = teszt). Minden predikciót olyan modell ad,
        amely csak a vágás ELŐTTI meccseken tanult.
        """
        def dataset(model, builder):
            X, y, k = (getattr(model, a, None) for a in ("_last_X", "_last_y", "_last_keys"))
            return (X, y, k) if (X is not None and y is not None and k is not None) else builder()

        Xx, yx, kx = dataset(xgb_m, lambda: xgb_m.prepare_dataset(return_keys=True))
        Xl, yl, kl = dataset(log_m, lambda: log_m._prepare_dataset(return_keys=True))
        if len(Xx) == 0 or len(Xl) == 0:
            return None

        pos_x = {k: i for i, k in enumerate(kx)}
        pairs = sorted((pos_x[k], j) for j, k in enumerate(kl) if k in pos_x)
        if len(pairs) < 600:
            return None
        ix = np.array([a for a, _ in pairs], dtype=int)
        il = np.array([b for _, b in pairs], dtype=int)
        if not np.array_equal(yx[ix], yl[il]):
            logging.warning("Walk-forward: a két modell címkéi nem egyeznek az illesztés után → alapértelmezett súlyok")
            return None

        y, Xx, Xl = yx[ix], Xx[ix], Xl[il]
        n = len(y)
        i60, i70, i80, i90 = (int(n * f) for f in OOS_CUT_FRACS)
        cuts = [i60, i70, i80, i90, n]
        print(f"[Hibrid] Walk-forward OOS: {n} közös meccs, ablakok: {cuts}...")

        P_p = Xx[i60:, POI_COLS]
        P_p = P_p / np.clip(P_p.sum(axis=1, keepdims=True), 1e-9, None)
        # Ahol nem volt Poisson-eredmény, az XGB feature-sor fix default értékeket (1.4 / 1.2 gól) kapott -> kihagyjuk
        keep = ~((np.abs(Xx[i60:, 6] - 1.4) < 1e-9) & (np.abs(Xx[i60:, 7] - 1.2) < 1e-9))
        return {
            "P": [xgb_m.walk_forward_predict(Xx, y, cuts), log_m.walk_forward_predict(Xl, y, cuts), P_p],
            "y": y[i60:], "keep": keep, "n_oos": i90 - i60,
        }

    def optimize_hybrid_weights(
        self, verbose: bool = True, xgb_model=None, logistic_model=None,
    ) -> tuple[float, float, float]:
        """Hibrid súlyok illesztése walk-forward OOS predikciókon (60-90%), kiértékelés a 90-100%-os teszten."""
        import json
        from sklearn.metrics import accuracy_score, brier_score_loss

        data = self._walk_forward_oos(
            xgb_model      if xgb_model      is not None else self.xgb,
            logistic_model if logistic_model is not None else self.logistic,
        )
        if data is None:
            return DEFAULT_HYBRID_W

        keep, n_oos = data["keep"], data["n_oos"]
        y_k, Ps_k   = data["y"][keep], [P[keep] for P in data["P"]]
        split       = int(keep[:n_oos].sum())
        Ps_oos, y_oos = [P[:split] for P in Ps_k], y_k[:split]
        Ps_te,  y_te  = [P[split:] for P in Ps_k], y_k[split:]
        if len(y_oos) < MIN_OOS:
            return DEFAULT_HYBRID_W

        final_w = self._select_weights(Ps_oos, y_oos, verbose=verbose)
        os.makedirs(os.path.dirname(HYBRID_WEIGHTS_PATH), exist_ok=True)
        joblib.dump(final_w, HYBRID_WEIGHTS_PATH)
        self._hybrid_w = final_w
        if verbose:
            print(f"[Hibrid] Súlyok ({len(y_oos)} OOS meccsen): XGB={final_w[0]} / LOG={final_w[1]} / POI={final_w[2]}")

        # Végső, érintetlen 10%-os teszthalmaz (a modellek a 0-90% ablakon tanultak)
        if len(y_te) > 0:
            y_bin = np.eye(3)[y_te]

            def _eval(P):
                return {
                    "log_loss":  round(self._logloss(P, y_te), 4),
                    "brier_avg": round(float(sum(brier_score_loss(y_bin[:, k], P[:, k]) for k in range(3)) / 3), 4),
                    "accuracy":  round(float(accuracy_score(y_te, np.argmax(P, axis=1))), 4),
                }

            summary = {
                "test_size": int(len(y_te)),
                "weights":   {"w_xgb": final_w[0], "w_log": final_w[1], "w_poi": final_w[2]},
                "poisson":   _eval(Ps_te[2]),
                "logistic":  _eval(Ps_te[1]),
                "xgboost":   _eval(Ps_te[0]),
                "hybrid":    _eval(self._blend(Ps_te, final_w)),
            }
            summary_path = os.path.join(BASE_DIR, "models", "saved", "hybrid_eval_metrics.json")
            try:
                with open(summary_path, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2, ensure_ascii=False)
                print(f"✅ Érintetlen teszthalmaz (utolsó 10%) összehasonlítás mentve: {summary_path}")
            except Exception:
                pass

        return final_w

    def _new_trainers(self):
        """Háttér-tanító példányok: az engine Elo/Poisson példányát osztják meg, de saját modell-állapotuk van."""
        log_t = LogisticModel(self.db)
        xgb_t = XGBoostModel(self.db)
        log_t.elo_mgr = xgb_t.elo_mgr = self.elo
        log_t.poisson = xgb_t.poisson = self.poisson
        return log_t, xgb_t

    def retrain(self, optimize_weights: bool = False) -> None:
        """
        Modell-újratanítás a model_lock-on KÍVÜL (a UI közben kiszolgálható marad).

        1. Tanítás háttérpéldányokon (logisztikus 80/10/10, XGBoost 65/15/10/10 felosztás, tiszta holdout-metrikák).
        2. optimize_weights=True: a hibrid keverés walk-forward OOS predikciókon illesztődik (minden ablakban csak a
           vágás előtti meccseken tanult modellekkel) -> nincs adatszivárgás. Csak ezután jön az éles fit.
        3. Egyetlen rövid lock alatt atomi csere: az éles modellek sosem látnak félig kész állapotot.
        Hiba esetén az éles modellek érintetlenek maradnak.
        """
        log_t, xgb_t = self._new_trainers()
        log_t.train(fit_full_after_eval=not optimize_weights)
        xgb_t.train(tune_hyperparams=False, fit_full_after_eval=not optimize_weights)
        if optimize_weights:
            print("[Retrain] Hibrid keverés illesztése (walk-forward OOS, szivárgásmentes)...")
            self.optimize_hybrid_weights(xgb_model=xgb_t, logistic_model=log_t)
            print("[Retrain] Éles fit: logisztikus és XGBoost is 100%-on (XGBoost: fix fa-szám, korábban illesztett T)...")
            log_t.fit_full_production()
            xgb_t.fit_full_production()
        with self.model_lock:
            self.logistic.adopt(log_t)
            self.xgb.adopt(xgb_t)

    def full_refresh(self) -> None:
        """Adatfrissítés utáni teljes állapot-reset."""
        with self.model_lock:
            self.elo.rebuild()
            self.poisson.clear_cache()
            self.team_stats._promoted_cache.clear()

    def get_prediction(
        self, home_team: str, away_team: str,
        algorithm: str = "Poisson (Matematikai)", prediction_date: str = None,
    ) -> dict | None:
        with self.model_lock:
            return self._get_prediction_unlocked(home_team, away_team, algorithm, prediction_date)

    def _get_prediction_unlocked(
        self, home_team: str, away_team: str,
        algorithm: str = "Poisson (Matematikai)", prediction_date: str = None,
    ) -> dict | None:
        today          = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date    = str(prediction_date)[:10] if prediction_date else today
        current_season = self.CURRENT_SEASON
        stats_date     = target_date if target_date <= today else today

        
        h_rook      = self.team_stats.is_rookie(self.db, home_team, current_season, up_to_date=stats_date)
        a_rook      = self.team_stats.is_rookie(self.db, away_team, current_season, up_to_date=stats_date)
        poisson_res = self._calc_poisson(home_team, away_team, h_rook, a_rook, stats_date, current_season)
        res         = None

        if algorithm == "Poisson (Matematikai)":
            res = poisson_res

        elif algorithm in ["Logisztikus Regresszió", "XGBoost", "Hibrid (Profi)"]:
            elo_h    = self.ROOKIE_ELO if h_rook else self.elo.get_rating(home_team, stats_date)
            elo_a    = self.ROOKIE_ELO if a_rook else self.elo.get_rating(away_team, stats_date)
            elo_info = {"h": elo_h, "a": elo_a}

            try:
                if algorithm == "Logisztikus Regresszió":
                    raw = self.logistic.predict(
                        home_team, away_team, date=stats_date, elo_info=elo_info, season=current_season
                    )

                elif algorithm == "XGBoost":
                    raw = self.xgb.predict(
                        home_team, away_team, date=stats_date,
                        elo_info=elo_info, poisson_result=poisson_res, season=current_season,
                    )

                elif algorithm == "Hibrid (Profi)":
                    xgb_raw = self.xgb.predict(
                        home_team, away_team, date=stats_date,
                        elo_info=elo_info, poisson_result=poisson_res, season=current_season,
                    )
                    log_raw = self.logistic.predict(
                        home_team, away_team, date=stats_date, elo_info=elo_info, season=current_season
                    )
                    if not xgb_raw: xgb_raw = poisson_res
                    if not log_raw: log_raw = poisson_res

                    # Ugyanaz a _blend(), mint az illesztésnél -> nincs train/serve eltérés
                    p = self._blend(
                        [self._prob_vec(xgb_raw), self._prob_vec(log_raw), self._prob_vec(poisson_res)],
                        self._hybrid_w,
                    )
                    raw = {
                        "home_win_prob": round(float(p[0]) * 100, 2),
                        "draw_prob":     round(float(p[1]) * 100, 2),
                        "away_win_prob": round(float(p[2]) * 100, 2),
                        "home_exp":      poisson_res.get("home_exp", 1.2),
                        "away_exp":      poisson_res.get("away_exp", 1.2),
                    }

                res = self._format_ml_result(raw, poisson_res)

            except RuntimeError as e:
                # Nincs betanított modell (pl. első indítás): ne dőljön el a UI, Poisson fallback
                logging.error("ML predict végzetes hiba (%s): %s → Poisson fallback", algorithm, e)
                res = poisson_res
            except Exception as e:
                logging.warning("ML predict hiba (%s): %s → Poisson fallback", algorithm, e)
                res = poisson_res

            if res is None:
                res = poisson_res

        if res:
            base_h_exp = poisson_res.get("home_exp", 1.2) if poisson_res else 1.2
            base_a_exp = poisson_res.get("away_exp", 1.2) if poisson_res else 1.2
            total_exp  = base_h_exp + base_a_exp

            # A döntetlen valószínűségét 0.5 súllyal szétosztjuk a gólok elosztásánál
            if algorithm != "Poisson (Matematikai)":
                h_prob = res.get("home_win_prob", 33.3)
                d_prob = res.get("draw_prob",     33.3)
                a_prob = res.get("away_win_prob", 33.3)
                h_share = h_prob + 0.5 * d_prob
                a_share = a_prob + 0.5 * d_prob
                share_sum = h_share + a_share
                if share_sum > 0:
                    home_exp = total_exp * (h_share / share_sum)
                    away_exp = total_exp * (a_share / share_sum)
                else:
                    home_exp, away_exp = base_h_exp, base_a_exp
            else:
                home_exp, away_exp = base_h_exp, base_a_exp

            res["home_exp"] = max(0.1, round(home_exp, 2))
            res["away_exp"] = max(0.1, round(away_exp, 2))

            # Legvalószínűbb kimenetel ('H', 'D', 'A'): ehhez igazítjuk a top_scores[0]-t
            probs_map = {"H": res.get("home_win_prob", 0), "D": res.get("draw_prob", 0), "A": res.get("away_win_prob", 0)}
            pred_out  = max(probs_map, key=probs_map.get)

            res["extended"] = build_extended_markets(
                res["home_exp"], res["away_exp"],
                db=self.db, home_team=home_team, away_team=away_team,
                date=stats_date, predicted_outcome=pred_out
            )

        return res

    def _calc_poisson(self, home_team, away_team, h_rook, a_rook, stats_date, current_season=None) -> dict | None:
        """Poisson-predikció. Feljutó esetén baseline értékeket kever a hiányzó PL-előzmény helyett."""
        if current_season is None:
            current_season = self.CURRENT_SEASON

        if not h_rook and not a_rook:
            res = self.poisson.calculate(home_team, away_team, season=current_season, up_to_date=stats_date)
            if res is None:
                scored, conceded = self.team_stats.get_relegated_baseline(self.db, current_season)
                res = self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, conceded)
            return res

        scored, conceded = self.team_stats.get_promoted_baseline(self.db, current_season)

        if h_rook and a_rook:
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, scored)

        if h_rook:
            a_att, _ = self.poisson._get_weighted_stats(away_team, False, current_season, stats_date)
            l_avg_h, l_avg_a = self.poisson._get_league_means(current_season, stats_date)
            l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
            lambda_away = max(min(a_att * (conceded / l_avg_h), 6.0), 0.1)
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, lambda_away)

        h_att, _ = self.poisson._get_weighted_stats(home_team, True, current_season, stats_date)
        l_avg_h, l_avg_a = self.poisson._get_league_means(current_season, stats_date)
        l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
        lambda_home = max(min(h_att * (conceded / l_avg_a) * self.HOME_ADVANTAGE, 6.0), 0.1)
        return self.poisson.calculate_with_prior(home_team, away_team, lambda_home, scored)

    def _format_ml_result(self, raw: dict, poisson_res: dict = None) -> dict | None:
        if not raw:
            return None
        return {
            "home_win_prob": raw.get("home_win_prob", 33.3),
            "draw_prob":     raw.get("draw_prob",     33.3),
            "away_win_prob": raw.get("away_win_prob", 33.3),
        }