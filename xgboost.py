"""
xgboost.py
==========
XGBoost + LightGBM ensemble modell Premier League meccsek előrejelzéséhez.

Feature-ök (16 db):
  1–2.  xG-támadás vs. védelem különbség (hazai, vendég)
  3–6.  Forma, xG-generálás, gólengedés, lövéspontosság különbsége
  7.    Poisson-alapú xPts különbség
  8.    Elo-rating különbség
  9.    H2H (egymás elleni) mérleg
  10–11. Hazai forma csak hazai meccsekből / vendég forma csak vendég meccsekből
  12.   Logaritmikus pihenőnap-különbség
  13.   Szezonos pontszám különbség
  14.   Hazai csapat döntetlen aránya (utolsó 10 meccs)
  15.   Vendég csapat döntetlen aránya (utolsó 10 meccs)
  16.   H2H döntetlen arány (egymás elleni historikus)

Architektúra:
  - XGBoost alap, isotonic kalibrációval
  - LightGBM ensemble-tag
  - Ensemble súlyok log-loss alapján optimalizálva (L-BFGS-B)
  - Optionális Optuna hiperparaméter-hangolás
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


# ══════════════════════════════════════════════════════════════
#  Konstansok
# ══════════════════════════════════════════════════════════════

MODEL_DIR        = "models/saved"
XGB_PATH         = os.path.join(MODEL_DIR, "xgb_model.json")
LGB_PATH         = os.path.join(MODEL_DIR, "lgb_model.txt")
SCALER_PATH      = os.path.join(MODEL_DIR, "scaler.pkl")
CALIBRATOR_PATH  = os.path.join(MODEL_DIR, "calibrator.pkl")
ENSEMBLE_PATH    = os.path.join(MODEL_DIR, "ensemble_weights.pkl")

RESULT_MAP       = {"H": 0, "D": 1, "A": 2}   # FTR → célváltozó
SMOOTHING_CONST  = 0.015                        # Laplace-simítás a végső valószínűségekre

# Tanítás/validáció/kalibráció arány: 60% / 20% / 20%
TRAIN_RATIO      = 0.60
VAL_RATIO        = 0.80

# Szezon elején (nincs még statisztika) ezeket az értékeket használjuk
# FONTOS: újonc/feljutott csapatok gyengébbek a ligaátlagnál – ezt tükrözze a fallback!
# Liga-átlag: xg_gen ≈ 1.35, xg_con ≈ 1.35; egy újonc ezektől érdemben elmarad.
ROOKIE_FALLBACK = {
    "points": 0.4,  "xg_gen": 0.70, "xg_con": 1.75,
    "shots": 7.5,   "shots_on_target": 2.3, "goals_conceded": 1.75,
    "last_match_date": None,
}

# Közepes (bennmaradó) csapat fallbackje szezon elején – nem újonc, de nincs még adata
MID_TABLE_FALLBACK = {
    "points": 0.6,  "xg_gen": 0.90, "xg_con": 1.55,
    "shots": 9.0,   "shots_on_target": 2.9, "goals_conceded": 1.55,
    "last_match_date": None,
}

DEFAULT_REST_DAYS = 7   # Ha nincs utolsó meccs dátuma, ekkora pihenőt feltételezünk


# ══════════════════════════════════════════════════════════════
#  XGBoostModel
# ══════════════════════════════════════════════════════════════

class XGBoostModel:
    """
    XGBoost + LightGBM ensemble meccs-eredmény előrejelző.

    Attribútumok:
        db           : adatbázis-kapcsolat (DatabaseManager)
        elo_mgr      : megosztott EloManager (guard-dal védett)
        poisson      : PoissonModel (xPts és várható gólok számításához)
        use_ensemble : ha True, LGB modellt is betanít és belekeveri
        xgb_model    : XGBClassifier
        lgb_model    : lgb.Booster (None ha use_ensemble=False)
        scaler       : StandardScaler
        calibrator   : CalibratedClassifierCV (isotonic)
        ensemble_w   : (xgb_súly, lgb_súly) tuple – tanítás alatt optimalizálódik
    """

    # Feature nevek (dokumentációhoz és importancia-plothoz)
    FEATURE_NAMES = [
        "h_xg_attack_vs_a_def",
        "a_xg_attack_vs_h_def",
        "form_diff",
        "xg_gen_diff",
        "goals_conceded_diff",
        "shot_accuracy_diff",
        "poisson_xpts_diff",
        "elo_diff",
        "h2h_balance",
        "home_form_pts",      # csak hazai meccsekből
        "away_form_pts",      # csak vendég meccsekből
        "log_rest_days_diff",
        "season_pts_diff",
        "xg_era",             # 0 = 2014–2016 visszaszámolt xG, 1 = 2017+ live tracking
        "home_draw_rate",     # hazai csapat döntetlen aránya (utolsó 10 meccs)
        "away_draw_rate",     # vendég csapat döntetlen aránya (utolsó 10 meccs)
        "h2h_draw_rate",      # egymás elleni döntetlenek aránya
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
        self.ensemble_w   = (0.6, 0.4)   # Alapértelmezett; felülíródik tanítás után

        self._load()

    # ──────────────────────────────────────────────────────────
    #  Betöltés / mentés
    # ──────────────────────────────────────────────────────────

    def _load(self) -> None:
        """Betölti az összes mentett modell-fájlt, ha léteznek."""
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
        """Alapértelmezett hiperparaméterekkel inicializálja az XGB modellt."""
        self.scaler    = StandardScaler()
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=300,      max_depth=5,        learning_rate=0.015,
            objective="multi:softprob", num_class=3,
            reg_alpha=0.5,         reg_lambda=1.5,     min_child_weight=5,
            subsample=0.75,        colsample_bytree=0.75, gamma=0.1,
            random_state=42,       early_stopping_rounds=30, eval_metric="mlogloss",
        )

    def _save(self) -> None:
        """Elmenti az összes modell-fájlt."""
        os.makedirs(MODEL_DIR, exist_ok=True)
        self.xgb_model.save_model(XGB_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        if self.lgb_model is not None:
            self.lgb_model.save_model(LGB_PATH)
        if self.calibrator is not None:
            joblib.dump(self.calibrator, CALIBRATOR_PATH)
        joblib.dump(self.ensemble_w, ENSEMBLE_PATH)

    # ──────────────────────────────────────────────────────────
    #  Rolling statisztikák
    # ──────────────────────────────────────────────────────────

    def _get_rolling_stats(
        self,
        team: str,
        date: str,
        n_games: int = 10,
        home_only: bool = False,
        away_only: bool = False,
    ) -> dict | None:
        """
        Az utolsó N meccs átlagos statisztikáját adja vissza.

        Args:
            home_only : csak hazai meccsek
            away_only : csak vendég meccsek
            (mindkettő False: minden meccs)

        Returns:
            dict (points, xg_gen, xg_con, shots, shots_on_target,
                  goals_conceded, last_match_date)
            vagy None ha nincs adat
        """
        safe_team = str(team).replace("'", "''")

        if home_only:
            loc_filter = f"HomeTeam = '{safe_team}'"
        elif away_only:
            loc_filter = f"AwayTeam = '{safe_team}'"
        else:
            loc_filter = f"HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}'"

        df = self.db.execute_query(f"""
            SELECT * FROM matches
            WHERE ({loc_filter}) AND Date < '{date}'
            ORDER BY Date DESC
            LIMIT {n_games}
        """)

        if df.empty:
            return None

        stats = {
            "points": 0, "xg_gen": 0, "xg_con": 0,
            "shots": 0,  "shots_on_target": 0, "goals_conceded": 0,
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

    # ──────────────────────────────────────────────────────────
    #  Segéd: H2H mérleg
    # ──────────────────────────────────────────────────────────

    def _get_h2h_balance(
        self,
        home_team: str,
        away_team: str,
        date: str,
        n_games: int = 6,
    ) -> float:
        """
        Az egymás elleni meccsek alapján számított egyensúly.
        +1 = hazai győzelem, -1 = vendég győzelem, 0 = döntetlen.
        Normalizálva a meccstszámmal; 0.0 ha nincs előzmény.
        """
        h = str(home_team).replace("'", "''")
        a = str(away_team).replace("'", "''")
                
        df = self.db.execute_query(f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE ((HomeTeam = '{h}' AND AwayTeam = '{a}')
                OR (HomeTeam = '{a}' AND AwayTeam = '{h}'))
              AND Date < '{date}'
            ORDER BY Date DESC
            LIMIT {n_games}
        """)

        if df.empty:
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

    # ──────────────────────────────────────────────────────────
    #  Segéd: Szezonos pontszám
    # ──────────────────────────────────────────────────────────

    def _get_draw_rate(self, team: str, date: str, n_games: int = 10) -> float:
        """
        Az utolsó N meccsből számított döntetlen arány (0.0–1.0).
        Ha nincs elég adat, liga-átlagos ~0.25 priort ad vissza.
        """
        safe_team = str(team).replace("'", "''")
        df = self.db.execute_query(f"""
            SELECT FTR FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
              AND Date < '{date}'
            ORDER BY Date DESC
            LIMIT {n_games}
        """)
        if df.empty:
            return 0.25
        return float((df["FTR"] == "D").sum()) / len(df)

    def _get_h2h_draw_rate(
        self, home_team: str, away_team: str, date: str, n_games: int = 10
    ) -> float:
        """
        Az egymás elleni meccsek döntetlen aránya (0.0–1.0).
        Ha nincs H2H előzmény, liga-átlag priort (0.25) ad vissza.
        """
        h = str(home_team).replace("'", "''")
        a = str(away_team).replace("'", "''")
        df = self.db.execute_query(f"""
            SELECT FTR FROM matches
            WHERE ((HomeTeam = '{h}' AND AwayTeam = '{a}')
                OR (HomeTeam = '{a}' AND AwayTeam = '{h}'))
              AND Date < '{date}'
            ORDER BY Date DESC
            LIMIT {n_games}
        """)
        if df.empty:
            return 0.25
        return float((df["FTR"] == "D").sum()) / len(df)

    def _get_season_points(self, team: str, date: str) -> int:
        """Az aktuális szezonban szerzett pontok száma a meccs előtt."""
        safe_team    = str(team).replace("'", "''")
        str_date     = str(date)
        year         = int(str_date[:4])
        month        = int(str_date[5:7])
        season_year  = year if month >= 7 else year - 1
        season_start = f"{season_year}-07-01"

        df  = self.db.execute_query(f"""
            SELECT HomeTeam, AwayTeam, FTR FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
              AND Date >= '{season_start}' AND Date < '{str_date}'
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
        """Delegál a modul-szintű is_promoted_team()-hez (egy implementáció)."""
        return is_promoted_team(self.db, team, season)

    def _get_prev_season_avg(self, team: str, current_season: str | None = None) -> dict:
        """
        Ha egy csapat még nem játszott az aktuális szezonban,
        az előző szezon átlagos gólstatisztikáját adja vissza fallback-ként.

        JAVÍTÁS: Újonc/feljutott csapatoknál (akik az előző PL szezonban nem szerepeltek)
        kifejezetten gyenge ROOKIE_FALLBACK értékeket adunk vissza, hogy ne legyenek
        mesterségesen erősek a ligaátlag-szintű fallback miatt.

        Args:
            current_season : a meccs szezónja ('ÉÉÉÉ/ÉÉÉÉ'). Ha None, a live szezont
                             használja – csak predikciónál helyes. Tanításnál mindig
                             a meccs szezonját kell átadni, különben egy 2021-es
                             bennmaradó csapat tévesen ROOKIE_FALLBACK-et kaphat.
        """
        if current_season is None:
            import datetime as _dt
            now            = _dt.datetime.now()
            current_season = f"{now.year}/{now.year + 1}" if now.month >= 7 else f"{now.year - 1}/{now.year}"
        parts          = current_season.split("/")
        prev_season    = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        safe_team      = str(team).replace("'", "''")

        # Ha az előző szezonban sem szerepelt a PL-ben → újonc, gyenge prior
        if self._is_promoted_team(team, current_season):
            return ROOKIE_FALLBACK.copy()

        df = self.db.execute_query(f"""
            SELECT AVG(FTHG) as gf, AVG(FTAG) as ga FROM matches
            WHERE HomeTeam = '{safe_team}' AND Season = '{prev_season}'
        """)
        gf = float(df.iloc[0]["gf"]) if not df.empty and pd.notnull(df.iloc[0]["gf"]) else 1.0
        ga = float(df.iloc[0]["ga"]) if not df.empty and pd.notnull(df.iloc[0]["ga"]) else 1.5

        return {
            "points": 1.2, "xg_gen": gf, "xg_con": ga,
            "shots": 10.0, "shots_on_target": 3.2, "goals_conceded": ga,
            "last_match_date": None,
        }

    # ──────────────────────────────────────────────────────────
    #  Feature-sor összeállítása
    # ──────────────────────────────────────────────────────────

    def build_feature_row(
        self,
        home_team: str,
        away_team: str,
        date: str,
        elo_info: dict | None = None,
        season_pts_override: tuple[int, int] | None = None,
        season: str = "2025/2026",
    ) -> list | None:
        """
        14 feature-t számít a meccs bemeneti jellemzéséhez.
        Ismeretlen csapatoknál ROOKIE_FALLBACK értékeket alkalmaz.

        Args:
            season : a meccs szezónja. A Poisson liga-átlag számításhoz és az újonc-
                     detektáláshoz egyaránt szükséges – tanításnál kötelező átadni,
                     különben minden sor 2025/2026 defaultot kap.

        Returns:
            list[float] (nan/inf helyett 0.0), vagy None hiba esetén
        """
        # NaN/float guard: régebbi CSV-kben előfordulhat üres csapatnév cella
        if not isinstance(home_team, str) or not isinstance(away_team, str):
            return None
        home_team = home_team.strip()
        away_team = away_team.strip()
        if not home_team or not away_team:
            return None

        # Általános rolling stats (10 meccs, minden helyszín)
        # Ha nincs adat (újonc/szezon eleje), _get_prev_season_avg ad intelligens prior-t:
        # - feljutott csapatnál: ROOKIE_FALLBACK (gyenge)
        # - bennmaradónál: előző szezon saját statisztikája
        # JAVÍTÁS: season átadva, hogy helyes szezont vizsgáljon újonc-detektálásnál
        h_stats = self._get_rolling_stats(home_team, date) or self._get_prev_season_avg(home_team, current_season=season)
        a_stats = self._get_rolling_stats(away_team, date) or self._get_prev_season_avg(away_team, current_season=season)

        # Helyszín-specifikus forma (5 meccs, csak hazai ill. vendég)
        h_home_stats = self._get_rolling_stats(home_team, date, n_games=5, home_only=True)
        a_away_stats = self._get_rolling_stats(away_team, date, n_games=5, away_only=True)

        home_form_pts = h_home_stats["points"] if h_home_stats else h_stats["points"]
        away_form_pts = a_away_stats["points"] if a_away_stats else a_stats["points"]

        # Lövéspontosság
        h_acc    = h_stats["shots_on_target"] / (h_stats["shots"] + 0.1)
        a_acc    = a_stats["shots_on_target"] / (a_stats["shots"] + 0.1)

        # Poisson-alapú várható pontok
        # JAVÍTÁS: season átadva – korábban mindig 2025/2026 defaultolt, ami téves
        # liga-átlagot adott a korábbi szezonok tanítósorainál (pl. 2021/2022 meccs
        # 2025/2026 ligaátlaggal számolt xPts-t kapott).
        p_res = self.poisson.calculate(home_team, away_team, season=season, up_to_date=date)
        if p_res:
            h_xpts = (p_res["home_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
            a_xpts = (p_res["away_win_prob"] / 100 * 3) + (p_res["draw_prob"] / 100)
        else:
            h_xpts, a_xpts = 1.0, 1.0

        # Elo különbség
        str_date = str(date)
        if elo_info:
            elo_diff = elo_info["h"] - elo_info["a"]
        else:
            elo_diff = (
                self.elo_mgr.get_rating(home_team, str_date)
                - self.elo_mgr.get_rating(away_team, str_date)
            )

        # Logaritmikus pihenőnap-különbség (kupamérkőzéseket is figyelembe véve)
        real_last_h = self._get_last_match_date(home_team, str_date)
        real_last_a = self._get_last_match_date(away_team, str_date)
        rest_h      = self._days_since(real_last_h, str_date)
        rest_a      = self._days_since(real_last_a, str_date)
        log_rest_diff = np.log1p(rest_h) - np.log1p(rest_a)

        # Szezonos pontszám különbség
        # Ha cache-ből jön (prepare_dataset), nem indítunk DB query-t
        if season_pts_override is not None:
            season_pts_h, season_pts_a = season_pts_override
        else:
            season_pts_h = self._get_season_points(home_team, str_date)
            season_pts_a = self._get_season_points(away_team, str_date)

        # Draw-specifikus feature-ök
        home_draw_rate = self._get_draw_rate(home_team, str_date)
        away_draw_rate = self._get_draw_rate(away_team, str_date)
        h2h_draw_rate  = self._get_h2h_draw_rate(home_team, away_team, str_date)

        raw_row = [
            h_stats["xg_gen"]        - a_stats["xg_con"],   # h_xg_attack_vs_a_def
            a_stats["xg_gen"]        - h_stats["xg_con"],   # a_xg_attack_vs_h_def
            h_stats["points"]        - a_stats["points"],   # form_diff
            h_stats["xg_gen"]        - a_stats["xg_gen"],   # xg_gen_diff
            h_stats["goals_conceded"]- a_stats["goals_conceded"],  # goals_conceded_diff
            h_acc                    - a_acc,                # shot_accuracy_diff
            h_xpts                   - a_xpts,              # poisson_xpts_diff
            elo_diff,                                       # elo_diff
            self._get_h2h_balance(home_team, away_team, str_date),  # h2h_balance
            home_form_pts,                                  # home_form_pts
            away_form_pts,                                  # away_form_pts
            log_rest_diff,                                  # log_rest_days_diff
            season_pts_h - season_pts_a,                   # season_pts_diff
            home_draw_rate,                                 # home_draw_rate
            away_draw_rate,                                 # away_draw_rate
            h2h_draw_rate,                                  # h2h_draw_rate
        ]

        # Nan/inf → 0.0
        return [
            float(v) if (v is not None and not pd.isnull(v) and not np.isinf(v)) else 0.0
            for v in raw_row
        ]

    def _get_last_match_date(self, team: str, before_date: str) -> str | None:
        """Az utolsó lejátszott meccs dátuma (all_fixtures táblából, kupákat is beleértve)."""
        safe_team = str(team).replace("'", "''")
        try:
            df = self.db.execute_query(f"""
                SELECT Date FROM all_fixtures
                WHERE Team = '{safe_team}' AND Date < '{before_date}'
                ORDER BY Date DESC
                LIMIT 1
            """)
            return df.iloc[0]["Date"] if not df.empty else None
        except Exception:
            return None

    def _days_since(self, last_date, ref_date: str) -> int:
        """Napok száma az utolsó meccs óta; None esetén DEFAULT_REST_DAYS."""
        if pd.isnull(last_date) or last_date is None:
            return DEFAULT_REST_DAYS
        try:
            days = (pd.to_datetime(ref_date).date() - pd.to_datetime(last_date).date()).days
            # JAVÍTÁS: Maximalizáljuk 30 napban, hogy a több éve kiesett csapatok ne kapjanak torz feature-t
            return min(max(days, 0), 30)
        except Exception:
            return DEFAULT_REST_DAYS

    # ──────────────────────────────────────────────────────────
    #  Tanítóhalmaz előkészítése
    # ──────────────────────────────────────────────────────────

    def _build_season_points_cache(self, df_matches: pd.DataFrame) -> dict[str, dict[str, int]]:
        """
        OPTIMALIZÁLÁS: Egyetlen menetben kumulatív szezonpontokat számít minden csapathoz,
        ahelyett hogy meccsenként külön DB query-t indítana (_get_season_points).

        Returns:
            { date_str: { team: cumulative_points } }
            Pl. cache["2024-11-01"]["Arsenal"] = 24
        """
        # Rendezés időrendben (már így jön, de biztosítjuk)
        df = df_matches.sort_values("Date").copy()
        df["Date"] = df["Date"].astype(str)

        # Kumulatív pontok csapatonként, szezonon belül
        running: dict[str, dict[str, int]] = {}   # { season: { team: pts } }
        cache:   dict[str, dict[str, int]] = {}   # { date: { team: pts } }

        for _, row in df.iterrows():
            date   = str(row["Date"])
            season = row.get("Season", "")
            h      = row["HomeTeam"]
            a      = row["AwayTeam"]
            ftr    = row["FTR"]

            # Snapshot BEFORE this match (meccs előtti állapot)
            season_pts = running.setdefault(season, {})
            if date not in cache:
                cache[date] = {}
            cache[date][h] = season_pts.get(h, 0)
            cache[date][a] = season_pts.get(a, 0)

            # Update running totals
            if ftr == "D":
                season_pts[h] = season_pts.get(h, 0) + 1
                season_pts[a] = season_pts.get(a, 0) + 1
            elif ftr == "H":
                season_pts[h] = season_pts.get(h, 0) + 3
            elif ftr == "A":
                season_pts[a] = season_pts.get(a, 0) + 3

        return cache

    def prepare_dataset(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Az összes meccsből feature-mátrixot és célvektort épít.
        Az Elo-history az első híváskor épül fel (guard-dal védett).

        OPTIMALIZÁLÁS: A szezonos pontokat egyetlen menetben számítjuk ki
        (_build_season_points_cache), így elkerüljük az N×2 per-meccs DB query-t.

        Returns:
            (X, y) numpy tömbök
        """
        df_matches = self.db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
        self.elo_mgr.build_history()

        # Szezonos pontok cache előre felépítve – nem kell meccsenként DB-t kérdezni
        season_pts_cache = self._build_season_points_cache(df_matches)

        features, targets = [], []
        total, failed = 0, 0

        for _, match in df_matches.iterrows():
            date   = str(match["Date"])
            h_team = match["HomeTeam"]
            a_team = match["AwayTeam"]
            total += 1

            try:
                # Szezonos pontok a cache-ből (0 query helyett O(1))
                day_cache    = season_pts_cache.get(date, {})
                season_pts_h = day_cache.get(h_team, 0)
                season_pts_a = day_cache.get(a_team, 0)

                row = self.build_feature_row(
                    h_team, a_team, date,
                    season_pts_override=(season_pts_h, season_pts_a),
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

    # ──────────────────────────────────────────────────────────
    #  Tanítás
    # ──────────────────────────────────────────────────────────

    def train(self, tune_hyperparams: bool = False) -> None:
        """
        Teljes tanítási pipeline:
          1. Adatfrissítés és feature-generálás
          2. 60/20/20 időrendi split
          3. XGBoost tanítás (opcionális Optuna hangolással)
          4. LightGBM tanítás (ha use_ensemble=True)
          5. Ensemble súlyok log-loss alapú optimalizálása
          6. Valószínűség-kalibráció (isotonic regression)
          7. Mentés + holdout kiértékelés
        """
        self.db.update_data()
        X, y = self.prepare_dataset()

        if len(X) < 200:
            print("Tanítás leállítva: minimum 200 minta szükséges.")
            return

        n    = len(X)
        i60  = int(n * TRAIN_RATIO)
        i80  = int(n * VAL_RATIO)

        X_train_raw, y_train = X[:i60],  y[:i60]
        X_val_raw,   y_val   = X[i60:i80], y[i60:i80]
        X_cal_raw,   y_cal   = X[i80:],  y[i80:]

        self.scaler.fit(X_train_raw)
        X_train = self.scaler.transform(X_train_raw)
        X_val   = self.scaler.transform(X_val_raw)
        X_cal   = self.scaler.transform(X_cal_raw)

        # Opcionális hiperparaméter-hangolás
        if tune_hyperparams and OPTUNA_AVAILABLE:
            best_params = self._optuna_tune(X_train, y_train, X_val, y_val)
            self.xgb_model.set_params(**best_params)

        print(f"XGBoost tanítása ({len(X_train)} train / {len(X_val)} val / {len(X_cal)} calib)...")
        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # LightGBM – Optuna hangolással, hogy egyenrangú versenytárs legyen az XGB-vel
        if self.use_ensemble:
            if tune_hyperparams and OPTUNA_AVAILABLE:
                print("LightGBM Optuna hangolás...")
                best_lgb_params = self._optuna_tune_lgb(X_train, y_train, X_val, y_val)
            else:
                best_lgb_params = {
                    "learning_rate": 0.015, "num_leaves": 63, "max_depth": 6,
                    "min_data_in_leaf": 15, "feature_fraction": 0.8,
                    "bagging_fraction": 0.8, "bagging_freq": 5,
                }

            print("LightGBM tanítása...")
            lgb_train_ds = lgb.Dataset(X_train, label=y_train)
            lgb_val_ds   = lgb.Dataset(X_val,   label=y_val, reference=lgb_train_ds)
            lgb_params = {
                "objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                "verbose": -1, "seed": 42,
                **best_lgb_params,
            }
            self.lgb_model = lgb.train(
                lgb_params, lgb_train_ds,
                num_boost_round=600,
                valid_sets=[lgb_val_ds],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )

        # Kalibráció – XGB ELŐBB kalibrálódik, UTÁNA optimalizálunk ensemble súlyt
        # Ez biztosítja hogy az optimizer ugyanazt a kalibrált XGB-t látja mint a predikció
        print("Valószínűség-kalibráció (isotonic)...")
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
                print(f"Kalibráció kihagyva: {e}")

        # Ensemble súlyok – kalibrált XGB vs nyers LGB, fair korlátokkal
        if self.use_ensemble and self.lgb_model is not None:
            print("Ensemble súlyok optimalizálása (kalibrált XGB alapján)...")
            self.ensemble_w = self._optimize_ensemble_weights(X_cal, y_cal)
            print(f"Ensemble: XGB={self.ensemble_w[0]:.3f} / LGB={self.ensemble_w[1]:.3f}")

        self._save()
        self._evaluate(X_cal, y_cal)

    # ──────────────────────────────────────────────────────────
    #  Ensemble súlyok optimalizálása
    # ──────────────────────────────────────────────────────────

    def _optimize_ensemble_weights(
        self,
        X_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> tuple[float, float]:
        """
        L-BFGS-B optimalizálással megkeresi a log-loss-t minimalizáló
        XGB/LGB keverési arányt a kalibrációs halmazon.

        FONTOS: a kalibrált XGB valószínűségeit használja (nem a nyers predict_proba-t),
        mert a predikcióban is a kalibrált változat fut – így fair az összehasonlítás.
        Minimum 30% XGB súly: megakadályozza hogy az optimizer teljesen kiszorítsa
        az XGB-t pusztán a kalibrációs halmaz véletlenjei alapján.
        """
        from sklearn.metrics import log_loss as sk_log_loss

        # Kalibrált XGB – ugyanaz mint predikcióban
        xgb_proba = (
            self.calibrator.predict_proba(X_cal)
            if self.calibrator
            else self.xgb_model.predict_proba(X_cal)
        )
        lgb_raw   = self.lgb_model.predict(X_cal)
        lgb_proba = lgb_raw if len(lgb_raw.shape) > 1 else lgb_raw.reshape(-1, 3)

        def objective(w):
            blended = w[0] * xgb_proba + (1.0 - w[0]) * lgb_proba
            blended = np.clip(blended, 1e-7, 1.0)
            blended /= blended.sum(axis=1, keepdims=True)
            return sk_log_loss(y_cal, blended)

        # Korlát: XGB minimum 30%, maximum 70% – fair verseny, nem totális kiszorítás
        result = minimize(objective, x0=[0.5], bounds=[(0.30, 0.70)], method="L-BFGS-B")
        w_xgb  = float(result.x[0])
        return (round(w_xgb, 4), round(1.0 - w_xgb, 4))

    # ──────────────────────────────────────────────────────────
    #  Optuna hiperparaméter-hangolás
    # ──────────────────────────────────────────────────────────

    def _optuna_tune_lgb(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_trials: int = 30,
    ) -> dict:
        """
        Optuna hangolás LightGBM-hez – ugyanolyan feltételekkel mint az XGB-nél,
        hogy valóban egyenrangú versenytársak legyenek az ensemble-ben.
        """
        from sklearn.metrics import log_loss as sk_log_loss
        print(f"LGB Optuna hangolás ({n_trials} trial, 5-fold CV)...")

        X_all = np.vstack([X_train, X_val])
        y_all = np.hstack([y_train, y_val])
        tscv  = TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "objective": "multiclass", "num_class": 3, "metric": "multi_logloss",
                "verbose": -1, "seed": 42,
                "learning_rate":      trial.suggest_float("learning_rate",    0.005, 0.05, log=True),
                "num_leaves":         trial.suggest_int("num_leaves",           20,    127),
                "max_depth":          trial.suggest_int("max_depth",             3,      7),
                "min_data_in_leaf":   trial.suggest_int("min_data_in_leaf",      5,     40),
                "feature_fraction":   trial.suggest_float("feature_fraction",  0.6,    0.9),
                "bagging_fraction":   trial.suggest_float("bagging_fraction",  0.6,    0.9),
                "bagging_freq":       trial.suggest_int("bagging_freq",          1,      7),
                "reg_alpha":          trial.suggest_float("reg_alpha",          0.0,    2.0),
                "reg_lambda":         trial.suggest_float("reg_lambda",         0.0,    2.0),
            }
            fold_losses = []
            for tr_idx, vl_idx in tscv.split(X_all):
                ds_tr = lgb.Dataset(X_all[tr_idx], label=y_all[tr_idx])
                ds_vl = lgb.Dataset(X_all[vl_idx], label=y_all[vl_idx], reference=ds_tr)
                m = lgb.train(
                    params, ds_tr,
                    num_boost_round=400,
                    valid_sets=[ds_vl],
                    callbacks=[lgb.early_stopping(20, verbose=False)],
                )
                preds = m.predict(X_all[vl_idx]).reshape(-1, 3)
                fold_losses.append(sk_log_loss(y_all[vl_idx], preds))
            return float(np.mean(fold_losses))

        study = optuna.create_study(direction="minimize")
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        print(f"LGB legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    def _optuna_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        n_trials: int = 30,
    ) -> dict:
        """
        5-fold időrendi keresztvalidációval keresi az XGBoost legjobb
        hiperparamétereit Optuna segítségével.
        """
        from sklearn.metrics import log_loss as sk_log_loss
        print(f"Optuna hangolás ({n_trials} trial, 5-fold CV)...")

        X_all = np.vstack([X_train, X_val])
        y_all = np.hstack([y_train, y_val])
        tscv  = TimeSeriesSplit(n_splits=5)

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators",     100, 400),
                "max_depth":        trial.suggest_int("max_depth",           3,   7),
                "learning_rate":    trial.suggest_float("learning_rate",  0.005, 0.05, log=True),
                "reg_alpha":        trial.suggest_float("reg_alpha",        0.1,  1.0),
                "reg_lambda":       trial.suggest_float("reg_lambda",       0.5,  2.0),
                "min_child_weight": trial.suggest_int("min_child_weight",     3,  10),
                "subsample":        trial.suggest_float("subsample",        0.6,  0.9),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6,  0.9),
                "gamma":            trial.suggest_float("gamma",            0.0,  0.3),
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
        print(f"Legjobb CV log_loss: {study.best_value:.4f}")
        return study.best_params

    # ──────────────────────────────────────────────────────────
    #  Kiértékelés
    # ──────────────────────────────────────────────────────────

    def _evaluate(self, X_cal: np.ndarray, y_cal: np.ndarray) -> None:
        """
        Holdout kiértékelés: XGB vs LGB fejenkénti összehasonlítás + ensemble.
        Ez megmutatja melyik modell valóban jobb – nem csak az optimizer döntése alapján.
        """
        from sklearn.metrics import classification_report, log_loss as sk_log_loss

        # --- XGBoost (kalibrált) ---
        xgb_proba = (
            self.calibrator.predict_proba(X_cal)
            if self.calibrator
            else self.xgb_model.predict_proba(X_cal)
        )
        xgb_preds = np.argmax(xgb_proba, axis=1)
        xgb_loss  = sk_log_loss(y_cal, xgb_proba)

        print("\n" + "="*55)
        print("XGBoost (kalibrált) – holdout kiértékelés:")
        print("="*55)
        print(classification_report(y_cal, xgb_preds, target_names=["Home", "Draw", "Away"]))
        print(f"XGB Log Loss: {xgb_loss:.4f}")

        # --- LightGBM (önállóan) ---
        if self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_cal)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)
            lgb_preds = np.argmax(lgb_proba, axis=1)
            lgb_loss  = sk_log_loss(y_cal, lgb_proba)

            print("\n" + "="*55)
            print("LightGBM (önállóan) – holdout kiértékelés:")
            print("="*55)
            print(classification_report(y_cal, lgb_preds, target_names=["Home", "Draw", "Away"]))
            print(f"LGB Log Loss: {lgb_loss:.4f}")

            # --- Ensemble ---
            w_xgb, w_lgb = self.ensemble_w
            blend_proba  = w_xgb * xgb_proba + w_lgb * lgb_proba
            blend_proba  = np.clip(blend_proba, 1e-7, 1.0)
            blend_proba /= blend_proba.sum(axis=1, keepdims=True)
            blend_preds  = np.argmax(blend_proba, axis=1)
            blend_loss   = sk_log_loss(y_cal, blend_proba)

            print("\n" + "="*55)
            print(f"Ensemble (XGB={w_xgb:.2f} / LGB={w_lgb:.2f}) – holdout:")
            print("="*55)
            print(classification_report(y_cal, blend_preds, target_names=["Home", "Draw", "Away"]))
            print(f"Ensemble Log Loss: {blend_loss:.4f}")

            # --- Összefoglaló ---
            print("\n" + "="*55)
            print("ÖSSZEFOGLALÓ – ki a jobb?")
            print("="*55)
            winner = "XGB" if xgb_loss < lgb_loss else "LGB"
            print(f"  XGB Log Loss:      {xgb_loss:.4f}")
            print(f"  LGB Log Loss:      {lgb_loss:.4f}")
            print(f"  Ensemble Log Loss: {blend_loss:.4f}")
            print(f"  → Önállóan jobb: {winner}  (alacsonyabb = jobb)")
            if abs(xgb_loss - lgb_loss) < 0.005:
                print("  → A különbség minimális (<0.005) – az ensemble súly nem mérvadó!")
        else:
            print(f"Log Loss (kalibrált XGB): {xgb_loss:.4f}")

    # ──────────────────────────────────────────────────────────
    #  Predikció
    # ──────────────────────────────────────────────────────────

    def predict(
        self,
        home_team: str,
        away_team: str,
        date: str | None = None,
        elo_info: dict | None = None,
        poisson_result: dict | None = None,
        season: str | None = None,
    ) -> dict | None:
        """
        Visszaadja a meccs kimenetelének valószínűségét és várható gólszámait.

        Args:
            home_team      : hazai csapat neve
            away_team      : vendég csapat neve
            date           : meccs dátuma (YYYY-MM-DD)
            elo_info       : { 'h': float, 'a': float } – ha meg van adva, nem kérdezi le
            poisson_result : előre kiszámított Poisson-eredmény dict (opcionális)
            season         : aktuális szezon ('ÉÉÉÉ/ÉÉÉÉ') – újonc-detektáláshoz és
                             Poisson liga-átlag számításhoz. Ha None, a dátumból számolja.

        Returns:
            {
                home_win_prob, draw_prob, away_win_prob (%)
                home_exp, away_exp (várható gólszám)
            }
            vagy None ha a modell vagy a feature-sor nem elérhető
        """
        today      = datetime.now().strftime("%Y-%m-%d")
        stats_date = date if (date and date <= today) else today

        # Ha a hívó nem adja meg a szezont, a dátumból határozzuk meg
        # (jobb mint a hardkódolt default, ami szezonváltáskor elromlik)
        if season is None:
            year  = int(stats_date[:4])
            month = int(stats_date[5:7])
            season = f"{year}/{year + 1}" if month >= 7 else f"{year - 1}/{year}"

        row = self.build_feature_row(home_team, away_team, stats_date, elo_info, season=season)
        if row is None:
            return None

        X_input = np.array([row])

        # Scaler ellenőrzés – ha nincs fittelve, kényszerített fit
        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except Exception:
            X_all, _ = self.prepare_dataset()
            self.scaler.fit(X_all)
            os.makedirs(MODEL_DIR, exist_ok=True)
            joblib.dump(self.scaler, SCALER_PATH)

        X_scaled = self.scaler.transform(X_input)

        # XGBoost predikció (kalibrált, ha elérhető)
        xgb_proba = (
            self.calibrator.predict_proba(X_scaled)[0]
            if self.calibrator
            else self.xgb_model.predict_proba(X_scaled)[0]
        )

        # Ensemble keverés
        if self.use_ensemble and self.lgb_model is not None:
            lgb_raw   = self.lgb_model.predict(X_scaled)
            lgb_proba = np.array(lgb_raw).reshape(-1, 3)[0]
            w_xgb, w_lgb = self.ensemble_w
            probs = w_xgb * xgb_proba + w_lgb * lgb_proba
        else:
            probs = xgb_proba

        # Laplace-simítás
        smoothed = (probs + SMOOTHING_CONST) / (probs + SMOOTHING_CONST).sum()

        # Várható gólszámok Poissonból
        p_res = poisson_result or self.poisson.calculate(home_team, away_team, up_to_date=date)

        return {
            "home_win_prob": round(float(smoothed[0] * 100), 1),
            "draw_prob":     round(float(smoothed[1] * 100), 1),
            "away_win_prob": round(float(smoothed[2] * 100), 1),
            "home_exp":      round(float(p_res["home_exp"]), 2) if p_res else 1.2,
            "away_exp":      round(float(p_res["away_exp"]), 2) if p_res else 1.2,
        }