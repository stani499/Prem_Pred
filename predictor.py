"""
predictor.py – Predikciós motor

Tartalmaz:
  - _empirical_stats(): BTTS statisztikák egyetlen DB-lekérdezéssel
  - _empirical_score_rates(): H2H alapú végeredmény-arányok
  - build_extended_markets(): fogadási piacok (BTTS, top-8 eredmény)
  - RookieTeamHandler: feljutó/kiesett csapatok baseline kezelése
  - PredictionEngine: összefogja az összes modellt egy egységes API mögé

Változások az előző verzióhoz képest:
  1. Hibrid súlyok: fix (0.30, 0.55, 0.15) → cross-validált SLSQP optimalizálás
     (optimize_hybrid_weights() metódus, train_all.py végén hívandó)
  2. Mechanikus Draw Override (poi_max ≤ 36.5 szabály) eltávolítva –
     kiváltja a draw_tendency feature az XGB és Logisztikus modellekben
  3. BTTS blend zárójel javítva (operátori precedencia clarification)
  4. HYBRID_WEIGHTS_PATH: mentett súlyok automatikusan betöltődnek __init__-ben
"""

import datetime
import math
import logging
import os

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss as sk_log_loss

from models.poisson  import PoissonModel
from models.logistic import LogisticModel
from models.elo      import EloManager, PROMOTED_RATING
from models.xgboost  import XGBoostModel
from database        import SEASON_START_MONTH

BASE_DIR             = os.path.dirname(os.path.abspath(__file__))
HYBRID_WEIGHTS_PATH  = os.path.join(BASE_DIR, "models", "saved", "hybrid_weights.pkl")
DEFAULT_HYBRID_W     = (0.30, 0.55, 0.15)   # (w_xgb, w_log, w_poi) – fallback, ha nincs mentett


def _poisson_pmf(k: int, lam: float) -> float:
    """P(X = k) ahol X ~ Poisson(lam). Ha lam ≤ 0, 0.01-re korrigál."""
    if lam is None or lam <= 0:
        lam = 0.01
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def _empirical_stats(db, home_team: str, away_team: str, date: str, n: int = 10) -> float:
    """
    Egyetlen DB-lekérdezéssel kiszámolja mindkét csapat utolsó N meccsének BTTS-rátáját.

    Visszatér: btts_rate (float)
    """
    safe_h = str(home_team).replace("'", "''")
    safe_a = str(away_team).replace("'", "''")

    # Paraméteres lekérdezés – nem f-string – az SQL injection megelőzéséhez.
    # DuckDB a ? helyőrzőket pozíció szerint tölti ki, CTÉ-ben is.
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
        safe_h, safe_h, date, n,   # home_matches
        safe_a, safe_a, date, n,   # away_matches
        safe_a, safe_a, date, n,   # home_opp
        safe_h, safe_h, date, n,   # away_opp
    ])

    if df is None or df.empty:
        return 0.65 * 0.65

    h_rows = df[(df["team"] == safe_h) & (df["side"].isin(["home", "away_opp"]))].head(n)
    a_rows = df[(df["team"] == safe_a) & (df["side"].isin(["away", "home_opp"]))].head(n)

    def scored_rate(rows):
        return float((rows["gf"] >= 1).mean()) if len(rows) > 0 else 0.65

    return scored_rate(h_rows) * scored_rate(a_rows)


def _empirical_score_rates(db, home_team: str, away_team: str, date: str, n: int = 10) -> dict:
    """
    H2H alapú végeredmény-előfordulási arányok (csak ha ≥3 meccs áll rendelkezésre).
    Az eredményeket mindig a jelenlegi hazai csapat szemszögéből normalizálja (CASE WHEN).
    Ha nincs elég H2H adat, üres dict → a mátrix-simítás automatikusan kimarad.
    """
    # safe_h / safe_a csak a CASE WHEN label-hez kell (nem SQL-szűréshez),
    # de az összes szűrési feltétel paraméteres helyőrzővel megy – injection-mentes.
    safe_h = home_team.replace("'", "''")
    safe_a = away_team.replace("'", "''")
    df = db.execute_query(f"""
        SELECT
            CASE WHEN HomeTeam = '{safe_h}' THEN FTHG ELSE FTAG END AS h_goals,
            CASE WHEN HomeTeam = '{safe_h}' THEN FTAG ELSE FTHG END AS a_goals
        FROM matches
        WHERE ((HomeTeam = ? AND AwayTeam = ?) OR (HomeTeam = ? AND AwayTeam = ?))
          AND Date < ?
        ORDER BY Date DESC LIMIT ?
    """, [home_team, away_team, away_team, home_team, date, n])
    if df is None or len(df) < 3:
        return {}
    rates = {}
    for _, row in df.iterrows():
        key = f"{int(row['h_goals'])}-{int(row['a_goals'])}"
        rates[key] = rates.get(key, 0) + 1
    total = sum(rates.values())
    return {k: v / total for k, v in rates.items()}


def build_extended_markets(
    home_exp: float, away_exp: float, max_goals: int = 7,
    db=None, home_team: str = None, away_team: str = None, date: str = None, rho: float = -0.18,
) -> dict:
    """
    Fogadási piacok számítása: BTTS, top-8 legvalószínűbb eredmény.

    Súlyok:
      BTTS = 70% Poisson + 30% empirikus
      Végeredmény = 100% DC-mátrix (H2H empirikus kikapcsolva, hogy ne torzítson)

    Javítás: BTTS blend zárójelezése explicitté téve (operátori precedencia clarification).
      Volt:  0.70 * poisson_btts + 0.30 * emp_btts if emp_btts is not None else poisson_btts
      Most:  (0.70 * poisson_btts + 0.30 * emp_btts) if emp_btts is not None else poisson_btts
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
    emp_btts, emp_scores = None, {}
    if db and home_team and away_team and date:
        try:
            emp_btts = _empirical_stats(db, home_team, away_team, date)
        except Exception as e:
            logging.warning("Empirikus BTTS hiba: %s", e)
        try:
            emp_scores = _empirical_score_rates(db, home_team, away_team, date)
        except Exception as e:
            logging.warning("Empirikus végeredmény-ráta hiba: %s", e)

    # Javított zárójelezés: a blend csak akkor aktív, ha emp_btts nem None
    blended_btts = (0.70 * poisson_btts + 0.30 * emp_btts) if emp_btts is not None else poisson_btts
    btts_yes = max(0.0, min(1.0, blended_btts))

    flat = [((h, a), matrix[h][a]) for h in range(max_goals + 1) for a in range(max_goals + 1)]
    flat_total = sum(p for _, p in flat)
    if flat_total > 0:
        flat = [((h, a), p / flat_total) for (h, a), p in flat]
    flat.sort(key=lambda x: x[1], reverse=True)
    top_scores = [{"score": f"{h}-{a}", "prob": round(p * 100, 1)} for (h, a), p in flat[:8]]

    return {
        "top_scores": top_scores,
        "btts_yes":   round(btts_yes * 100, 1),
        "btts_no":    round((1.0 - btts_yes) * 100, 1),
    }


class RookieTeamHandler:
    """
    Olyan csapatok kezelése, amelyekre nincs PL-adat az előző szezonból.
    Baseline értékeket az elmúlt 3 szezon feljutóinak átlagából számítja.
    """

    def __init__(self, db):
        self.db = db
        self._promoted_cache: dict = {}

    def get_relegated_baseline(self, current_season: str = None) -> tuple[float, float]:
        """
        Az előző szezon leggyengébb csapatának gólátlagát adja vissza.
        Mindig az explicit előző szezont kérdezi le (nem a DB legfrissebbjét),
        hogy az aktuális szezonban kieső csapatokat ne vegye figyelembe.
        """
        if current_season is None:
            current_season = _current_season()
        cache_key = f"relegated_{current_season}"
        if cache_key in self._promoted_cache:
            return self._promoted_cache[cache_key]

        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            logging.warning("get_relegated_baseline: nem értelmezhető szezon '%s'", current_season)
            return (0.9, 1.6)

        query = f"""
        WITH all_results AS (
            SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA FROM matches WHERE Season = '{prev_season}'
            UNION ALL
            SELECT AwayTeam, FTAG, FTHG FROM matches WHERE Season = '{prev_season}'
        ),
        team_stats AS (
            SELECT Team, SUM(GF) AS total_gf, SUM(GA) AS total_ga, COUNT(*) AS mp,
                SUM(CASE WHEN GF > GA THEN 3 WHEN GF = GA THEN 1 ELSE 0 END) AS pts
            FROM all_results GROUP BY Team
        )
        SELECT (total_gf * 1.0 / mp) AS avg_s, (total_ga * 1.0 / mp) AS avg_c
        FROM team_stats ORDER BY pts ASC LIMIT 1
        """
        try:
            df = self.db.execute_query(query)
            if not df.empty:
                result = float(df.iloc[0]["avg_s"]), float(df.iloc[0]["avg_c"])
                self._promoted_cache[cache_key] = result
                return result
        except Exception as e:
            logging.warning("get_relegated_baseline hiba: %s", e)

        result = (0.9, 1.6)
        self._promoted_cache[cache_key] = result
        return result

    def get_promoted_baseline(self, current_season: str = None) -> tuple[float, float]:
        """Az elmúlt 3 szezon feljutóinak átlagos gól/meccs és kapott gól/meccs mutatója."""
        if current_season is None:
            current_season = _current_season()
        if current_season in self._promoted_cache:
            return self._promoted_cache[current_season]

        try:
            parts = current_season.split("/")
            y0, y1 = int(parts[0]), int(parts[1])
            seasons_to_check = [f"{y0 - i}/{y1 - i}" for i in range(1, 4)]
            promoted_stats = []

            for season in seasons_to_check:
                pp  = season.split("/")
                prev_season = f"{int(pp[0]) - 1}/{int(pp[1]) - 1}"
                cur_teams  = set(self.db.execute_query(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{season}' "
                    f"UNION SELECT DISTINCT AwayTeam AS t FROM matches WHERE Season='{season}'"
                )["t"].tolist())
                prev_teams = set(self.db.execute_query(
                    f"SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season='{prev_season}' "
                    f"UNION SELECT DISTINCT AwayTeam AS t FROM matches WHERE Season='{prev_season}'"
                )["t"].tolist())
                rookies = cur_teams - prev_teams
                if not rookies:
                    continue
                # MEGJEGYZÉS: a safe_list interpoláció alacsony kockázatú (kontrollált csapatnevek),
                # de szándékos – a DuckDB paraméteres IN() lista szintaxisa dialektus-specifikus.
                safe_list = ",".join([f"'{t.replace(chr(39), chr(39)*2)}'" for t in rookies if isinstance(t, str)])
                df = self.db.execute_query(f"""
                    SELECT HomeTeam AS Team, FTHG AS GF, FTAG AS GA
                    FROM matches WHERE Season='{season}' AND HomeTeam IN ({safe_list})
                    UNION ALL
                    SELECT AwayTeam, FTAG, FTHG
                    FROM matches WHERE Season='{season}' AND AwayTeam IN ({safe_list})
                """)
                if not df.empty:
                    promoted_stats.append({"avg_scored": df["GF"].mean(), "avg_conceded": df["GA"].mean()})

            if promoted_stats:
                avg_s = sum(x["avg_scored"]   for x in promoted_stats) / len(promoted_stats)
                avg_c = sum(x["avg_conceded"] for x in promoted_stats) / len(promoted_stats)
                result = round(avg_s, 4), round(avg_c, 4)
                self._promoted_cache[current_season] = result
                return result

        except Exception as e:
            logging.warning("get_promoted_baseline hiba: %s", e)

        self._promoted_cache[current_season] = (1.00, 1.55)
        return 1.00, 1.55

    def is_rookie(self, team: str, current_season: str = None) -> bool:
        """Igaz, ha a csapat nem szerepelt a PL-ben az előző szezonban."""
        if current_season is None:
            current_season = _current_season()
        safe = str(team).replace("'", "''")
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
        except Exception:
            logging.warning("is_rookie: nem értelmezhető szezon '%s'", current_season)
            return False
        try:
            df = self.db.execute_query(
                "SELECT COUNT(*) AS cnt FROM matches "
                "WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?",
                [team, team, prev_season],
            )
            return (int(df.iloc[0]["cnt"]) if not df.empty else 0) == 0
        except Exception:
            return False


def _current_season() -> str:
    """Aktuális szezon 'ÉÉÉÉ/ÉÉÉÉ' formátumban.
    Határ: SEASON_START_MONTH (augusztus) – konzisztens database.py-jal."""
    now = datetime.datetime.now()
    return f"{now.year}/{now.year + 1}" if now.month >= SEASON_START_MONTH else f"{now.year - 1}/{now.year}"


class PredictionEngine:
    """
    Az összes predikciós modell összefogója.

    Algoritmusok:
      - Poisson (Matematikai)
      - Logisztikus Regresszió
      - XGBoost
      - Hibrid (Profi): empirikusan optimalizált súlyok (SLSQP, cross-validált)

    Feljutók: ROOKIE_ELO (1380) prior-t kapnak; a rolling stats fallback a modell belsejében kezeli a hiányzó adatot.

    Hibrid súlyok:
      - Betöltés: models/saved/hybrid_weights.pkl (ha létezik), különben DEFAULT_HYBRID_W
      - Generálás: optimize_hybrid_weights() – train_all.py végén hívandó, minden modell betanítása UTÁN
      - A fix (0.30, 0.55, 0.15) heurisztikát felváltja egy holdout-alapú SLSQP optimalizálás

    Draw Override eltávolítva:
      A poi_max ≤ 36.5 mechanikus szabály helyett a draw_tendency feature kezeli a döntetlenhajlamot
      az XGB és Logisztikus modellekben – a modell maga tanulja meg a összefüggést.
    """

    @property
    def CURRENT_SEASON(self) -> str:
        # Property (nem osztályváltozó): szezoncserén átívelő futásnál
        # a befagyasztott változó a régi szezont használná.
        return _current_season()

    HOME_ADVANTAGE      = 1.05
    ROOKIE_ELO          = PROMOTED_RATING
    LEAGUE_AVG_SCORED   = 1.40
    LEAGUE_AVG_CONCEDED = 1.40

    def __init__(self, db):
        self.db      = db
        self.poisson  = PoissonModel(db)
        self.logistic = LogisticModel(db)
        self.xgb      = XGBoostModel(db)
        self.elo      = EloManager(db)
        self.rookie   = RookieTeamHandler(db)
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

    def optimize_hybrid_weights(self, verbose: bool = True) -> tuple[float, float, float]:
        """
        Walk-forward cross-validált hibrid súlyoptimalizálás SLSQP algoritmussal.

        A korábbi implementáció problémája:
          Az "utolsó 20% holdout" ugyanaz a periódus, amit a backteszter out-of-sample-ként
          értékel → ha train_all.py-ban ez futott, a súlyok azon a halmazon voltak fittelve,
          amelyen a backteszter tesztel (adatszivárgás).

        Új stratégia – walk-forward CV:
          Fold 1: Train [S1..S3] → SLSQP → Test [S4]
          Fold 2: Train [S1..S4] → SLSQP → Test [S5]
          ...
          Végső súly = fold-átlag (stabil, nem overfittel egy szezonra)

        Garancia: minden fold test-je soha nem szerepelt az adott fold optimalizálásában.

        Mikor hívd:
          train_all.py végén, az összes modell (XGB, Logisztikus) betanítása UTÁN.
          A súlyok automatikusan mentődnek és a következő induláskor betöltődnek.

        Visszatér: (w_xgb, w_log, w_poi) tuple
        """
        MIN_TRAIN_SEASONS    = 3
        MIN_SAMPLES_PER_FOLD = 30
        _RESULT_MAP          = {"H": 0, "D": 1, "A": 2}

        df_all = self.db.execute_query(
            "SELECT HomeTeam, AwayTeam, Date, FTR, Season FROM matches ORDER BY Date ASC"
        )
        if df_all.empty:
            print("Nincs adat – alapértelmezett súlyok.")
            return DEFAULT_HYBRID_W

        seasons = sorted(df_all["Season"].dropna().unique().tolist())
        if len(seasons) < MIN_TRAIN_SEASONS + 1:
            print(
                f"Túl kevés szezon ({len(seasons)}) a walk-forward CV-hez "
                f"(min {MIN_TRAIN_SEASONS + 1} kell). Alapértelmezett súlyok."
            )
            return DEFAULT_HYBRID_W

        if verbose:
            print(f"\n{'═'*60}")
            print("  Walk-forward hibrid súly CV")
            print(f"  Szezonok: {seasons[0]} → {seasons[-1]}  ({len(seasons)} db)")
            print(f"{'═'*60}")

        def _collect_predictions(matches_df) -> list[dict]:
            """Összegyűjti a három modell predikcióit; Date < match_date garantált."""
            records = []
            for _, row in matches_df.iterrows():
                h, a   = row["HomeTeam"], row["AwayTeam"]
                date   = str(row["Date"])
                season = str(row.get("Season", self.CURRENT_SEASON))
                target = _RESULT_MAP.get(row["FTR"])
                if target is None:
                    continue
                try:
                    poi = self.poisson.calculate(h, a, season=season, up_to_date=date)
                    xgb = self.xgb.predict(h, a, date=date, poisson_result=poi, season=season)
                    log = self.logistic.predict(h, a, date=date)
                except Exception:
                    continue
                if not (poi and xgb and log):
                    continue

                def _p(d):
                    v = np.array([d["home_win_prob"] / 100, d["draw_prob"] / 100, d["away_win_prob"] / 100])
                    s = v.sum()
                    return v / s if s > 0 else np.array([1/3, 1/3, 1/3])

                records.append({"p_xgb": _p(xgb), "p_log": _p(log), "p_poi": _p(poi), "y": int(target)})
            return records

        def _slsqp(records) -> tuple:
            P_xgb = np.array([r["p_xgb"] for r in records])
            P_log = np.array([r["p_log"] for r in records])
            P_poi = np.array([r["p_poi"] for r in records])
            y     = np.array([r["y"]     for r in records])

            def objective(w):
                blend = w[0] * P_xgb + w[1] * P_log + w[2] * P_poi
                blend = np.clip(blend, 1e-7, 1.0)
                blend /= blend.sum(axis=1, keepdims=True)
                return sk_log_loss(y, blend)

            res = minimize(
                objective, x0=[1/3, 1/3, 1/3], method="SLSQP",
                bounds=[(0.05, 0.70)] * 3,
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0},
                options={"ftol": 1e-9, "maxiter": 500},
            )
            w = np.clip(res.x, 0.05, 0.70)
            w /= w.sum()
            return tuple(round(float(x), 4) for x in w)

        fold_weights: list[tuple] = []
        fold_losses:  list[float] = []

        for test_idx in range(MIN_TRAIN_SEASONS, len(seasons)):
            train_seasons = seasons[:test_idx]
            test_season   = seasons[test_idx]

            df_train = df_all[df_all["Season"].isin(train_seasons)]
            df_test  = df_all[df_all["Season"] == test_season]

            if verbose:
                print(
                    f"\n  Fold {test_idx - MIN_TRAIN_SEASONS + 1}: "
                    f"Train [{train_seasons[0]}..{train_seasons[-1]}] → Test [{test_season}]"
                )

            train_rec = _collect_predictions(df_train)
            if len(train_rec) < MIN_SAMPLES_PER_FOLD:
                if verbose:
                    print(f"    → Kihagyva (training: csak {len(train_rec)} minta)")
                continue

            w_fold   = _slsqp(train_rec)
            test_rec = _collect_predictions(df_test)
            if len(test_rec) < MIN_SAMPLES_PER_FOLD:
                if verbose:
                    print(f"    → Kihagyva (test: csak {len(test_rec)} minta)")
                continue

            P_xgb = np.array([r["p_xgb"] for r in test_rec])
            P_log = np.array([r["p_log"] for r in test_rec])
            P_poi = np.array([r["p_poi"] for r in test_rec])
            y     = np.array([r["y"]     for r in test_rec])
            blend = w_fold[0]*P_xgb + w_fold[1]*P_log + w_fold[2]*P_poi
            blend = np.clip(blend, 1e-7, 1.0)
            blend /= blend.sum(axis=1, keepdims=True)
            test_loss = sk_log_loss(y, blend)

            fold_weights.append(w_fold)
            fold_losses.append(test_loss)

            if verbose:
                print(
                    f"    Súlyok: XGB={w_fold[0]:.3f} / LOG={w_fold[1]:.3f} / POI={w_fold[2]:.3f}"
                    f"  |  Test log loss: {test_loss:.4f}  ({len(test_rec)} meccs)"
                )

        if not fold_weights:
            print("Nincs érvényes fold – alapértelmezett súlyok.")
            return DEFAULT_HYBRID_W

        avg_w = tuple(round(float(np.mean([fw[i] for fw in fold_weights])), 4) for i in range(3))
        s     = sum(avg_w)
        final_w = tuple(round(x / s, 4) for x in avg_w)

        if verbose:
            print(f"\n{'─'*60}")
            print(f"  Fold átlag log loss : {float(np.mean(fold_losses)):.4f}")
            print(f"  Végső súlyok        : XGB={final_w[0]:.3f} / LOG={final_w[1]:.3f} / POI={final_w[2]:.3f}")
            print(f"{'═'*60}\n")

        os.makedirs(os.path.dirname(HYBRID_WEIGHTS_PATH), exist_ok=True)
        joblib.dump(final_w, HYBRID_WEIGHTS_PATH)
        self._hybrid_w = final_w
        return final_w

    def full_refresh(self) -> None:
        """
        Adatfrissítés utáni teljes állapot-reset.
        Sorrendben: Elo újraépítés → Poisson cache törlés → RookieHandler cache törlés.
        Ezt kell hívni minden db.update_data() után, mielőtt az ML-modellek újratanulnak.
        """
        self.elo.rebuild()
        self.poisson.clear_cache()
        self.rookie._promoted_cache.clear()

    def get_prediction(
        self, home_team: str, away_team: str,
        algorithm: str = "Poisson (Matematikai)", mode: str = "avg_goals", prediction_date: str = None,
    ) -> dict | None:
        """
        Előrejelzés készítése egy meccsre. Jövőbeli dátumnál a mai statisztikákat használja.
        Visszatér: dict a valószínűségekkel és fogadási piacokkal, vagy None.
        """
        today       = datetime.datetime.now().strftime("%Y-%m-%d")
        target_date = prediction_date or today
        # A szezon meghatározása egyszer, a belépéskor – elkerüli az augusztus körüli race conditiont
        current_season = self.CURRENT_SEASON
        stats_date  = target_date if target_date <= today else today

        h_rook      = self.rookie.is_rookie(home_team, current_season)
        a_rook      = self.rookie.is_rookie(away_team, current_season)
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
                    raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                    if raw is None:
                        # Fallback: Poisson + Elo-korrekció keveréke (nem vakon Poisson)
                        elo_diff  = elo_h - elo_a
                        elo_shift = elo_diff / 400 * 15
                        h_p = max(5.0, poisson_res.get("home_win_prob", 33.3) + elo_shift)
                        a_p = max(5.0, poisson_res.get("away_win_prob", 33.3) - elo_shift)
                        d_p = max(5.0, poisson_res.get("draw_prob",     33.3))
                        t   = h_p + d_p + a_p
                        raw = {
                            "home_win_prob": round(h_p / t * 100, 2),
                            "draw_prob":     round(d_p / t * 100, 2),
                            "away_win_prob": round(a_p / t * 100, 2),
                        }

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
                    log_raw = self.logistic.predict(home_team, away_team, date=stats_date, elo_info=elo_info)
                    if not xgb_raw: xgb_raw = poisson_res
                    if not log_raw: log_raw  = poisson_res

                    # Empirikusan optimalizált súlyok (SLSQP, holdout log loss alapján).
                    # Betöltve __init__-ben; frissítés: optimize_hybrid_weights() → train_all.py végén.
                    w_xgb, w_log, w_poi = self._hybrid_w
                    h_p = w_xgb * xgb_raw.get("home_win_prob", 33.3) + w_log * log_raw.get("home_win_prob", 33.3) + w_poi * poisson_res.get("home_win_prob", 33.3)
                    d_p = w_xgb * xgb_raw.get("draw_prob",     33.3) + w_log * log_raw.get("draw_prob",     33.3) + w_poi * poisson_res.get("draw_prob",     33.3)
                    a_p = w_xgb * xgb_raw.get("away_win_prob", 33.3) + w_log * log_raw.get("away_win_prob", 33.3) + w_poi * poisson_res.get("away_win_prob", 33.3)

                    total = h_p + d_p + a_p
                    scale = 100.0 / total if total > 0 else 1.0
                    raw = {
                        "home_win_prob": round(h_p * scale, 2),
                        "draw_prob":     round(d_p * scale, 2),
                        "away_win_prob": round(a_p * scale, 2),
                        "home_exp":      poisson_res.get("home_exp", 1.2),
                        "away_exp":      poisson_res.get("away_exp", 1.2),
                    }
                    # ELTÁVOLÍTVA: mechanikus Draw Override (poi_max ≤ 36.5 szabály)
                    # Kiváltja: draw_tendency feature az XGB és Logisztikus modellekben.
                    # A modell maga tanulja meg, mikor érdemes döntetlent jósolni –
                    # nem egy érzékeny küszöbszabály dönti el.

                res = self._format_ml_result(raw, poisson_res)

            except RuntimeError as e:
                # RuntimeError = modell nincs betanítva. NEM fallback-elünk Poissonra,
                # mert a UI XGBoost/Hibrid névvel jelenítené meg a Poisson-eredményt.
                logging.error(
                    "ML predict végzetes hiba (%s) – modell betanítása szükséges: %s",
                    algorithm, e,
                )
                return None

            except Exception as e:
                logging.warning("ML predict hiba (%s): %s → Poisson fallback", algorithm, e)
                res = poisson_res

            if res is None:
                res = poisson_res

        if res:
            base_h_exp = poisson_res.get("home_exp", 1.2) if poisson_res else 1.2
            base_a_exp = poisson_res.get("away_exp", 1.2) if poisson_res else 1.2
            total_exp  = base_h_exp + base_a_exp

            if algorithm != "Poisson (Matematikai)":
                h_prob   = res.get("home_win_prob", 33.3)
                a_prob   = res.get("away_win_prob", 33.3)
                prob_sum = h_prob + a_prob
                if prob_sum > 0:
                    home_exp = total_exp * (h_prob / prob_sum)
                    away_exp = total_exp * (a_prob / prob_sum)
                else:
                    home_exp, away_exp = base_h_exp, base_a_exp
            else:
                home_exp, away_exp = base_h_exp, base_a_exp

            res["home_exp"] = max(0.1, round(home_exp, 2))
            res["away_exp"] = max(0.1, round(away_exp, 2))

            if home_exp >= 0 and away_exp >= 0:
                res["extended"] = build_extended_markets(
                    res["home_exp"], res["away_exp"],
                    db=self.db, home_team=home_team, away_team=away_team, date=stats_date,
                )

        return res

    def _calc_poisson(self, home_team, away_team, h_rook, a_rook, stats_date, current_season=None) -> dict | None:
        """Poisson-predikció. Feljutó esetén baseline értékeket kever a hiányzó PL-előzmény helyett."""
        if current_season is None:
            current_season = self.CURRENT_SEASON

        if not h_rook and not a_rook:
            res = self.poisson.calculate(home_team, away_team, season=current_season, up_to_date=stats_date)
            if res is None:
                scored, conceded = self.rookie.get_relegated_baseline(current_season)
                res = self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, conceded)
            return res

        scored, conceded = self.rookie.get_promoted_baseline(current_season)

        if h_rook and a_rook:
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, scored)

        if h_rook:
            a_att, _ = self.poisson._get_weighted_stats(away_team, False, current_season, stats_date)
            l_avg_h, l_avg_a = self.poisson._get_league_means(current_season, stats_date)
            l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
            lambda_away = max(min((a_att / l_avg_a) * (conceded / l_avg_h) * l_avg_a, 6.0), 0.1)
            return self.poisson.calculate_with_prior(home_team, away_team, scored * self.HOME_ADVANTAGE, lambda_away)

        h_att, _ = self.poisson._get_weighted_stats(home_team, True, current_season, stats_date)
        l_avg_h, l_avg_a = self.poisson._get_league_means(current_season, stats_date)
        l_avg_h, l_avg_a = max(l_avg_h, 0.1), max(l_avg_a, 0.1)
        lambda_home = max(min((h_att / l_avg_h) * (conceded / l_avg_a) * l_avg_h * self.HOME_ADVANTAGE, 6.0), 0.1)
        return self.poisson.calculate_with_prior(home_team, away_team, lambda_home, scored)

    def _format_ml_result(self, raw: dict, poisson_res: dict = None) -> dict | None:
        """ML-modell nyers kimenetét egységes formátumba hozza; a lambdákat mindig Poissonból veszi."""
        if not raw:
            return None
        home_exp = (poisson_res or {}).get("home_exp", raw.get("home_exp", 1.2))
        away_exp = (poisson_res or {}).get("away_exp", raw.get("away_exp", 1.2))
        return {
            "home_exp":      home_exp,
            "away_exp":      away_exp,
            "home_win_prob": raw.get("home_win_prob", 33.3),
            "draw_prob":     raw.get("draw_prob",     33.3),
            "away_win_prob": raw.get("away_win_prob", 33.3),
            "matrix":        None,
        }