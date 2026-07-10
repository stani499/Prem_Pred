import pandas as pd
import numpy as np
import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from models.poisson import PoissonModel
from models.elo import EloManager
from datetime import datetime


class LogisticModel:
    N_GAMES = 5  # Rolling ablak mérete

    def __init__(self, db):
        self.db      = db
        # FIX: shared EloManager – a build_history() guard miatt nem fut le kétszer,
        # de ha a predictor.py már felépítette, itt is kész lesz.
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db)
        self.scaler  = StandardScaler()
        self.model   = LogisticRegression(C=0.1, solver='lbfgs', max_iter=1000)

        self.model_dir   = "models/saved"
        self.model_path  = os.path.join(self.model_dir, "logistic_model.pkl")
        self.scaler_path = os.path.join(self.model_dir, "logistic_scaler.pkl")

        print("Logisztikus Regresszió: modellek betöltése...")
        self.load()

    # ──────────────────────────────────────────────────────────────
    #  Betöltés / mentés
    # ──────────────────────────────────────────────────────────────
    def load(self):
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.model  = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            print("✅ Logisztikus modell betöltve.")
        else:
            self.model  = None
            self.scaler = None

    def save(self):
        os.makedirs(self.model_dir, exist_ok=True)
        joblib.dump(self.model,  self.model_path)
        joblib.dump(self.scaler, self.scaler_path)
        print("💾 Logisztikus modell és scaler elmentve.")

    # ──────────────────────────────────────────────────────────────
    #  Tanítás
    # ──────────────────────────────────────────────────────────────
    def train(self):
        print("Tanító adatok generálása (Elo-val és xPts-el)...")
        # FIX: build_history() guard-dal védett, biztonságos többször hívni
        self.elo_mgr.build_history()
        X, y = self.prepare_dataset()

        if len(X) > 10:
            self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
            self.model = LogisticRegression(C=0.1, solver='lbfgs', max_iter=1000)
            self.model.fit(X_scaled, y)
            print(f"✅ Tanítás kész. Minták: {len(X)}")
            self.save()
        else:
            print("❌ Hiba: Túl kevés adat!")

    # ──────────────────────────────────────────────────────────────
    #  Predikció
    # ──────────────────────────────────────────────────────────────
    def predict(self, home_team, away_team, date=None, elo_info=None):
        if self.model is None or self.scaler is None:
            return None

        today = datetime.now().strftime('%Y-%m-%d')
        target_date = date if date and date <= today else today

        h_stats = self.get_team_rolling_stats(home_team, target_date)
        a_stats = self.get_team_rolling_stats(away_team, target_date)

        # ---------------- ÚJ BIZTONSÁGI FALLBACK RÉSZ ----------------
        # Ha a szezon elején vagyunk (nincs még statisztika), egy átlagos 
        # PL-csapat alapértékeit adjuk a modellnek, hogy tudjon az Elo-val számolni.
        fallback = {
            'points': 1.0, 'xg_gen': 1.2, 'xg_con': 1.2,
            'shots': 10, 'shots_on_target': 3, 'goals_conceded': 1.2
        }
        if not h_stats:
            h_stats = fallback.copy()
        if not a_stats:
            a_stats = fallback.copy()
        # -------------------------------------------------------------

        row = self._build_feature_row(home_team, away_team, target_date, h_stats, a_stats, elo_info)
        if row is None:
            return None

        X_input = np.array([row])
        try:
            from sklearn.utils.validation import check_is_fitted
            check_is_fitted(self.scaler)
        except Exception:
            return None

        X_scaled = self.scaler.transform(X_input)
        probs    = self.model.predict_proba(X_scaled)[0]

        # res_map: {'H': 0, 'D': 1, 'A': 2}
        return {
            'home_win_prob': round(probs[0] * 100, 2),
            'draw_prob':     round(probs[1] * 100, 2),
            'away_win_prob': round(probs[2] * 100, 2),
        }
    # ──────────────────────────────────────────────────────────────
    #  Feature-sor összeállítása (egységes a prepare_dataset-tel)
    # ──────────────────────────────────────────────────────────────
    def _build_feature_row(self, home_team, away_team, date, h_stats, a_stats, elo_info=None):
        try:
            att_def_diff_h = h_stats['xg_gen']        - a_stats['xg_con']
            att_def_diff_a = a_stats['xg_gen']        - h_stats['xg_con']
            form_diff      = h_stats['points']         - a_stats['points']
            xg_diff        = h_stats['xg_gen']         - a_stats['xg_gen']
            def_form_diff  = h_stats['goals_conceded'] - a_stats['goals_conceded']

            h_acc  = h_stats['shots_on_target'] / (h_stats['shots'] + 0.1)
            a_acc  = a_stats['shots_on_target'] / (a_stats['shots'] + 0.1)
            acc_diff = h_acc - a_acc

            p_res  = self.poisson.calculate(home_team, away_team)
            if p_res:
                h_xpts = (p_res['home_win_prob'] / 100 * 3) + (p_res['draw_prob'] / 100 * 1)
                a_xpts = (p_res['away_win_prob'] / 100 * 3) + (p_res['draw_prob'] / 100 * 1)
            else:
                h_xpts, a_xpts = 1.0, 1.0
            xpts_diff = h_xpts - a_xpts

            if elo_info:
                elo_diff = elo_info['h'] - elo_info['a']
            else:
                # FIX: build_history() guard miatt biztonságos hívni
                elo_diff = (
                    self.elo_mgr.get_rating(home_team, date)
                    - self.elo_mgr.get_rating(away_team, date)
                )

            row = [
                att_def_diff_h, att_def_diff_a, form_diff,
                xg_diff, def_form_diff, acc_diff,
                xpts_diff, elo_diff,
            ]

            if not np.all(np.isfinite(row)):
                return None
            return row

        except Exception as e:
            print(f"⚠️ _build_feature_row hiba: {e}")
            return None

    # ──────────────────────────────────────────────────────────────
    #  Rolling statisztikák
    #  FIX: egységes implementáció az XGBoost verzióval – minden meccset
    #  figyelembe vesz (nem csak hazai/vendég), max N_GAMES darabot.
    # ──────────────────────────────────────────────────────────────
    def get_team_rolling_stats(self, team, date, n_games=None):
        n = n_games or self.N_GAMES
        safe = team.replace("'", "''")
        query = f"""
            SELECT * FROM matches
            WHERE (HomeTeam = '{safe}' OR AwayTeam = '{safe}')
              AND Date < '{date}'
            ORDER BY Date DESC LIMIT {n}
        """
        df = self.db.con.execute(query).df()

        if len(df) == 0:
            return None

        stats = {
            'points': 0, 'xg_gen': 0, 'xg_con': 0,
            'shots': 0, 'shots_on_target': 0, 'goals_conceded': 0
        }

        for _, row in df.iterrows():
            is_home = row['HomeTeam'] == team
            if row['FTR'] == 'D':
                stats['points'] += 1
            elif (is_home and row['FTR'] == 'H') or (not is_home and row['FTR'] == 'A'):
                stats['points'] += 3

            if is_home:
                stats['xg_gen']         += row['HxG'] if pd.notnull(row['HxG']) else row['FTHG']
                stats['xg_con']         += row['AxG'] if pd.notnull(row['AxG']) else row['FTAG']
                stats['shots']          += row.get('HS',  0) or 0
                stats['shots_on_target'] += row.get('HST', 0) or 0
                stats['goals_conceded'] += row['FTAG']
            else:
                stats['xg_gen']         += row['AxG'] if pd.notnull(row['AxG']) else row['FTAG']
                stats['xg_con']         += row['HxG'] if pd.notnull(row['HxG']) else row['FTHG']
                stats['shots']          += row.get('AS_', 0) or 0
                stats['shots_on_target'] += row.get('AST', 0) or 0
                stats['goals_conceded'] += row['FTHG']

        n_actual = len(df)
        for key in stats:
            stats[key] /= n_actual

        return stats

    # ──────────────────────────────────────────────────────────────
    #  Tanítóhalmaz előkészítése
    # ──────────────────────────────────────────────────────────────
    def prepare_dataset(self, seasons=None):
        if seasons is None:
            try:
                all_seasons = self.db.con.execute(
                    "SELECT DISTINCT Season FROM matches ORDER BY Season ASC"
                ).df()["Season"].tolist()
                
                # JAVÍTÁS: Itt biztosan kivettük a levágást!
                seasons = tuple(all_seasons)
                
                print(f"📅 Tanítási szezonok (auto): {seasons}")
            except Exception as e:
                print(f"⚠️ Szezon-lekérdezés hiba: {e}")
                seasons = ('2023/2024', '2024/2025')

        seasons_str = ','.join([f"'{s}'" for s in seasons])
        df_matches  = self.db.con.execute(
            f"SELECT * FROM matches WHERE Season IN ({seasons_str}) ORDER BY Date ASC"
        ).df()

        features, targets = [], []

        for _, match in df_matches.iterrows():
            h_team = match['HomeTeam']
            a_team = match['AwayTeam']
            date   = str(match['Date'])

            h_stats = self.get_team_rolling_stats(h_team, date)
            a_stats = self.get_team_rolling_stats(a_team, date)

            if not h_stats or not a_stats:
                continue

            # FIX: get_rating() most már build_history() nélkül is helyes értéket ad
            elo_info = {
                'h': self.elo_mgr.get_rating(h_team, date),
                'a': self.elo_mgr.get_rating(a_team, date),
            }

            row = self._build_feature_row(h_team, a_team, date, h_stats, a_stats, elo_info)
            if row is not None:
                features.append(row)
                targets.append({'H': 0, 'D': 1, 'A': 2}[match['FTR']])

        return np.array(features), np.array(targets)