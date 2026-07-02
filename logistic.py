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
    def __init__(self, db):
        self.db = db
        self.elo_mgr = EloManager(db)
        self.poisson = PoissonModel(db) # Szükséges az xPts-hez
        self.scaler = StandardScaler()
        self.model = LogisticRegression(C=0.1, solver='lbfgs', max_iter=1000)
        
        # Mentési útvonalak beállítása
        self.model_dir = "models/saved"
        self.model_path = os.path.join(self.model_dir, "logistic_model.pkl")
        self.scaler_path = os.path.join(self.model_dir, "logistic_scaler.pkl")
        
        # --- 🚀 FIX: INDÍTÁSKOR CSAK BETÖLTÜNK, NEM TANÍTUNK ---
        print("Modellek betöltése és felkészítése...")
        self.load()
        # ──────────────────────────────────────────────────────

    def train(self):
        print("Tanító adatok generálása (Elo-val és xPts-el)...")
        # Az Elo történelmet le kell gyártani a tanítás előtt!
        self.elo_mgr.build_history()
        X, y = self.prepare_dataset()
        
        if len(X) > 10:
            X_scaled = self.scaler.fit_transform(X)
            self.model.fit(X_scaled, y)
            print(f"✅ Tanítás kész. Minták: {len(X)}")
            
            # --- 💾 MENTÉS A MEREVLEMEZRE ---
            os.makedirs(self.model_dir, exist_ok=True)
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            print("💾 Logisztikus Regresszió modell és scaler elmentve!")
            # ────────────────────────────────
        else:
            print("❌ Hiba: Túl kevés adat!")

    def load(self):
        """Csendben betölt, ha nincs fájl, nem ír ki semmit és nem szemetel."""
        if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
        else:
            # Kitöröltük a sárga figyelmeztetést és a printet!
            self.model = None
            self.scaler = None

    def predict(self, home_team, away_team, date=None, elo_info=None):
        """
        A 'date' paramétert most már belevesszük a fejlécbe, 
        hogy a predictor.py át tudja adni!
        """
        from datetime import datetime as _dt
        today = _dt.now().strftime('%Y-%m-%d')
        # Ha a meccs dátuma a jövőben van, a statisztikákat a mai napig számítjuk
        target_date = date if date and date <= today else today

        h_stats = self.get_team_rolling_stats(home_team, target_date)
        a_stats = self.get_team_rolling_stats(away_team, target_date)

        if not h_stats or not a_stats:
            return None
        
        # --- FEATURE-ÖK KISZÁMÍTÁSA (PONTOS SORRENDBEN) ---
        att_def_diff_h = h_stats['xg_gen'] - a_stats['xg_con']
        att_def_diff_a = a_stats['xg_gen'] - h_stats['xg_con']
        form_diff = h_stats['points'] - a_stats['points']
        xg_diff = h_stats['xg_gen'] - a_stats['xg_gen']
        def_form_diff = h_stats['goals_conceded'] - a_stats['goals_conceded']
        
        # Lövéshatékonyság (nullával osztás elleni védelemmel)
        h_acc = h_stats['shots_on_target'] / (h_stats['shots'] + 0.1)
        a_acc = a_stats['shots_on_target'] / (a_stats['shots'] + 0.1)
        acc_diff = h_acc - a_acc

        # Poisson alapú várható pontok
        p_res = self.poisson.calculate(home_team, away_team)
        h_xpts = (p_res['home_win_prob']/100 * 3) + (p_res['draw_prob']/100 * 1)
        a_xpts = (p_res['away_win_prob']/100 * 3) + (p_res['draw_prob']/100 * 1)
        xpts_diff = h_xpts - a_xpts

        # Elo különbség
        elo_diff = elo_info['h'] - elo_info['a'] if elo_info else 0

        # --- X_INPUT ÖSSZEÁLLÍTÁSA ---
        X_input = np.array([[
            att_def_diff_h, att_def_diff_a, form_diff, 
            xg_diff, def_form_diff, acc_diff, 
            xpts_diff, elo_diff
        ]])

        # Skálázás (a tanításkor megtanult átlagok alapján)
        X_scaled = self.scaler.transform(X_input)
        
        probs = self.model.predict_proba(X_scaled)[0]
        
        # res_map: {'H': 0, 'D': 1, 'A': 2}
        return {
            'home_win_prob': round(probs[0] * 100, 2),
            'draw_prob': round(probs[1] * 100, 2),
            'away_win_prob': round(probs[2] * 100, 2)
        }
        
    def get_team_rolling_stats(self, team, date, n_games=5):
        """
        Kiszámolja egy csapat statisztikáit. 
        Ha nincs meg az n_games (5), akkor annyiból számol, amennyi van.
        """
        safe_team = team.replace("'", "''")
        
        # Lekérjük a legutóbbi MAX n_games meccset
        query = f"""
            SELECT * FROM matches 
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}') 
            AND Date < '{date}' 
            ORDER BY Date DESC LIMIT {n_games}
        """
        df = self.db.con.execute(query).df()
        
        # CSAK AKKOR állunk meg, ha egyetlen korábbi meccs sincs (szezon legelső meccse)
        if len(df) == 0: 
            return None 

        actual_count = len(df) # Ez lesz 1, 2, 3, 4 vagy 5

        stats = {
            'points': 0, 'xg_gen': 0, 'xg_con': 0, 
            'shots': 0, 'shots_on_target': 0, 'goals_conceded': 0
        }

        for _, row in df.iterrows():
            is_home = row['HomeTeam'] == team
            # Pontszámítás
            if row['FTR'] == 'D': stats['points'] += 1
            elif (is_home and row['FTR'] == 'H') or (not is_home and row['FTR'] == 'A'):
                stats['points'] += 3
            
            # Statisztikák (xG, Gól, Lövés)
            if is_home:
                stats['xg_gen'] += row['HxG'] if pd.notnull(row['HxG']) else row['FTHG']
                stats['xg_con'] += row['AxG'] if pd.notnull(row['AxG']) else row['FTAG']
                stats['shots'] += row['HS']
                stats['shots_on_target'] += row['HST']
                stats['goals_conceded'] += row['FTAG']
            else:
                stats['xg_gen'] += row['AxG'] if pd.notnull(row['AxG']) else row['FTAG']
                stats['xg_con'] += row['HxG'] if pd.notnull(row['HxG']) else row['FTHG']
                stats['shots'] += row['AS_'] # Ügyelj rá, hogy a DB-ben AS vagy AS_ a neve!
                stats['shots_on_target'] += row['AST']
                stats['goals_conceded'] += row['FTHG']

        # Átlagolás az AKTUÁLIS meccsszámmal (lehet 5-nél kevesebb is!)
        for key in stats: 
            stats[key] /= actual_count
            
        return stats

    def prepare_dataset(self, seasons=['2023/2024', '2024/2025']):
        all_matches_query = f"SELECT * FROM matches WHERE Season IN ({','.join([f"'{s}'" for s in seasons])})"
        df_matches = self.db.con.execute(all_matches_query).df()
        self.elo_mgr.build_history() # Biztos, ami biztos, újraépítjük a történelmet, hogy a legfrissebb adatok is benne legyenek
        features = []
        targets = []

        print("Tanító adatok generálása (Elo-val és xPts-el)...")
        for _, match in df_matches.iterrows():
            h_team = match['HomeTeam']
            a_team = match['AwayTeam']
            date = match['Date']

            # Statisztikák és Elo lekérése az adott meccs előtti időpontra
            h_stats = self.get_team_rolling_stats(h_team, date, 5)
            a_stats = self.get_team_rolling_stats(a_team, date, 5)
            
            # ELŐSZÖR ki kell számolnunk az Elo-kat az adott napra!
            self.elo_mgr.get_rating(h_team, date)
            elo_h = self.elo_mgr.get_rating(h_team)
            elo_a = self.elo_mgr.get_rating(a_team)

            if h_stats and a_stats:
                try:
                    # 1. Alap statisztikai különbségek
                    att_def_diff_h = h_stats['xg_gen'] - a_stats['xg_con']
                    att_def_diff_a = a_stats['xg_gen'] - h_stats['xg_con']
                    form_diff = h_stats['points'] - a_stats['points']
                    xg_diff = h_stats['xg_gen'] - a_stats['xg_gen']
                    def_form_diff = h_stats['goals_conceded'] - a_stats['goals_conceded']
                    
                    # 2. Elo különbség (H - A)
                    elo_diff = elo_h - elo_a
                    
                    # 3. Lövéshatékonyság különbség
                    h_acc = h_stats['shots_on_target'] / h_stats['shots'] if h_stats['shots'] > 0 else 0
                    a_acc = a_stats['shots_on_target'] / a_stats['shots'] if a_stats['shots'] > 0 else 0
                    acc_diff = h_acc - a_acc

                    # 4. Poisson alapú várható pontok (xPts)
                    p_res = self.poisson.calculate(h_team, a_team, up_to_date=date)
                    h_xpts = (p_res['home_win_prob']/100 * 3) + (p_res['draw_prob']/100 * 1)
                    a_xpts = (p_res['away_win_prob']/100 * 3) + (p_res['draw_prob']/100 * 1)
                    xpts_diff = h_xpts - a_xpts

                    # Összesen 8 feature!
                    row = [
                        att_def_diff_h, att_def_diff_a, form_diff, 
                        xg_diff, def_form_diff, acc_diff, 
                        xpts_diff, elo_diff
                    ]
                    
                    if np.all(np.isfinite(row)):
                        features.append(row)
                        res_map = {'H': 0, 'D': 1, 'A': 2}
                        targets.append(res_map[match['FTR']])
                except:
                    continue 

        return np.array(features), np.array(targets)