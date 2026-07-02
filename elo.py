import pandas as pd

class EloManager:
    def __init__(self, db, k_factor=20):
        self.db = db
        self.k_factor = k_factor
        self.ratings = {} # Aktuális pontszámok
        self.history = {} # Itt tároljuk: { 'dátum_csapat': pontszám }

    def build_history(self):
        """EGYSZER fut le, és kiszámolja a teljes történelmet lineárisan."""
        query = "SELECT HomeTeam, AwayTeam, FTR, Date FROM matches ORDER BY Date ASC"
        df = self.db.con.execute(query).df()
        
        current_ratings = {}
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        for t in teams: current_ratings[t] = 1500.0

        for _, row in df.iterrows():
            h, a, date = row['HomeTeam'], row['AwayTeam'], row['Date']
            
            # Elmentjük a meccs ELŐTTI pontszámokat a történelembe
            self.history[f"{date}_{h}"] = current_ratings[h]
            self.history[f"{date}_{a}"] = current_ratings[a]
            
            # Elo frissítése (a szokásos matek)
            r_h, r_a = current_ratings[h], current_ratings[a]
            e_h = 1 / (1 + 10 ** ((r_a - r_h) / 400))
            s_h = 1.0 if row['FTR'] == 'H' else (0.5 if row['FTR'] == 'D' else 0.0)
            
            diff = self.k_factor * (s_h - e_h)
            current_ratings[h] += diff
            current_ratings[a] -= diff
        
        self.ratings = current_ratings # A legfrissebb állás

    def get_rating(self, team, date=None):
        if date:
            # Megkeressük a történelemben az adott napi pontot
            return self.history.get(f"{date}_{team}", 1500.0)
        return self.ratings.get(team, 1500.0)