import pandas as pd


class EloManager:
    def __init__(self, db, k_factor=20):
        self.db = db
        self.k_factor = k_factor
        self.ratings = {}   # Legfrissebb pontszámok
        self.history = {}   # { 'dátum_csapat': pontszám }
        self._built = False # Guard: ne fusson le kétszer

    def build_history(self):
        """
        Teljes Elo-történelmet épít fel az adatbázisból.
        Guard-dal védett: többszöri hívás esetén csak egyszer fut le ténylegesen.
        """
        if self._built:
            return
        self._built = True

        query = "SELECT HomeTeam, AwayTeam, FTR, Date FROM matches ORDER BY Date ASC"
        df = self.db.con.execute(query).df()

        if df.empty:
            print("⚠️ EloManager: üres matches tábla, history nem épül fel.")
            return

        current_ratings = {}
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        for t in teams:
            current_ratings[t] = 1500.0

        for _, row in df.iterrows():
            h, a, date = row['HomeTeam'], row['AwayTeam'], row['Date']

            # Meccs ELŐTTI pontszámokat mentjük a history-ba
            self.history[f"{date}_{h}"] = current_ratings.get(h, 1500.0)
            self.history[f"{date}_{a}"] = current_ratings.get(a, 1500.0)

            r_h = current_ratings.get(h, 1500.0)
            r_a = current_ratings.get(a, 1500.0)
            e_h = 1 / (1 + 10 ** ((r_a - r_h) / 400))
            s_h = 1.0 if row['FTR'] == 'H' else (0.5 if row['FTR'] == 'D' else 0.0)

            diff = self.k_factor * (s_h - e_h)
            current_ratings[h] = r_h + diff
            current_ratings[a] = r_a - diff

        self.ratings = current_ratings
        print(f"✅ Elo-történelem felépítve ({len(df)} meccs, {len(current_ratings)} csapat).")

    def get_rating(self, team, date=None):
        """
        Visszaadja a csapat Elo-pontszámát.
        Ha date meg van adva, a history-ból olvassa (meccs előtti érték).
        Ha nincs date, a legfrissebb ratinget adja vissza.
        Mindkét esetben 1500.0 az alapértelmezett ismeretlen csapatnál.
        """
        if not self._built:
            self.build_history()

        if date:
            return self.history.get(f"{date}_{team}", 1500.0)
        return self.ratings.get(team, 1500.0)

    def rebuild(self):
        """Kényszer-újraépítés (pl. adatfrissítés után)."""
        self._built = False
        self.ratings = {}
        self.history = {}
        self.build_history()