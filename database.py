import duckdb
import pandas as pd
import os
from understatapi import UnderstatClient

class DataLayer:
    def __init__(self, db_file='premier_league.db'):
        """Az adatkezelési réteg inicializálása"""
        self.con = duckdb.connect(db_file)
        self.create_tables()

    def create_tables(self):
        """Minden szükséges tábla létrehozása"""
        # 1. matches: Alap adatok
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                Season TEXT, Date DATE, HomeTeam TEXT, AwayTeam TEXT,
                FTHG INTEGER, FTAG INTEGER, FTR TEXT,
                HS INTEGER, AS_ INTEGER, HST INTEGER, AST INTEGER,
                HxG REAL, AxG REAL
            )
        """)

        # 2. league_standings: Tabella gyorsítótár
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS league_standings (
                team_name TEXT PRIMARY KEY,
                played INTEGER, points INTEGER,
                won INTEGER, draw INTEGER, lost INTEGER,
                gf INTEGER, ga INTEGER,
                avg_goals REAL, avg_5 REAL, avg_10 REAL
            )
        """)

    def update_data(self):
        """ETL folyamat: Adatok betöltése"""
        all_data = []
        cols = ['Season', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HS', 'AS', 'HST', 'AST']
        
        # Helyi fájlok
        local_files = {'2023/2024': 'data/23-24.csv', '2024/2025': 'data/24-25.csv'}
        for s_name, path in local_files.items():
            if os.path.exists(path):
                df = pd.read_csv(path).copy()
                df['Season'] = s_name
                df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
                all_data.append(df[cols].rename(columns={'AS': 'AS_'}))

        # Online adatok
        try:
            url = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
            df_curr = pd.read_csv(url).copy()
            df_curr['Season'] = '2025/2026'
            df_curr['Date'] = pd.to_datetime(df_curr['Date'], dayfirst=True)
            all_data.append(df_curr[cols].rename(columns={'AS': 'AS_'}))
        except Exception as e:
            print(f"Online hiba: {e}")

        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)
            final_df['HxG'] = None  # Létrehozunk egy üres oszlopot
            final_df['AxG'] = None  # Létrehozunk egy üres oszlopot
            self.con.execute("DELETE FROM matches")
            self.con.append('matches', final_df)
            print(f"Adatbázis frissítve: {len(final_df)} mérkőzés.")

    def update_league_standings(self, season='2025/2026', up_to_date=None):
        """Kiszámolja a tabellát egy adott időpontig szűrve."""
        query = f"SELECT * FROM matches WHERE Season = '{season}'"
        
        if up_to_date:
            query += f" AND Date <= '{up_to_date}'"
            print(f"--- Szűrés: Csak a {up_to_date} előtti meccsek ---")
        
        # Itt hajtjuk végre a lekérdezést (csak egyszer!)
        df = self.con.execute(query).df()
        
        if df.empty:
            print(f"Nincs adat a szűrésnek megfelelően!")
            return

        df['HomeTeam'] = df['HomeTeam'].str.strip()
        df['AwayTeam'] = df['AwayTeam'].str.strip()
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        
        standings_data = []
        for team in teams:
            team_matches = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].sort_values('Date', ascending=False)
            played = len(team_matches)

            won, draw, lost, points = 0, 0, 0, 0
            for _, row in team_matches.iterrows():
                if row['HomeTeam'] == team:
                    if row['FTR'] == 'H': won += 1; points += 3
                    elif row['FTR'] == 'D': draw += 1; points += 1
                    else: lost += 1
                else:
                    if row['FTR'] == 'A': won += 1; points += 3
                    elif row['FTR'] == 'D': draw += 1; points += 1
                    else: lost += 1

            gf = team_matches.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).sum()
            ga = team_matches.apply(lambda x: x['FTAG'] if x['HomeTeam'] == team else x['FTHG'], axis=1).sum()
            
            avg_goals = gf / played if played > 0 else 0
            
            # Formák (utolsó 5 és 10 meccs)
            last_5 = team_matches.head(5)
            avg_5 = last_5.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).mean() if not last_5.empty else 0
            
            last_10 = team_matches.head(10)
            avg_10 = last_10.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).mean() if not last_10.empty else 0

            standings_data.append({
                'team_name': team, 'played': int(played), 'points': int(points),
                'won': int(won), 'draw': int(draw), 'lost': int(lost),
                'gf': int(gf), 'ga': int(ga),
                'avg_goals': round(float(avg_goals), 2),
                'avg_5': round(float(avg_5), 2),
                'avg_10': round(float(avg_10), 2)
            })

        new_standings_df = pd.DataFrame(standings_data).drop_duplicates(subset=['team_name'])
        new_standings_df = new_standings_df.sort_values(by='points', ascending=False)

        # Mentés DuckDB-be
        self.con.execute("DELETE FROM league_standings")
        self.con.register('tmp_standings', new_standings_df)
        self.con.execute("INSERT INTO league_standings SELECT * FROM tmp_standings")
        self.con.unregister('tmp_standings')
        print(f"Tabella sikeresen frissítve a megadott időpontig!")

    def get_weighted_strengths(self):
        """Csapat erősségek kiszámítása a modellhez"""
        weights = {'2025/2026': 0.6, '2024/2025': 0.25, '2023/2024': 0.15}
        season_dfs = []
        for season, weight in weights.items():
            avg_res = self.con.execute(f"SELECT AVG(FTHG), AVG(FTAG) FROM matches WHERE Season='{season}'").fetchone()
            if not avg_res or not avg_res[0]: continue
            
            avg_h, avg_a = avg_res[0], avg_res[1]
            df_s = self.con.execute(f"""
                SELECT 
                    h.HomeTeam as Team,
                    (AVG(h.FTHG) / {avg_h}) * {weight} as w_att_h,
                    (AVG(h.FTAG) / {avg_a}) * {weight} as w_def_h,
                    (AVG(a.FTAG) / {avg_a}) * {weight} as w_att_a,
                    (AVG(a.FTHG) / {avg_h}) * {weight} as w_def_a
                FROM matches h
                JOIN (SELECT DISTINCT AwayTeam, Season, FTAG, FTHG FROM matches) a 
                ON h.HomeTeam = a.AwayTeam AND h.Season = a.Season
                WHERE h.Season = '{season}'
                GROUP BY h.HomeTeam
            """).df()
            season_dfs.append(df_s)
        return pd.concat(season_dfs).groupby('Team').sum().reset_index() if season_dfs else pd.DataFrame()
    
    def update_all_xg(self):
        """Lekéri az xG adatokat és összefűzi a meglévő meccsekkel"""
        understat = UnderstatClient()
        seasons = ["2023", "2024", "2025"]
        all_xg_data = []

        for year in seasons:
            try:
                matches_raw = understat.league(league="EPL").get_match_data(season=year)
                df_temp = pd.DataFrame(matches_raw)
                df_temp = df_temp[df_temp['isResult'] == True] # Csak a lejátszott meccsek
                
                df_year = pd.DataFrame()
                df_year['Date_US'] = pd.to_datetime(df_temp['datetime']).dt.date
                df_year['HomeTeam_Mapped'] = df_temp['h'].apply(lambda x: x['title'])
                df_year['HxG'] = df_temp['xG'].apply(lambda x: float(x['h']))
                df_year['AxG'] = df_temp['xG'].apply(lambda x: float(x['a']))
                
                all_xg_data.append(df_year)
            except Exception as e:
                print(f"Hiba a {year} szezon letöltésekor: {e}")

        if not all_xg_data: return

        df_total_xg = pd.concat(all_xg_data, ignore_index=True)

        # Név-leképező szótár (Mapping)
        team_mapping = {
            'Manchester City': 'Man City',
            'Manchester United': 'Man United',
            'Newcastle United': 'Newcastle',
            'Nottingham Forest': "Nott'm Forest",
            'Wolverhampton Wanderers': 'Wolves',
            'Sheffield United': 'Sheffield United',
            'Luton': 'Luton'
        }
        df_total_xg['HomeTeam_Mapped'] = df_total_xg['HomeTeam_Mapped'].replace(team_mapping)

        # Meglévő meccsek lekérése az adatbázisból
        df_matches = self.con.execute("SELECT * FROM matches").df()
        df_matches['Date'] = pd.to_datetime(df_matches['Date']).dt.date
        df_matches = df_matches.drop(columns=['HxG', 'AxG'])

        # ÖSSZEFŰZÉS (Merge)
        df_final = pd.merge(
            df_matches, 
            df_total_xg, 
            left_on=['Date', 'HomeTeam'], 
            right_on=['Date_US', 'HomeTeam_Mapped'], 
            how='left'
        )

        # Takarítás és mentés
        df_final = df_final.drop(columns=['Date_US', 'HomeTeam_Mapped'])
        self.con.execute("DELETE FROM matches")
        self.con.append('matches', df_final)
        print("Minden xG adat (2023-2026) sikeresen összefűzve!")