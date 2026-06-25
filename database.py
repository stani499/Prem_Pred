import duckdb
import pandas as pd
import os
import datetime
import threading
from understatapi import UnderstatClient

class DataLayer:
    def __init__(self):
        self.lock = threading.Lock()
        self.con = duckdb.connect('premier_league.db', config={
            'worker_threads': 1,
            'access_mode': 'READ_WRITE'
        })
        
        # --- 🎯 A TELJES ÉS PONTOS CSAPATNÉV LEKÉPZÉS ---
        # Ez biztosítja, hogy a 6 szezon összes csapata felismerhető legyen!
        self.team_mapping = {
            'Manchester City': 'Man City', 'Manchester United': 'Man United',
            'Newcastle United': 'Newcastle', 'Nottingham Forest': "Nott'm Forest",
            'Wolverhampton Wanderers': 'Wolves', 'Sheffield United': 'Sheffield United',
            'West Bromwich Albion': 'West Brom', 'Leicester': 'Leicester',
            'Leeds': 'Leeds', 'Burnley': 'Burnley', 'Norwich': 'Norwich',
            'Watford': 'Watford', 'Luton': 'Luton', 'Tottenham': 'Tottenham',
            'Brighton': 'Brighton', 'Bournemouth': 'Bournemouth', 'Brentford': 'Brentford',
            'Fulham': 'Fulham', 'Aston Villa': 'Aston Villa', 'Crystal Palace': 'Crystal Palace',
            'Everton': 'Everton', 'Southampton': 'Southampton', 'Arsenal': 'Arsenal',
            'Chelsea': 'Chelsea', 'Liverpool': 'Liverpool', 'West Ham': 'West Ham'
        }
        # ────────────────────────────────────────────────
        
        self.create_tables()

    # Szálbiztos lekérdezés végrehajtó
    def execute_query(self, query):
        with self.lock:
            return self.con.execute(query).df()

    def create_tables(self):
        """Minden szükséges tábla létrehozása"""
        # matches: Az XGBoost és a többi modell fő adatforrása
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                Season TEXT, Date DATE, HomeTeam TEXT, AwayTeam TEXT,
                FTHG INTEGER, FTAG INTEGER, FTR TEXT,
                HS INTEGER, AS_ INTEGER, HST INTEGER, AST INTEGER,
                HxG REAL, AxG REAL,
            )
        """)

        self.con.execute("""
            CREATE TABLE IF NOT EXISTS league_standings (
                team_name TEXT PRIMARY KEY,
                played INTEGER, points INTEGER,
                won INTEGER, draw INTEGER, lost INTEGER,
                gf INTEGER, ga INTEGER,
                avg_goals REAL, avg_5 REAL, avg_10 REAL
            )
        """)
        
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS user_profile (
                username TEXT, 
                coins INTEGER DEFAULT 2480, 
                xp INTEGER DEFAULT 2450, 
                level INTEGER DEFAULT 24, 
                correct_tips INTEGER DEFAULT 0, 
                total_tips INTEGER DEFAULT 0
            )
        """)

    def update_data(self):
        """1. LÉPÉS: Alapadatok betöltése CSV-ből és online forrásból"""
        all_data = []
        cols = ['Season', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR', 'HS', 'AS', 'HST', 'AST',]
        
        # Helyi fájlok (2020-2025)
        local_files = {
            '2020/2021': 'data/20-21.csv', '2021/2022': 'data/21-22.csv',
            '2022/2023': 'data/22-23.csv', '2023/2024': 'data/23-24.csv',
            '2024/2025': 'data/24-25.csv'
        }
        
        for s_name, path in local_files.items():
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path).copy()
                    df['Season'] = s_name
                    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
                    all_data.append(df[cols].rename(columns={'AS': 'AS_'}))
                except Exception as e:
                    print(f"Hiba a {path} feldolgozásakor: {e}")
            else:
                print(f"⚠️ Hiányzó fájl: {path}")

        # Online adatok (Aktuális szezon - 2025/2026)
        try:
            url = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
            df_curr = pd.read_csv(url).copy()
            df_curr['Season'] = '2025/2026'
            df_curr['Date'] = pd.to_datetime(df_curr['Date'], dayfirst=True)
            all_data.append(df_curr[cols].rename(columns={'AS': 'AS_'}))
            print("🌐 Aktuális szezon (25/26) sikeresen letöltve.")
        except Exception as e:
            print(f"❌ Online frissítési hiba: {e}")

        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)
            final_df['HxG'] = None
            final_df['AxG'] = None
            
            # Adatbázis frissítése az alapokkal
            self.con.execute("DELETE FROM matches")
            self.con.append('matches', final_df)
            print(f"✅ Alapadatok betöltve: {len(final_df)} meccs.")
            
            # 2. LÉPÉS: xG adatok rásimítása Understatról (2020-2026)
            self.update_all_xg()

    def update_all_xg(self):
        """Lekéri az xG adatokat 6 szezonra és összefűzi a meglévő meccsekkel"""
        understat = UnderstatClient()
        seasons = ["2020", "2021", "2022", "2023", "2024", "2025"]
        all_xg_data = []

        print("🔍 xG adatok szinkronizálása az Understatról (2020-2026)...")
        for year in seasons:
            try:
                matches_raw = understat.league(league="EPL").get_match_data(season=year)
                df_temp = pd.DataFrame(matches_raw)
                df_temp = df_temp[df_temp['isResult'] == True].copy()
                
                df_year = pd.DataFrame()
                df_year['Date_US'] = pd.to_datetime(df_temp['datetime']).dt.date
                df_year['HomeTeam_Mapped'] = df_temp['h'].apply(lambda x: x['title'])
                df_year['HxG_val'] = df_temp['xG'].apply(lambda x: float(x['h']))
                df_year['AxG_val'] = df_temp['xG'].apply(lambda x: float(x['a']))
                
                all_xg_data.append(df_year)
            except Exception as e:
                print(f"❌ Hiba az Understat {year} szezonjánál: {e}")

        if not all_xg_data: return

        df_total_xg = pd.concat(all_xg_data, ignore_index=True)

        # Név leképezés a központi szótárból
        df_total_xg['HomeTeam_Mapped'] = df_total_xg['HomeTeam_Mapped'].replace(self.team_mapping)

        # Meglévő meccsek lekérése a DuckDB-ből
        df_matches = self.con.execute("SELECT * FROM matches").df()
        df_matches['Date'] = pd.to_datetime(df_matches['Date']).dt.date
        
        # Oszlop tisztítás az összefűzés előtt
        if 'HxG' in df_matches.columns:
            df_matches = df_matches.drop(columns=['HxG', 'AxG'])

        # ÖSSZEFŰZÉS (Merge)
        df_merged = pd.merge(
            df_matches, 
            df_total_xg, 
            left_on=['Date', 'HomeTeam'], 
            right_on=['Date_US', 'HomeTeam_Mapped'], 
            how='left'
        )

        # xG adatok átírása a végleges oszlopokba
        df_merged['HxG'] = df_merged['HxG_val']
        df_merged['AxG'] = df_merged['AxG_val']

        # Felesleges oszlopok törlése
        df_final = df_merged.drop(columns=['Date_US', 'HomeTeam_Mapped', 'HxG_val', 'AxG_val'])

        # Visszaírás az adatbázisba
        self.con.execute("DELETE FROM matches")
        self.con.append('matches', df_final)
        print(f"🏆 Sikeresen egyesítve: {len(df_final)} meccs statisztikái és xG adatai.")

    def update_league_standings(self, season='2025/2026', up_to_date=None):
        """Kiszámolja a tabellát egy adott időpontig szűrve."""
        query = f"SELECT * FROM matches WHERE Season = '{season}'"
        if up_to_date:
            query += f" AND Date <= '{up_to_date}'"
        
        df = self.con.execute(query).df()
        if df.empty: return

        df['HomeTeam'] = df['HomeTeam'].str.strip()
        df['AwayTeam'] = df['AwayTeam'].str.strip()
        teams = pd.concat([df['HomeTeam'], df['AwayTeam']]).unique()
        
        standings_data = []
        for team in teams:
            team_matches = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].sort_values('Date', ascending=False)
            played = len(team_matches)
            won = len(team_matches[((team_matches['HomeTeam'] == team) & (team_matches['FTR'] == 'H')) | ((team_matches['AwayTeam'] == team) & (team_matches['FTR'] == 'A'))])
            draw = len(team_matches[team_matches['FTR'] == 'D'])
            lost = played - won - draw
            points = (won * 3) + draw
            
            gf = team_matches.apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).sum()
            ga = team_matches.apply(lambda x: x['FTAG'] if x['HomeTeam'] == team else x['FTHG'], axis=1).sum()
            
            avg_goals = gf / played if played > 0 else 0
            avg_5 = team_matches.head(5).apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).mean() if played > 0 else 0
            avg_10 = team_matches.head(10).apply(lambda x: x['FTHG'] if x['HomeTeam'] == team else x['FTAG'], axis=1).mean() if played > 0 else 0

            standings_data.append({
                'team_name': team, 'played': int(played), 'points': int(points),
                'won': int(won), 'draw': int(draw), 'lost': int(lost),
                'gf': int(gf), 'ga': int(ga),
                'avg_goals': round(float(avg_goals), 2),
                'avg_5': round(float(avg_5), 2),
                'avg_10': round(float(avg_10), 2)
            })

        new_standings_df = pd.DataFrame(standings_data).drop_duplicates(subset=['team_name'])
        new_standings_df = new_standings_df.sort_values(by=['points', 'gf'], ascending=[False, False])

        self.con.execute("DELETE FROM league_standings")
        self.con.append('league_standings', new_standings_df)
        print(f"Tabella frissítve!")