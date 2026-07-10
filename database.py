import duckdb
import pandas as pd
import os
import threading
from understatapi import UnderstatClient


class DataLayer:
    def __init__(self):
        self.lock = threading.Lock()
        self.con = duckdb.connect('premier_league.db', config={
            'worker_threads': 1,
            'access_mode': 'READ_WRITE'
        })

        self.team_mapping = {
            # JSON rövidítések
            'Man Utd':              'Man United',
            'Spurs':                'Tottenham',
            # Understat névjavítások
            'Manchester City':      'Man City',
            'Manchester United':    'Man United',
            'Newcastle United':     'Newcastle',
            'Nottingham Forest':    "Nott'm Forest",
            'Wolverhampton Wanderers': 'Wolves',
            'Sheffield United':     'Sheffield United',
            'West Bromwich Albion': 'West Brom',
            'Leicester':            'Leicester',
            'Leeds':                'Leeds',
            'Burnley':              'Burnley',
            'Norwich':              'Norwich',
            'Watford':              'Watford',
            'Luton':                'Luton',
            'Tottenham':            'Tottenham',
            'Brighton':             'Brighton',
            'Bournemouth':          'Bournemouth',
            'Brentford':            'Brentford',
            'Fulham':               'Fulham',
            'Aston Villa':          'Aston Villa',
            'Crystal Palace':       'Crystal Palace',
            'Everton':              'Everton',
            'Southampton':          'Southampton',
            'Arsenal':              'Arsenal',
            'Chelsea':              'Chelsea',
            'Liverpool':            'Liverpool',
            'West Ham':             'West Ham',
        }
        self.create_tables()

    # ──────────────────────────────────────────────────────────────
    #  Thread-safe lekérdezés
    # ──────────────────────────────────────────────────────────────
    def execute_query(self, query):
        with self.lock:
            return self.con.execute(query).df()

    # ──────────────────────────────────────────────────────────────
    #  Tábla-létrehozás
    # ──────────────────────────────────────────────────────────────
    def create_tables(self):
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                Season TEXT, Date DATE, HomeTeam TEXT, AwayTeam TEXT,
                FTHG INTEGER, FTAG INTEGER, FTR TEXT,
                HS INTEGER, AS_ INTEGER, HST INTEGER, AST INTEGER,
                HxG REAL, AxG REAL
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
                coins   INTEGER DEFAULT 2480,
                xp      INTEGER DEFAULT 2450,
                level   INTEGER DEFAULT 24,
                correct_tips INTEGER DEFAULT 0,
                total_tips   INTEGER DEFAULT 0
            )
        """)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS all_fixtures (
                Date DATE,
                Team TEXT,
                Opponent TEXT,
                Competition TEXT
            )
        """)

    # ──────────────────────────────────────────────────────────────
    #  Adatfrissítés (CSV + Understat xG)
    # ──────────────────────────────────────────────────────────────
    def update_data(self):
        all_data = []
        cols = ['Season', 'Date', 'HomeTeam', 'AwayTeam',
                'FTHG', 'FTAG', 'FTR', 'HS', 'AS', 'HST', 'AST']
        local_files = {
            '2020/2021': 'data/20-21.csv',
            '2021/2022': 'data/21-22.csv',
            '2022/2023': 'data/22-23.csv',
            '2023/2024': 'data/23-24.csv',
            '2024/2025': 'data/24-25.csv',
        }
        for s_name, path in local_files.items():
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path).copy()
                    df['Season'] = s_name
                    df['Date'] = pd.to_datetime(df['Date'], dayfirst=True).dt.strftime('%Y-%m-%d')
                    all_data.append(df[cols].rename(columns={'AS': 'AS_'}))
                except Exception as e:
                    print(f"Hiba a {path} feldolgozásakor: {e}")
        try:
            url = "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
            df_curr = pd.read_csv(url).copy()
            df_curr['Season'] = '2025/2026'
            df_curr['Date']   = pd.to_datetime(df_curr['Date'], dayfirst=True)
            all_data.append(df_curr[cols].rename(columns={'AS': 'AS_'}))
        except Exception:
            pass

        if all_data:
            final_df = pd.concat(all_data, ignore_index=True)
            final_df['HxG'] = None
            final_df['AxG'] = None
            with self.lock:
                self.con.execute("DELETE FROM matches")
                self.con.append('matches', final_df)
            self.update_all_xg()

    def update_all_xg(self):
        understat  = UnderstatClient()
        seasons    = ["2020", "2021", "2022", "2023", "2024", "2025"]
        all_xg_data = []

        for year in seasons:
            try:
                matches_raw = understat.league(league="EPL").get_match_data(season=year)
                df_temp = pd.DataFrame(matches_raw)
                df_temp = df_temp[df_temp['isResult'] == True].copy()
                df_year = pd.DataFrame()
                df_year['Date_US']         = pd.to_datetime(df_temp['datetime']).dt.date
                df_year['HomeTeam_Mapped'] = df_temp['h'].apply(lambda x: x['title'])
                df_year['HxG_val']         = df_temp['xG'].apply(lambda x: float(x['h']))
                df_year['AxG_val']         = df_temp['xG'].apply(lambda x: float(x['a']))
                all_xg_data.append(df_year)
            except Exception:
                pass

        if not all_xg_data:
            return

        df_total_xg = pd.concat(all_xg_data, ignore_index=True)
        df_total_xg['HomeTeam_Mapped'] = df_total_xg['HomeTeam_Mapped'].replace(self.team_mapping)

        with self.lock:
            df_matches = self.con.execute("SELECT * FROM matches").df()

        df_matches['Date'] = pd.to_datetime(df_matches['Date']).dt.date
        if 'HxG' in df_matches.columns:
            df_matches = df_matches.drop(columns=['HxG', 'AxG'])

        df_merged = pd.merge(
            df_matches, df_total_xg,
            left_on=['Date', 'HomeTeam'],
            right_on=['Date_US', 'HomeTeam_Mapped'],
            how='left'
        )
        df_merged['HxG'] = df_merged['HxG_val']
        df_merged['AxG'] = df_merged['AxG_val']
        df_final = df_merged.drop(columns=['Date_US', 'HomeTeam_Mapped', 'HxG_val', 'AxG_val'])
        df_final['Date'] = pd.to_datetime(df_final['Date'])

        with self.lock:
            self.con.execute("DELETE FROM matches")
            self.con.append('matches', df_final)

    # ──────────────────────────────────────────────────────────────
    #  H2H előzmények
    # ──────────────────────────────────────────────────────────────
    def get_h2h_history(self, home_team, away_team, limit=10):
        h = home_team.replace("'", "''")
        a = away_team.replace("'", "''")
        query = f"""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches
            WHERE (HomeTeam = '{h}' AND AwayTeam = '{a}')
               OR (HomeTeam = '{a}' AND AwayTeam = '{h}')
            ORDER BY Date DESC LIMIT {int(limit)}
        """
        return self.execute_query(query)

    # ──────────────────────────────────────────────────────────────
    #  Tabella frissítés – pure SQL (sokkal gyorsabb mint a pandas loop)
    # ──────────────────────────────────────────────────────────────
    def update_league_standings(self, season='2025/2026', up_to_date=None):
        date_filter = f"AND Date <= '{up_to_date}'" if up_to_date else ""

        sql = f"""
        WITH season_matches AS (
            SELECT * FROM matches
            WHERE Season = '{season}' {date_filter}
        ),
        home_stats AS (
            SELECT
                HomeTeam AS team,
                COUNT(*)                                              AS played,
                SUM(FTHG)                                             AS gf,
                SUM(FTAG)                                             AS ga,
                SUM(CASE WHEN FTR = 'H' THEN 3
                         WHEN FTR = 'D' THEN 1 ELSE 0 END)           AS points,
                SUM(CASE WHEN FTR = 'H' THEN 1 ELSE 0 END)           AS won,
                SUM(CASE WHEN FTR = 'D' THEN 1 ELSE 0 END)           AS draw,
                SUM(CASE WHEN FTR = 'A' THEN 1 ELSE 0 END)           AS lost
            FROM season_matches
            GROUP BY HomeTeam
        ),
        away_stats AS (
            SELECT
                AwayTeam AS team,
                COUNT(*)                                              AS played,
                SUM(FTAG)                                             AS gf,
                SUM(FTHG)                                             AS ga,
                SUM(CASE WHEN FTR = 'A' THEN 3
                         WHEN FTR = 'D' THEN 1 ELSE 0 END)           AS points,
                SUM(CASE WHEN FTR = 'A' THEN 1 ELSE 0 END)           AS won,
                SUM(CASE WHEN FTR = 'D' THEN 1 ELSE 0 END)           AS draw,
                SUM(CASE WHEN FTR = 'H' THEN 1 ELSE 0 END)           AS lost
            FROM season_matches
            GROUP BY AwayTeam
        ),
        combined AS (
            SELECT team,
                COALESCE(h.played, 0) + COALESCE(a.played, 0) AS played,
                COALESCE(h.gf,     0) + COALESCE(a.gf,     0) AS gf,
                COALESCE(h.ga,     0) + COALESCE(a.ga,     0) AS ga,
                COALESCE(h.points, 0) + COALESCE(a.points, 0) AS points,
                COALESCE(h.won,    0) + COALESCE(a.won,    0) AS won,
                COALESCE(h.draw,   0) + COALESCE(a.draw,   0) AS draw,
                COALESCE(h.lost,   0) + COALESCE(a.lost,   0) AS lost
            FROM (SELECT team FROM home_stats UNION SELECT team FROM away_stats) t
            LEFT JOIN home_stats h USING (team)
            LEFT JOIN away_stats a USING (team)
        )
        SELECT
            team                                               AS team_name,
            played,
            points,
            won,
            draw,
            lost,
            gf,
            ga,
            CASE WHEN played > 0 THEN ROUND(gf * 1.0 / played, 2) ELSE 0 END AS avg_goals,
            0.0 AS avg_5,
            0.0 AS avg_10
        FROM combined
        WHERE played > 0
        ORDER BY points DESC, (gf - ga) DESC
        """

        with self.lock:
            result_df = self.con.execute(sql).df()
            if result_df.empty:
                return

            # avg_5 és avg_10 kiszámítása (utolsó 5/10 mérkőzés gólátlaga)
            # Ezt pandas-ban számítjuk ki, mert az ablakos lekérdezés csapatonként kell
            avg_data = {}
            for team in result_df['team_name']:
                safe = team.replace("'", "''")
                df_t = self.con.execute(f"""
                    SELECT HomeTeam, AwayTeam, FTHG, FTAG FROM season_matches
                    WHERE HomeTeam = '{safe}' OR AwayTeam = '{safe}'
                    ORDER BY Date DESC
                """ .replace("season_matches",
                    f"(SELECT * FROM matches WHERE Season='{season}' {date_filter})")
                ).df()

                def team_gf(df, t):
                    return df.apply(
                        lambda r: r['FTHG'] if r['HomeTeam'] == t else r['FTAG'], axis=1
                    )

                gf_series = team_gf(df_t, team)
                avg_data[team] = {
                    'avg_5':  round(gf_series.head(5).mean(),  2) if len(df_t) >= 1 else 0.0,
                    'avg_10': round(gf_series.head(10).mean(), 2) if len(df_t) >= 1 else 0.0,
                }

            result_df['avg_5']  = result_df['team_name'].map(lambda t: avg_data.get(t, {}).get('avg_5',  0.0))
            result_df['avg_10'] = result_df['team_name'].map(lambda t: avg_data.get(t, {}).get('avg_10', 0.0))

            self.con.execute("DELETE FROM league_standings")
            self.con.append('league_standings', result_df)