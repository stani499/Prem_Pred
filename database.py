"""
database.py  –  Adatbázis-réteg (DataLayer)
============================================
Felelős minden DuckDB-kommunikációért:
  • táblák létrehozása induláskor
  • mérkőzésadatok betöltése CSV-fájlokból és a football-data.co.uk élő feed-jéből
  • xG (várható gólok) szinkronizálása az Understat API-ról
  • bajnoki tabella kiszámítása és mentése
  • H2H (egymás elleni) előzmények lekérdezése
  • thread-biztos lekérdezések (threading.RLock – re-entrant, deadlock-mentes)
"""

import os
import threading

import duckdb
import pandas as pd
from understatapi import UnderstatClient


class DataLayer:
    """
    Egyetlen belépési pont az adatbázis felé.
    Streamlit-ben @st.cache_resource-szal példányosítjuk, így
    az egész alkalmazásban egyetlen példány él.
    """

    def __init__(self):
        # RLock (re-entrant lock): ugyanaz a szál többször is felveheti egymásba ágyazva,
        # ami szükséges, mert pl. update_league_standings() lock alatt hívja
        # az execute_query()-t, ami szintén lock-ot vesz fel.
        # Sima threading.Lock()-kal ez deadlock lenne.
        self.lock = threading.RLock()
        self.con  = duckdb.connect("premier_league.db", config={
            "worker_threads": 1,    # egyszerű app → 1 szál elegendő
            "access_mode":    "READ_WRITE",
        })

        # Csapatnév-leképzések: JSON / Understat eltérő nevek → egységes belső név
        self.team_mapping = {
            # JSON rövidítések
            "Man Utd":                  "Man United",
            "Spurs":                    "Tottenham",
            # Understat API teljes nevek → belső rövidített nevek
            "Manchester City":          "Man City",
            "Manchester United":        "Man United",
            "Newcastle United":         "Newcastle",
            "Nottingham Forest":        "Nott'm Forest",
            "Wolverhampton Wanderers":  "Wolves",
            "West Bromwich Albion":     "West Brom",
            # Régebbi szezonok (2010-2020) csapatai – Understat teljes nevek
            "Birmingham City":          "Birmingham",
            "Hull City":                "Hull",
            "Stoke City":               "Stoke",
            "Swansea City":             "Swansea",
            "Wigan Athletic":           "Wigan",
            # A többi csapatnév önmagával egyezik; meghagyjuk a karbantarthatóság miatt
            "Sheffield United": "Sheffield United",
            "Leicester":        "Leicester",
            "Leeds":            "Leeds",
            "Burnley":          "Burnley",
            "Norwich":          "Norwich",
            "Watford":          "Watford",
            "Luton":            "Luton",
            "Tottenham":        "Tottenham",
            "Brighton":         "Brighton",
            "Bournemouth":      "Bournemouth",
            "Brentford":        "Brentford",
            "Fulham":           "Fulham",
            "Aston Villa":      "Aston Villa",
            "Crystal Palace":   "Crystal Palace",
            "Everton":          "Everton",
            "Southampton":      "Southampton",
            "Arsenal":          "Arsenal",
            "Chelsea":          "Chelsea",
            "Liverpool":        "Liverpool",
            "West Ham":         "West Ham",
        }

        self.create_tables()

    # ── Thread-biztos lekérdezés ───────────────────────────────────────
    def execute_query(self, query: str, params: list = None) -> pd.DataFrame:
        """
        Egyetlen helyen kezel minden SELECT-et; lock alatt fut.
        Ha `params` meg van adva, paraméteres lekérdezésként hajtja végre
        (? placeholder-ek a query-ben), ami megakadályozza az SQL injection-t.
        """
        with self.lock:
            if params:
                return self.con.execute(query, params).df()
            return self.con.execute(query).df()

    @staticmethod
    def _safe_name(name: str) -> str:
        """
        Minimális sanitizálás dinamikus SQL-be fűzött csapatnevekhez.
        Idézőjelet duplázza (standard SQL escape), és levágja a vezető/záró
        szóközöket. Ahol lehetséges, használj paraméteres lekérdezést (?) helyette.
        """
        return str(name).replace("'", "''").strip()

    # ── Tábla-inicializálás ───────────────────────────────────────────
    def create_tables(self):
        """
        Létrehozza az összes szükséges táblát, ha még nem léteznek.
        Hívódik: __init__-ben, azaz alkalmazás indításakor egyszer.
        """
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                Season  TEXT,
                Date    DATE,
                HomeTeam TEXT,
                AwayTeam TEXT,
                FTHG    INTEGER,   -- Full-Time Home Goals
                FTAG    INTEGER,   -- Full-Time Away Goals
                FTR     TEXT,      -- Full-Time Result: H / D / A
                HS      INTEGER,   -- Home Shots
                AS_     INTEGER,   -- Away Shots
                HST     INTEGER,   -- Home Shots on Target
                AST     INTEGER,   -- Away Shots on Target
                HxG     REAL,      -- Home Expected Goals (Understat)
                AxG     REAL       -- Away Expected Goals (Understat)
            )
        """)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS league_standings (
                team_name TEXT PRIMARY KEY,
                played    INTEGER,
                points    INTEGER,
                won       INTEGER,
                draw      INTEGER,
                lost      INTEGER,
                gf        INTEGER,   -- Scored goals
                ga        INTEGER,   -- Conceded goals
                avg_goals REAL,      -- Szezonátlag gól/meccs
                avg_5     REAL,      -- Utolsó 5 meccs gólátlaga
                avg_10    REAL       -- Utolsó 10 meccs gólátlaga
            )
        """)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS user_profile (
                username        TEXT PRIMARY KEY,
                xp              INTEGER DEFAULT 0,
                user_level      INTEGER DEFAULT 1,
                correct_tips    INTEGER DEFAULT 0,
                total_tips      INTEGER DEFAULT 0,
                max_streak      INTEGER DEFAULT 0,
                current_streak  INTEGER DEFAULT 0,
                beat_computer   INTEGER DEFAULT 0,
                credits         INTEGER DEFAULT 0,
                history_json    TEXT    DEFAULT '[]'   -- JSON-sorozat a tippelési naplóhoz
            )
        """)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS all_fixtures (
                Date        DATE,
                Team        TEXT,
                Opponent    TEXT,
                Competition TEXT   -- pl. "Premier League", "Champions League"
            )
        """)

    # ── Adatfrissítés: CSV + élő feed ────────────────────────────────
    def update_data(self):
        """
        Betölti az összes elérhető szezon adatát:
          1. Helyi CSV-fájlokból (2020/21 – 2025/26)
          2. football-data.co.uk élő feed-jéből (2026/27 – ha már van adat)
        Utána meghívja az xG-szinkronizálást is.
        """
        all_data = []
        cols = [
            "Season", "Date", "HomeTeam", "AwayTeam",
            "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST",
        ]

        local_files = {
            # Történelmi szezonok – Elo-história és ML tanítóhalmaz bővítéséhez.
            # CSV-k forrása: https://www.football-data.co.uk/mmz4281/ÉÉÉÉ/E0.csv
            # xG csak 2014/15-től érhető el az Understaton, de az eredmény/lövés
            # adatok ennél régebbről is használhatók az Elo-építéshez.
            "2010/2011": "data/10-11.csv",
            "2011/2012": "data/11-12.csv",
            "2012/2013": "data/12-13.csv",
            "2013/2014": "data/13-14.csv",
            "2014/2015": "data/14-15.csv",
            "2015/2016": "data/15-16.csv",
            "2016/2017": "data/16-17.csv",
            "2017/2018": "data/17-18.csv",
            "2018/2019": "data/18-19.csv",
            "2019/2020": "data/19-20.csv",
            # Jelenlegi szezonok – teljes adat (eredmény + xG)
            "2020/2021": "data/20-21.csv",
            "2021/2022": "data/21-22.csv",
            "2022/2023": "data/22-23.csv",
            "2023/2024": "data/23-24.csv",
            "2024/2025": "data/24-25.csv",
            "2025/2026": "data/25-26.csv",
        }

        for season_name, path in local_files.items():
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path).copy()
                    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
                    df["Season"] = season_name
                    df["Date"]   = pd.to_datetime(df["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
                    all_data.append(df[cols].rename(columns={"AS": "AS_"}))
                    print(f"✅ Betöltve: {path} ({len(df)} meccs)")
                except Exception as e:
                    print(f"❌ Hiba – {path}: {e}")
            else:
                print(f"⚠️ CSV nem található, kihagyva: {path}")

        # Élő feed: a 2026/27-es szezon adatai (amint elérhetők)
        LIVE_URL = "https://www.football-data.co.uk/mmz4281/2627/E0.csv"
        try:
            df_live = pd.read_csv(LIVE_URL).copy()
            df_live = df_live.dropna(subset=["HomeTeam", "AwayTeam"])
            df_live["Season"] = "2026/2027"
            df_live["Date"]   = pd.to_datetime(df_live["Date"], dayfirst=True)
            all_data.append(df_live[cols].rename(columns={"AS": "AS_"}))
            print(f"✅ 2026/27 élő adat letöltve ({len(df_live)} meccs).")
        except Exception:
            print("ℹ️ 2026/27 élő adat még nem érhető el.")

        if all_data:
            final_df         = pd.concat(all_data, ignore_index=True)
            final_df["HxG"]  = None   
            final_df["AxG"]  = None
            with self.lock:
                self.con.execute("BEGIN TRANSACTION")
                try:
                    self.con.execute("DELETE FROM matches")
                    self.con.append("matches", final_df)
                    self.con.execute("COMMIT")
                    print(f"✅ {len(final_df)} meccs elmentve a matches táblába.")
                except Exception as e:
                    self.con.execute("ROLLBACK")
                    print(f"❌ matches tábla írása sikertelen, visszaállítva: {e}")
                    return
            self.update_all_xg()   # xG-szinkronizálás Understat-ről

    # ── xG szinkronizálás (Understat) ────────────────────────────────
    def update_all_xg(self):
        """
        Az Understat API-ról letölti az xG (várható gólok) értékeket
        2020-tól az aktuális szezonig, és visszaírja a `matches` táblába.
        Ha egy szezon nem érhető el, csendesen kihagyja.
        """
        understat   = UnderstatClient()
        # xG adatok az Understaton 2014/15-től elérhetők (season="2014" = 2014/15).
        # A 2010-2013 közötti szezonokhoz nincs Understat xG → azok NULL maradnak,
        # a modell automatikusan FTHG/FTAG fallbackre vált (poisson.py, logistic.py).
        seasons     = ["2014", "2015", "2016", "2017", "2018", "2019",
                       "2020", "2021", "2022", "2023", "2024", "2025"]
        all_xg_data = []

        for year in seasons:
            try:
                raw = understat.league(league="EPL").get_match_data(season=year)
                df  = pd.DataFrame(raw)
                df  = df[df["isResult"] == True].copy()

                row = pd.DataFrame({
                    "Date_US":         pd.to_datetime(df["datetime"]).dt.date,
                    "HomeTeam_Mapped": df["h"].apply(lambda x: x["title"]),
                    "HxG_val":         df["xG"].apply(lambda x: float(x["h"])),
                    "AxG_val":         df["xG"].apply(lambda x: float(x["a"])),
                })
                all_xg_data.append(row)
            except Exception:
                pass

        if not all_xg_data:
            return

        df_xg = pd.concat(all_xg_data, ignore_index=True)
        df_xg["HomeTeam_Mapped"] = df_xg["HomeTeam_Mapped"].replace(self.team_mapping)
        
        
        with self.lock:
            df_matches = self.con.execute("SELECT * FROM matches").df()

        df_matches["Date"] = pd.to_datetime(df_matches["Date"]).dt.date
        if "HxG" in df_matches.columns:
            df_matches = df_matches.drop(columns=["HxG", "AxG"])

        # Összekapcsoljuk dátum + hazai csapat alapján
        df_merged = pd.merge(
            df_matches, df_xg,
            left_on=["Date", "HomeTeam"],
            right_on=["Date_US", "HomeTeam_Mapped"],
            how="left",
        )
        # Ha az Understat duplikált sort ad vissza (ritka), az elsőt tartjuk meg
        df_merged = df_merged.drop_duplicates(
            subset=["Date", "HomeTeam", "AwayTeam"], keep="first"
        )
        df_merged["HxG"] = df_merged["HxG_val"]
        df_merged["AxG"] = df_merged["AxG_val"]
        df_final = df_merged.drop(
            columns=["Date_US", "HomeTeam_Mapped", "HxG_val", "AxG_val"]
        )
        df_final["Date"] = pd.to_datetime(df_final["Date"])

        with self.lock:
            self.con.execute("BEGIN TRANSACTION")
            try:
                self.con.execute("DELETE FROM matches")
                self.con.append("matches", df_final)
                self.con.execute("COMMIT")
            except Exception as e:
                self.con.execute("ROLLBACK")
                print(f"❌ xG visszaírás sikertelen, az eredeti adat megmaradt: {e}")
                return

        print(f"✅ xG adatok szinkronizálva ({len(df_final)} meccs).")

    # ── H2H előzmények ────────────────────────────────────────────────
    def get_h2h_history(self, home_team: str, away_team: str, limit: int = 10) -> pd.DataFrame:
        """
        Visszaadja a két csapat legutóbbi `limit` egymás elleni meccsét,
        dátum szerint csökkenő sorrendben.
        Paraméteres lekérdezést használ az SQL injection ellen.
        """
        return self.execute_query("""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR
            FROM matches
            WHERE (HomeTeam = ? AND AwayTeam = ?)
               OR (HomeTeam = ? AND AwayTeam = ?)
            ORDER BY Date DESC
            LIMIT ?
        """, [home_team, away_team, away_team, home_team, int(limit)])

    # ── Tabella frissítés ─────────────────────────────────────────────
    def update_league_standings(self, season: str = "2025/2026", up_to_date: str = None):
        """
        Újraszámolja és menti a bajnoki tabellát a megadott szezonra.
        Ha `up_to_date` meg van adva, csak az addig lejátszott meccseket
        veszi figyelembe (visszamenőleges szimulációhoz hasznos).

        Lépések:
          1. SQL CTE: hazai + vendégstatisztikák összesítése
          2. Pandas: utolsó 5/10 meccs gólátlaga csapatonként
          3. Eredmény mentése a league_standings táblába
        """
        # Bemenetek validálása: season formátuma 'ÉÉÉÉ/ÉÉÉÉ', up_to_date formátuma 'ÉÉÉÉ-HH-NN'.
        # Ezek soha nem jönnek közvetlen felhasználói szövegbevitelből, de explicit
        # whitelist-ellenőrzéssel biztosítjuk, hogy nem tartalmaznak SQL-veszélyes karaktereket.
        import re as _re
        if not _re.fullmatch(r"\d{4}/\d{4}", season):
            raise ValueError(f"Érvénytelen szezon formátum: {season!r}")
        if up_to_date and not _re.fullmatch(r"\d{4}-\d{2}-\d{2}", up_to_date):
            raise ValueError(f"Érvénytelen dátum formátum: {up_to_date!r}")

        date_filter = f"AND Date <= '{up_to_date}'" if up_to_date else ""

        # Pure SQL aggregálás – sokkal gyorsabb, mint soronként iterálni
        sql = f"""
        WITH season_matches AS (
            SELECT * FROM matches
            WHERE Season = '{season}' {date_filter}
        ),
        home_stats AS (
            SELECT
                HomeTeam AS team,
                COUNT(*)                                                AS played,
                SUM(FTHG)                                               AS gf,
                SUM(FTAG)                                               AS ga,
                SUM(CASE WHEN FTR='H' THEN 3 WHEN FTR='D' THEN 1 ELSE 0 END) AS points,
                SUM(CASE WHEN FTR='H' THEN 1 ELSE 0 END)               AS won,
                SUM(CASE WHEN FTR='D' THEN 1 ELSE 0 END)               AS draw,
                SUM(CASE WHEN FTR='A' THEN 1 ELSE 0 END)               AS lost
            FROM season_matches
            GROUP BY HomeTeam
        ),
        away_stats AS (
            SELECT
                AwayTeam AS team,
                COUNT(*)                                                AS played,
                SUM(FTAG)                                               AS gf,
                SUM(FTHG)                                               AS ga,
                SUM(CASE WHEN FTR='A' THEN 3 WHEN FTR='D' THEN 1 ELSE 0 END) AS points,
                SUM(CASE WHEN FTR='A' THEN 1 ELSE 0 END)               AS won,
                SUM(CASE WHEN FTR='D' THEN 1 ELSE 0 END)               AS draw,
                SUM(CASE WHEN FTR='H' THEN 1 ELSE 0 END)               AS lost
            FROM season_matches
            GROUP BY AwayTeam
        ),
        combined AS (
            -- Hazai + vendégstatisztikák összesítése csapatonként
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
            team                                                AS team_name,
            played, points, won, draw, lost, gf, ga,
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

            # ── Utolsó 5/10 meccs gólátlaga – egyetlen SQL-lel ────────
            # Egy lekérdezéssel kihozzuk az összes csapat összes meccsét,
            # majd SQL ablakfüggvénnyel számítjuk a futó gólátlagot.
            # Ez kiváltja a korábbi 20 egyedi lekérdezést + Python ciklust.
            # season és date_filter értékei feljebb már validálva vannak (regex whitelist)
            avg_sql = f"""
            WITH base AS (
                -- Minden meccs kétszer jelenik meg: egyszer hazai, egyszer vendég nézőpontból
                SELECT Date, HomeTeam AS team, FTHG AS gf
                FROM matches WHERE Season='{season}' {date_filter}
                UNION ALL
                SELECT Date, AwayTeam AS team, FTAG AS gf
                FROM matches WHERE Season='{season}' {date_filter}
            ),
            ranked AS (
                -- Meccsek sorszámozása csapatonként, legújabbtól számozva
                SELECT team, gf,
                    ROW_NUMBER() OVER (PARTITION BY team ORDER BY Date DESC) AS rn
                FROM base
            )
            SELECT
                team,
                ROUND(AVG(CASE WHEN rn <= 5  THEN gf END), 2) AS avg_5,
                ROUND(AVG(CASE WHEN rn <= 10 THEN gf END), 2) AS avg_10
            FROM ranked
            GROUP BY team
            """
            avg_df = self.con.execute(avg_sql).df()
            avg_map = {
                row["team"]: {
                    "avg_5":  float(row["avg_5"]  or 0.0),
                    "avg_10": float(row["avg_10"] or 0.0),
                }
                for _, row in avg_df.iterrows()
            }

            result_df["avg_5"]  = result_df["team_name"].map(
                lambda t: avg_map.get(t, {}).get("avg_5",  0.0)
            )
            result_df["avg_10"] = result_df["team_name"].map(
                lambda t: avg_map.get(t, {}).get("avg_10", 0.0)
            )

            self.con.execute("DELETE FROM league_standings")
            self.con.append("league_standings", result_df)