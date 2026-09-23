"""database.py – Adatbázis-réteg (DataLayer)
Felelős minden DuckDB-kommunikációért: táblák, CSV-betöltés, xG-szinkron,
bajnoki tabella, H2H lekérdezések, thread-biztos hozzáférés (RLock).
"""
import os
import re
import time
import json
import threading
import datetime
import urllib.request
import urllib.error

import duckdb
import pandas as pd
import streamlit as st
from understatapi import UnderstatClient

SEASON_START_MONTH = 8


TEAM_NAME_MAPPING = {
    # Manchester United
    "Man Utd": "Man United", "Manchester United": "Man United", "Manchester Utd": "Man United", "Manchester United FC": "Man United",
    # Manchester City
    "Manchester City": "Man City", "Manchester City FC": "Man City",
    # Tottenham
    "Spurs": "Tottenham", "Tottenham Hotspur": "Tottenham", "Tottenham Hotspur FC": "Tottenham",
    # Nottingham Forest
    "Nottingham Forest": "Nott'm Forest", "Nottingham": "Nott'm Forest", "Nottingham Forest FC": "Nott'm Forest",
    # Wolves
    "Wolverhampton Wanderers": "Wolves", "Wolverhampton": "Wolves",
    # Newcastle
    "Newcastle United": "Newcastle", "Newcastle United FC": "Newcastle",
    # Sheffield & Brighton
    "Sheffield Utd": "Sheffield United", "Sheffield United FC": "Sheffield United",
    "Brighton Hove": "Brighton", "Brighton & Hove Albion FC": "Brighton",
    # Coventry & Sunderland
    "Coventry City": "Coventry", "Coventry City FC": "Coventry",
    "Sunderland AFC": "Sunderland", "Sunderland A.F.C.": "Sunderland",
    # Általános 'FC', 'City', 'Town', 'United', 'Athletic' végződések eltávolítása
    "Arsenal FC": "Arsenal",
    "Aston Villa FC": "Aston Villa",
    "Brentford FC": "Brentford",
    "Burnley FC": "Burnley",
    "Chelsea FC": "Chelsea",
    "Crystal Palace FC": "Crystal Palace",
    "Everton FC": "Everton",
    "Fulham FC": "Fulham",
    "Ipswich Town": "Ipswich", "Ipswich Town FC": "Ipswich",
    "Leeds United": "Leeds", "Leeds United FC": "Leeds",
    "Leicester City": "Leicester", "Leicester City FC": "Leicester",
    "Liverpool FC": "Liverpool",
    "Luton Town": "Luton", "Luton Town FC": "Luton",
    "Norwich City": "Norwich", "Norwich City FC": "Norwich",
    "Southampton FC": "Southampton",
    "Watford FC": "Watford",
    "West Ham United": "West Ham", "West Ham United FC": "West Ham",
    "Birmingham City": "Birmingham",
    "Hull City": "Hull",
    "Stoke City": "Stoke",
    "Swansea City": "Swansea",
    "Wigan Athletic": "Wigan",
    "Queens Park Rangers": "QPR",
    "Cardiff City": "Cardiff",
    "West Bromwich Albion": "West Brom",
}

def get_current_season() -> str:
    """Visszaadja az aktuális PL szezont (pl. '2026/2027') a mai dátum alapján."""
    y = datetime.date.today().year
    m = datetime.date.today().month
    return f"{y}/{y+1}" if m >= SEASON_START_MONTH else f"{y-1}/{y}"

def _fetch_football_data_org(season: str, timeout: int = 15) -> "pd.DataFrame | None":
    """
    Letölti a football-data.org API-ról az adott szezon összes lejátszott
    PL meccsét és visszaad egy matches-kompatibilis DataFrame-et.

    """

    # ── API kulcs betöltése ──────────────────────────────────────────────────
    api_key = os.environ.get("FOOTBALL_DATA_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("general", {}).get("football_data_api_key", "")
        except Exception:
            pass
    if not api_key:
        print("⚠️ FOOTBALL_DATA_API_KEY nincs beállítva – football-data.org kihagyva.")
        print("   Regisztrálj: https://www.football-data.org/client/register")
        print("   Majd: export FOOTBALL_DATA_API_KEY=<kulcsod>")
        return None

    # ── Szezon év: "2026/2027" → 2026 ───────────────────────────────────────
    year = int(season.split("/")[0])
    url  = f"https://api.football-data.org/v4/competitions/PL/matches?season={year}&status=FINISHED"

    req = urllib.request.Request(url, headers={"X-Auth-Token": api_key})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 403:
            print("❌ football-data.org: érvénytelen API kulcs (HTTP 403).")
        elif e.code == 429:
            print("⚠️ football-data.org: rate limit elérve (HTTP 429), próbáld később.")
        else:
            print(f"⚠️ football-data.org HTTP hiba: {e.code}")
        return None
    except Exception as e:
        print(f"⚠️ football-data.org hálózati hiba: {e}")
        return None

    rows = []
    for m in data.get("matches", []):
        score = m.get("score", {}).get("fullTime", {})
        hg = score.get("home")
        ag = score.get("away")
        if hg is None or ag is None:
            continue
        try:
            hg, ag = int(hg), int(ag)
        except (TypeError, ValueError):
            continue

        ftr  = "H" if hg > ag else ("A" if ag > hg else "D")
        # Az API adhat "name" vagy "shortName" mezőt – mindkettőt próbáljuk
        raw_home = m.get("homeTeam", {}).get("shortName") or m.get("homeTeam", {}).get("name", "")
        raw_away = m.get("awayTeam", {}).get("shortName") or m.get("awayTeam", {}).get("name", "")
        home = TEAM_NAME_MAPPING.get(raw_home, raw_home)
        away = TEAM_NAME_MAPPING.get(raw_away, raw_away)

        rows.append({
            "Season":   season,
            "Date":     str(m.get("utcDate", ""))[:10],  # "2026-08-16T..."→"2026-08-16"
            "HomeTeam": home,
            "AwayTeam": away,
            "FTHG": hg, "FTAG": ag, "FTR": ftr,
            "HS": None, "AS_": None, "HST": None, "AST": None,
        })

    if not rows:
        print(f"⚠️ football-data.org: nincs lejátszott meccs ({season}).")
        return None

    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    return df if not df.empty else None


class DataLayer:
    """Egyetlen belépési pont az adatbázis felé. Streamlitnél @st.cache_resource-szal példányosítjuk."""

    def __init__(self):
        # RLock (re-entrant): szükséges, mert pl. update_league_standings lock alatt hívja execute_query-t
        self.lock = threading.RLock()
        self.con  = duckdb.connect("data/premier_league.db", config={"worker_threads": 1, "access_mode": "READ_WRITE"})

        self.team_mapping = TEAM_NAME_MAPPING
        self.create_tables()

    def execute_query(self, query: str, params: list = None) -> pd.DataFrame:
        """Thread-biztos SELECT; paraméteres lekérdezés SQL injection ellen."""
        with self.lock:
            try:
                return self.con.execute(query, params or []).fetchdf()
            except Exception:
                # fetchdf() néha nem elérhető régebbi duckdb verzióknál – arrow fallback
                try:
                    rel = self.con.execute(query, params or [])
                    arrow_res = rel.arrow()
                    if hasattr(arrow_res, "read_all"):
                        arrow_res = arrow_res.read_all()
                    return arrow_res.to_pandas()
                except Exception as e:
                    print(f"❌ execute_query hiba: {e}\nQuery: {query}")
                    return pd.DataFrame()

    def create_tables(self):
        """Létrehozza az összes szükséges táblát, ha még nem léteznek."""
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS matches (
                Season TEXT, 
                Date DATE, 
                HomeTeam TEXT, 
                AwayTeam TEXT,
                FTHG INTEGER, 
                FTAG INTEGER, 
                FTR TEXT,
                HS INTEGER, 
                AS_ INTEGER, 
                HST INTEGER, 
                AST INTEGER,
                HxG REAL, 
                AxG REAL
            )
        """)
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS league_standings (
                season TEXT,
                team_name TEXT, 
                played INTEGER, points INTEGER,
                won INTEGER,
                draw INTEGER, 
                lost INTEGER, 
                gf INTEGER, 
                ga INTEGER,
                avg_goals REAL, 
                avg_5 REAL, 
                avg_10 REAL,
                PRIMARY KEY (season, team_name)
            )
        """)
        # Migráció: ha a régi séma (Season oszlop nélkül) van, adjuk hozzá
        try:
            cols = self.con.execute("DESCRIBE league_standings").fetchdf()["column_name"].tolist()
            if "season" not in cols:
                self.con.execute("ALTER TABLE league_standings ADD COLUMN season TEXT DEFAULT '2025/2026'")
        except Exception:
            pass
        self.con.execute("""
            CREATE TABLE IF NOT EXISTS user_profile (
                username TEXT PRIMARY KEY, 
                user_xp INTEGER DEFAULT 0, 
                user_level INTEGER DEFAULT 1,
                correct_tips INTEGER DEFAULT 0, 
                total_tips INTEGER DEFAULT 0,
                max_streak INTEGER DEFAULT 0, 
                current_streak INTEGER DEFAULT 0,
                beat_computer INTEGER DEFAULT 0, 
                credits INTEGER DEFAULT 0,
                history_json TEXT DEFAULT '[]'
            )
        """)


    def update_data(self, force: bool = False):
        """Betölti az összes szezon adatát..."""
        _now = time.time()
        _last = getattr(self, "_last_update_ts", 0)
        if not force and (_now - _last) < 600:  # 10 perc throttle
            print(f"[update_data] Kihagyva – utolsó frissítés {int(_now - _last)}s-sel ezelőtt volt.")
            return False  # <--- Üres return helyett False

        with self.lock:
            try:
                count_before = self.con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
            except Exception:
                count_before = 0
        
        self._last_update_ts = _now  # csak sikeres belépés után állítjuk be
        cols = ["Season", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "HS", "AS", "HST", "AST"]
        local_files = {
            "2010/2011": "data/10-11.csv", "2011/2012": "data/11-12.csv",
            "2012/2013": "data/12-13.csv", "2013/2014": "data/13-14.csv",
            "2014/2015": "data/14-15.csv", "2015/2016": "data/15-16.csv",
            "2016/2017": "data/16-17.csv", "2017/2018": "data/17-18.csv",
            "2018/2019": "data/18-19.csv", "2019/2020": "data/19-20.csv",
            "2020/2021": "data/20-21.csv", "2021/2022": "data/21-22.csv",
            "2022/2023": "data/22-23.csv", "2023/2024": "data/23-24.csv",
            "2024/2025": "data/24-25.csv", "2025/2026": "data/25-26.csv",
        }
        all_data = []
        for season_name, path in local_files.items():
            if os.path.exists(path):
                try:
                    df = pd.read_csv(path).copy()
                    df = df.dropna(subset=["HomeTeam", "AwayTeam"])
                    df["Season"] = season_name
                    df["Date"]   = pd.to_datetime(df["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
                    df["HomeTeam"] = df["HomeTeam"].replace(self.team_mapping)
                    df["AwayTeam"] = df["AwayTeam"].replace(self.team_mapping)
                    all_data.append(df[cols].rename(columns={"AS": "AS_"}))
                    print(f"✅ Betöltve: {path} ({len(df)} meccs)")
                except Exception as e:
                    print(f"❌ Hiba – {path}: {e}")
            else:
                print(f"⚠️ CSV nem található, kihagyva: {path}")

        _live_season = get_current_season()
            
        _live_parts = _live_season.split("/")
        
        # football-data.co.uk URL slug generálása (pl. "2026/2027" → "2627")
        _fdcouk_slug = _live_parts[0][2:] + _live_parts[1][2:]

        live_feed_ok = False

        # 1. Elsődleges forrás: football-data.org API (gyorsabban frissül, ingyenes kulccsal)
        df_primary = _fetch_football_data_org(_live_season, timeout=15)
        if df_primary is not None and not df_primary.empty:
            all_data.append(df_primary)
            live_feed_ok = True
            print(f"✅ {_live_season} élő adat betöltve – football-data.org ({len(df_primary)} meccs).")
        else:
            print(f"ℹ️ football-data.org nem elérhető, backup forrás próbálása...")

        # 2. Backup forrás: football-data.co.uk (CSV, azonos formátum mint a historikus fájlok)
        if not live_feed_ok:
            try:
                live_url = f"https://www.football-data.co.uk/mmz4281/{_fdcouk_slug}/E0.csv"
                df_live  = pd.read_csv(live_url).dropna(subset=["HomeTeam", "AwayTeam"]).copy()
                if not df_live.empty:
                    df_live["Season"] = _live_season
                    df_live["Date"]   = pd.to_datetime(df_live["Date"], dayfirst=True, format="mixed").dt.strftime("%Y-%m-%d")
                    df_live["HomeTeam"] = df_live["HomeTeam"].replace(self.team_mapping)
                    df_live["AwayTeam"] = df_live["AwayTeam"].replace(self.team_mapping)
                    all_data.append(df_live[cols].rename(columns={"AS": "AS_"}))
                    live_feed_ok = True
                    print(f"✅ {_live_season} backup adat betöltve – football-data.co.uk ({len(df_live)} meccs).")
            except Exception:
                print("⚠️ football-data.co.uk backup sem elérhető vagy még nincs lejátszott meccs.")

        if all_data:
            final_df        = pd.concat(all_data, ignore_index=True)
            final_df["HxG"] = None
            final_df["AxG"] = None
            with self.lock:
                self.con.execute("BEGIN TRANSACTION")
                try:
                    if live_feed_ok:
                        # ── UPSERT logika az élő szezonhoz ──────────────────────────────
                        # Csak akkor töröljük+írjuk újra a live szezont ha az API legalább
                        # annyi meccset ad vissza mint amennyi már a DB-ben van.
                        # Ez megakadályozza hogy egy késő API-frissítés elveszítse
                        # a már beépített (pl. football-data.co.uk backup-ból érkezett) meccseket.
                        api_live_count = len(final_df[final_df["Season"] == _live_season])
                        db_live_count_row = self.con.execute(
                            f"SELECT COUNT(*) FROM matches WHERE Season = '{_live_season}'"
                        ).fetchone()
                        db_live_count = db_live_count_row[0] if db_live_count_row else 0

                        if api_live_count >= db_live_count:
                            # Az API teljesebb vagy egyenlő → teljes csere
                            self.con.execute("DELETE FROM matches")
                            self.con.append("matches", final_df)
                            print(f"✅ Teljes csere: API={api_live_count} >= DB={db_live_count} ({_live_season})")
                        else:
                            # Az API kevesebbet ad vissza → csak a CSV-szezonokat frissítjük,
                            # a live szezon DB-sorait MEGTARTJUK (nem töröljük)
                            csv_seasons = "', '".join(local_files.keys())
                            self.con.execute(f"DELETE FROM matches WHERE Season IN ('{csv_seasons}')")
                            csv_df = final_df[final_df["Season"] != _live_season]
                            if not csv_df.empty:
                                self.con.append("matches", csv_df)
                            print(
                                f"⚠️ Live szezon megtartva: API={api_live_count} < DB={db_live_count} ({_live_season})"
                                f" – CSV-szezons frissítve, live DB-sorok érintetlenek."
                            )
                    else:
                        # Live feed nem elérhető: csak a CSV-szezonokat töröljük,
                        # a live szezon meglévő DB-sorait MEGTARTJUK
                        csv_seasons = "', '".join(local_files.keys())
                        self.con.execute(f"DELETE FROM matches WHERE Season IN ('{csv_seasons}')")
                        self.con.append("matches", final_df)
                    self.con.execute("COMMIT")
                    total = self.con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
                    print(f"✅ {total} meccs az adatbázisban.")
                except Exception as e:
                    self.con.execute("ROLLBACK")
                    print(f"❌ matches írása sikertelen: {e}")
                    return False
            self.update_all_xg()

            with self.lock:
                try:
                    count_after = self.con.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
                except Exception:
                    count_after = 0
                
        # Ha több meccs lett, mint amennyi volt, True értékkel térünk vissza
        return count_after > count_before

    def update_all_xg(self):
        """Understat API-ról letölti az xG értékeket 2014-től és visszaírja a matches táblába."""
        understat   = UnderstatClient()
        current_year = datetime.date.today().year
        
        if datetime.date.today().month < SEASON_START_MONTH:
            current_year -= 1
            
        seasons = [str(y) for y in range(2014, current_year + 1)]
        all_xg_data = []
        for year in seasons:
            try:
                raw = understat.league(league="EPL").get_match_data(season=year)
                df  = pd.DataFrame(raw)
                df  = df[df["isResult"] == True].copy()
                
                # Szezon formátum készítése a Football-data formátumához (pl: "2014" -> "2014/2015")
                season_str = f"{year}/{int(year) + 1}"
                
                all_xg_data.append(pd.DataFrame({
                    "Season_US":       season_str,
                    "HomeTeam_Mapped": df["h"].apply(lambda x: x["title"]),
                    "AwayTeam_Mapped": df["a"].apply(lambda x: x["title"]),
                    "HxG_val":         df["xG"].apply(lambda x: float(x["h"])),
                    "AxG_val":         df["xG"].apply(lambda x: float(x["a"])),
                }))
            except Exception:
                pass

        if not all_xg_data: return
        df_xg = pd.concat(all_xg_data, ignore_index=True)
        df_xg["HomeTeam_Mapped"] = df_xg["HomeTeam_Mapped"].replace(self.team_mapping)
        df_xg["AwayTeam_Mapped"] = df_xg["AwayTeam_Mapped"].replace(self.team_mapping)

        with self.lock:
            df_matches = self.con.execute("SELECT * FROM matches").df()
            
        if "HxG" in df_matches.columns:
            df_matches = df_matches.drop(columns=["HxG", "AxG"])

        # Dátum helyett Szezon + Hazai + Vendég alapján kapcsolunk! Ez bolondbiztos.
        df_merged = pd.merge(
            df_matches, 
            df_xg,
            left_on=["Season", "HomeTeam", "AwayTeam"], 
            right_on=["Season_US", "HomeTeam_Mapped", "AwayTeam_Mapped"], 
            how="left"
        )
        
        df_merged = df_merged.drop_duplicates(subset=["Date", "HomeTeam", "AwayTeam"], keep="first")
        df_merged["HxG"] = df_merged["HxG_val"]
        df_merged["AxG"] = df_merged["AxG_val"]

        df_final = df_merged.drop(columns=["Season_US", "HomeTeam_Mapped", "AwayTeam_Mapped", "HxG_val", "AxG_val"])
        # FONTOS: string marad ("2026-08-16"), NEM Timestamp!
        # Ha Timestamp kerül a DB-be, a CAST(Date AS TEXT) "2026-08-16 00:00:00"-t ad,
        # ami az FTR-szűrőt és a fixtures szinkront tönkreteszi a második pipeline-futásnál.
        df_final["Date"] = pd.to_datetime(df_final["Date"], errors="coerce").dt.strftime("%Y-%m-%d")

        with self.lock:
            self.con.execute("BEGIN TRANSACTION")
            try:
                self.con.execute("DELETE FROM matches")
                self.con.append("matches", df_final)
                self.con.execute("COMMIT")
            except Exception as e:
                self.con.execute("ROLLBACK")
                print(f"❌ xG visszaírás sikertelen: {e}")
                return
        print(f"✅ xG szinkronizálva ({len(df_final)} meccs).")
        # Tabella automatikus frissítése az aktuális szezonra
        try:
            self.update_league_standings()
            print("✅ Tabella frissítve.")
        except Exception as e:
            print(f"⚠️ Tabella frissítés hiba: {e}")

    def get_h2h_history(self, home_team: str, away_team: str, limit: int = 10) -> pd.DataFrame:
        """Visszaadja a két csapat legutóbbi N egymás elleni meccsét."""
        return self.execute_query("""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches
            WHERE (HomeTeam = ? AND AwayTeam = ?) OR (HomeTeam = ? AND AwayTeam = ?)
            ORDER BY Date DESC LIMIT ?
        """, [home_team, away_team, away_team, home_team, int(limit)])

    def update_league_standings(self, season: str = None, up_to_date: str = None):
        """Újraszámolja és menti a bajnoki tabellát a megadott szezonra (opcionálisan adott dátumig)."""
        # Ha nincs megadva szezon, az aktuális naptári év alapján határozzuk meg
        if season is None:
            
            _candidate = get_current_season()
            # Ellenőrizzük, hogy van-e adat a kandidált szezonhoz; ha nincs, lépünk egyet vissza
            try:
                _check = self.con.execute(
                    f"SELECT COUNT(*) AS cnt FROM matches WHERE Season = '{_candidate}'"
                ).fetchone()
                if _check and _check[0] == 0:
                    # Nincs adat az aktuális szezonhoz, a legutóbbi elérhető szezont használjuk
                    _fallback = self.con.execute(
                        "SELECT Season FROM matches WHERE FTR IS NOT NULL ORDER BY Season DESC LIMIT 1"
                    ).fetchone()
                    _candidate = _fallback[0] if _fallback else _candidate
            except Exception:
                pass
            season = _candidate
        if not re.fullmatch(r"\d{4}/\d{4}", season):
            raise ValueError(f"Érvénytelen szezon formátum: {season!r}")
        if up_to_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", up_to_date):
            raise ValueError(f"Érvénytelen dátum formátum: {up_to_date!r}")

        date_filter = f"AND Date <= '{up_to_date}'" if up_to_date else ""

        # Pure SQL aggregálás – sokkal gyorsabb, mint soronként iterálni
        sql = f"""
        WITH season_matches AS (SELECT * FROM matches WHERE Season = '{season}' {date_filter}),
        home_stats AS (
            SELECT HomeTeam AS team, COUNT(*) AS played, SUM(FTHG) AS gf, SUM(FTAG) AS ga,
                SUM(CASE WHEN FTR='H' THEN 3 WHEN FTR='D' THEN 1 ELSE 0 END) AS points,
                SUM(CASE WHEN FTR='H' THEN 1 ELSE 0 END) AS won,
                SUM(CASE WHEN FTR='D' THEN 1 ELSE 0 END) AS draw,
                SUM(CASE WHEN FTR='A' THEN 1 ELSE 0 END) AS lost
            FROM season_matches GROUP BY HomeTeam
        ),
        away_stats AS (
            SELECT AwayTeam AS team, COUNT(*) AS played, SUM(FTAG) AS gf, SUM(FTHG) AS ga,
                SUM(CASE WHEN FTR='A' THEN 3 WHEN FTR='D' THEN 1 ELSE 0 END) AS points,
                SUM(CASE WHEN FTR='A' THEN 1 ELSE 0 END) AS won,
                SUM(CASE WHEN FTR='D' THEN 1 ELSE 0 END) AS draw,
                SUM(CASE WHEN FTR='H' THEN 1 ELSE 0 END) AS lost
            FROM season_matches GROUP BY AwayTeam
        ),
        combined AS (
            SELECT team,
                COALESCE(h.played,0)+COALESCE(a.played,0) AS played,
                COALESCE(h.gf,0)+COALESCE(a.gf,0) AS gf,
                COALESCE(h.ga,0)+COALESCE(a.ga,0) AS ga,
                COALESCE(h.points,0)+COALESCE(a.points,0) AS points,
                COALESCE(h.won,0)+COALESCE(a.won,0) AS won,
                COALESCE(h.draw,0)+COALESCE(a.draw,0) AS draw,
                COALESCE(h.lost,0)+COALESCE(a.lost,0) AS lost
            FROM (SELECT team FROM home_stats UNION SELECT team FROM away_stats) t
            LEFT JOIN home_stats h USING (team)
            LEFT JOIN away_stats a USING (team)
        )
        SELECT team AS team_name, played, points, won, draw, lost, gf, ga,
            CASE WHEN played > 0 THEN ROUND(gf*1.0/played, 2) ELSE 0 END AS avg_goals,
            0.0 AS avg_5, 0.0 AS avg_10
        FROM combined WHERE played > 0 ORDER BY points DESC, (gf-ga) DESC
        """

        with self.lock:
            result_df = self.con.execute(sql).fetchdf()
            if result_df.empty:
                return

            avg_sql = f"""
            WITH base AS (
                SELECT Date, HomeTeam AS team, FTHG AS gf FROM matches WHERE Season='{season}' {date_filter}
                UNION ALL
                SELECT Date, AwayTeam AS team, FTAG AS gf FROM matches WHERE Season='{season}' {date_filter}
            ),
            ranked AS (SELECT team, gf, ROW_NUMBER() OVER (PARTITION BY team ORDER BY Date DESC) AS rn FROM base)
            SELECT team,
                ROUND(AVG(CASE WHEN rn<=5  THEN gf END), 2) AS avg_5,
                ROUND(AVG(CASE WHEN rn<=10 THEN gf END), 2) AS avg_10
            FROM ranked GROUP BY team
            """
            avg_df = self.con.execute(avg_sql).fetchdf()

            avg_map = {
                row["team"]: {"avg_5": float(row["avg_5"] or 0.0), "avg_10": float(row["avg_10"] or 0.0)}
                for _, row in avg_df.iterrows()
            }
            result_df["avg_5"]  = result_df["team_name"].map(lambda t: avg_map.get(t, {}).get("avg_5",  0.0))
            result_df["avg_10"] = result_df["team_name"].map(lambda t: avg_map.get(t, {}).get("avg_10", 0.0))
            result_df["season"] = season

            # Duplikált csapatsorok eltávolítása mielőtt DB-be kerülne
            result_df = result_df.drop_duplicates(subset=["team_name"], keep="first").copy()

            # PRIMARY KEY konfliktus elkerülése: DELETE majd soronkénti INSERT
            # (nem append(), ami nem látja a frissen törölt sorokat ugyanazon lock alatt)
            self.con.execute("BEGIN TRANSACTION")
            try:
                self.con.execute(f"DELETE FROM league_standings WHERE season = '{season}'")
                for _, r in result_df.iterrows():
                    self.con.execute(
                        """INSERT INTO league_standings
                               (season, team_name, played, points, won, draw, lost,
                                gf, ga, avg_goals, avg_5, avg_10)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        [
                            str(r["season"]),     str(r["team_name"]),
                            int(r["played"]),     int(r["points"]),
                            int(r["won"]),        int(r["draw"]),    int(r["lost"]),
                            int(r["gf"]),         int(r["ga"]),
                            float(r["avg_goals"]), float(r["avg_5"]), float(r["avg_10"]),
                        ]
                    )
                self.con.execute("COMMIT")
            except Exception as e:
                self.con.execute("ROLLBACK")
                raise e