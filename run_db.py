from database import DataLayer

print("--- Adatbázis karbantartás indítása ---")
db = DataLayer()

# 1. Alapadatok frissítése (Matches tábla)
db.update_data()

# 2. Tabella és átlagok kiszámítása (League_standings tábla)
db.update_league_standings(season='2025/2026', up_to_date='2026-03-08')

print("2. xG adatok letöltése és párosítása az Understat-ról...")
db.update_all_xg()

print("--- Folyamat befejezve! ---")

