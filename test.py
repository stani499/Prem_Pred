import duckdb

db_path = "data/premier_league.db"
print(f"Csatlakozás az adatbázishoz: {db_path}")
con = duckdb.connect(db_path)

print("Maradék csapatnevek javítása folyamatban...")

# 1. Leeds javítása (matches tábla)
con.execute("UPDATE matches SET HomeTeam = 'Leeds United' WHERE HomeTeam IN ('Leeds', 'Leeds Utd')")
con.execute("UPDATE matches SET AwayTeam = 'Leeds United' WHERE AwayTeam IN ('Leeds', 'Leeds Utd')")

# 2. Hull javítása (matches tábla)
con.execute("UPDATE matches SET HomeTeam = 'Hull' WHERE HomeTeam IN ('Hull City', 'Hull City AFC')")
con.execute("UPDATE matches SET AwayTeam = 'Hull' WHERE AwayTeam IN ('Hull City', 'Hull City AFC')")

# 3. Ipswich javítása (matches tábla)
con.execute("UPDATE matches SET HomeTeam = 'Ipswich Town' WHERE HomeTeam IN ('Ipswich', 'Ipswich Town FC')")
con.execute("UPDATE matches SET AwayTeam = 'Ipswich Town' WHERE AwayTeam IN ('Ipswich', 'Ipswich Town FC')")

# 4. Nottingham javítása (matches tábla)
con.execute("UPDATE matches SET HomeTeam = 'Nottingham' WHERE HomeTeam IN ('Nottingham Forest', 'Nottm Forest')")
con.execute("UPDATE matches SET AwayTeam = 'Nottingham' WHERE AwayTeam IN ('Nottingham Forest', 'Nottm Forest')")

# 5. Tabella (league_standings) frissítése a helyes 'team_name' oszlopnévvel
try:
    con.execute("UPDATE league_standings SET team_name = 'Leeds United' WHERE team_name IN ('Leeds', 'Leeds Utd')")
    con.execute("UPDATE league_standings SET team_name = 'Hull' WHERE team_name IN ('Hull City', 'Hull City AFC')")
    con.execute("UPDATE league_standings SET team_name = 'Ipswich Town' WHERE team_name IN ('Ipswich', 'Ipswich Town FC')")
    con.execute("UPDATE league_standings SET team_name = 'Nottingham' WHERE team_name IN ('Nottingham Forest', 'Nottm Forest')")
    print("-> A league_standings tábla is sikeresen frissítve.")
except Exception as e:
    print(f"-> Megjegyzés a tabelláról: {e}")

con.close()
print("Kész! Az összes név átírva.")