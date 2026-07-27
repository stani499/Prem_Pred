"""
update_espn.py  –  ESPN fixture-adatok letöltése és szinkronizálása
====================================================================
Feladata: letölti az összes PL-csapat ÖSSZES mérkőzését (minden kupa,
bajnokság) az ESPN API-ról, hogy a fáradtságszámításhoz naprakész
adatokkal rendelkezzünk. A végeredmény az `all_fixtures` DuckDB-táblába
kerül.

Futtatás:  python update_espn.py
           (vagy az admin felületről a Streamlit-appban)
"""

import datetime
import requests
import duckdb
import pandas as pd


# ── Névleképzések ──────────────────────────────────────────────────────
# Az ESPN és az adatbázis csapatnevei néhol eltérnek; ez a szótár
# gondoskodik a szinkronizálásról.
TEAM_NAME_MAPPING = {
    "Manchester City":           "Man City",
    "Manchester United":         "Man United",
    "Tottenham Hotspur":         "Tottenham",
    "Wolverhampton Wanderers":   "Wolves",
    "Nottingham Forest":         "Nott'm Forest",
    "Newcastle United":          "Newcastle",
}


def update_espn_fixtures():
    """
    Fő belépési pont. Lépések:
      1. Lekéri a PL-csapatok ESPN-azonosítóit.
      2. Meghatározza, melyik szezonokat kell letölteni (az adatbázisban
         lévő legrégebbi szezontól az aktuális évig).
      3. Csapatonként és szezononként lekéri a lejátszott mérkőzéseket
         ("all" liga-kóddal, hogy a kupák is szerepeljenek).
      4. Az eredményt deduplikálva menti az `all_fixtures` táblába.
    """

    # ── 1. PL-csapatok ESPN-azonosítóinak lekérése ────────────────────
    teams_url = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams"
    res_teams = requests.get(teams_url)

    if res_teams.status_code != 200:
        print(f"❌ ESPN csapatlista lekérése sikertelen (HTTP {res_teams.status_code})")
        return

    teams_data = res_teams.json()
    team_ids = [
        (t["team"]["id"], t["team"]["displayName"])
        for t in teams_data["sports"][0]["leagues"][0]["teams"]
    ]
    print(f"✅ {len(team_ids)} Premier League-csapat azonosítója letöltve.")

    # ── 2. Szezontartomány meghatározása az adatbázisból ──────────────
    # Az adatbázisban lévő legrégebbi szezontól töltünk, így nem maradnak
    # ki régebbi mérkőzések a fáradtságszámításból.
    con = duckdb.connect("premier_league.db")
    try:
        min_season = con.execute("SELECT MIN(Season) FROM matches").fetchone()[0]
        start_year = int(min_season[:4])   # pl. '2020/2021' → 2020
        current_year = datetime.datetime.now().year
        szezonok = [str(y) for y in range(start_year, current_year + 1)]
        print(f"📅 Letöltendő szezonok: {', '.join(szezonok)}")
    except Exception as e:
        # Fallback, ha az adatbázis még üres vagy nem elérhető
        print(f"⚠️ Szezonmeghatározás sikertelen ({e}), alapértelmezett tartomány használva.")
        szezonok = ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]
    finally:
        con.close()

    # ── 3. Mérkőzések letöltése csapatonként és szezononként ──────────
    all_matches = []
    total_requests = len(team_ids) * len(szezonok)
    done = 0

    for team_id, team_name in team_ids:
        mapped_team = TEAM_NAME_MAPPING.get(team_name, team_name)

        for season in szezonok:
            done += 1
            # "all" liga-kód: az ESPN minden kupát és bajnokságot visszaad
            url = (
                f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
                f"all/teams/{team_id}/schedule?season={season}"
            )
            res = requests.get(url)

            if res.status_code != 200:
                # Nem kritikus – lehet, hogy a csapat adott évben nem szerepelt
                continue

            events = res.json().get("events", [])
            for event in events:
                # Csak a már lejátszott mérkőzések érdekelnek (state == 'post')
                state = event["competitions"][0]["status"]["type"]["state"]
                if state != "post":
                    continue

                date       = event["date"][:10]   # ISO dátum, pl. "2024-10-05"
                league     = event["season"]["displayName"]
                competitors = event["competitions"][0]["competitors"]

                home_team = next(
                    c["team"]["displayName"] for c in competitors if c["homeAway"] == "home"
                )
                away_team = next(
                    c["team"]["displayName"] for c in competitors if c["homeAway"] == "away"
                )

                # Az ellenfél neve is igényel esetleges leképzést
                opponent    = away_team if home_team == team_name else home_team
                mapped_opp  = TEAM_NAME_MAPPING.get(opponent, opponent)

                all_matches.append({
                    "Date":        date,
                    "Team":        mapped_team,
                    "Opponent":    mapped_opp,
                    "Competition": league,
                })

        # Haladásjelző minden 5. csapat után (nem szemét-spam, de hasznos)
        if done % (len(szezonok) * 5) == 0 or done == total_requests:
            print(f"   ↳ {done}/{total_requests} kérés teljesítve...")

    # ── 4. Mentés az adatbázisba ──────────────────────────────────────
    if not all_matches:
        print("⚠️ Nem érkezett le egyetlen lejátszott mérkőzés sem.")
        return

    df = pd.DataFrame(all_matches)

    # Ugyanarra a napra ugyanazon csapattól csak egy bejegyzés kerülhet be
    df = df.drop_duplicates(subset=["Date", "Team"]).reset_index(drop=True)

    con = duckdb.connect("premier_league.db")
    try:
        # Atomi csere: a teljes művelet (törlés + feltöltés) egyetlen
        # tranzakcióban fut, így részleges hiba esetén az eredeti
        # all_fixtures tábla érintetlen marad.
        # JAVÍTÁS: korábban az append a tranzakción KÍVÜL volt, ami azt
        # jelentette, hogy ha a COMMIT előtt szétszakadt, all_fixtures_new
        # teli maradt szeméttel, és a következő futtatás CREATE OR REPLACE
        # nélkül hibás adatot olvasott volna be. Most az egész egy blokkban van.
        con.execute("DROP TABLE IF EXISTS all_fixtures_new")
        con.execute("CREATE TABLE all_fixtures_new AS SELECT * FROM all_fixtures WHERE 1=0")
        con.execute("BEGIN TRANSACTION")
        try:
            con.append("all_fixtures_new", df)
            con.execute("DELETE FROM all_fixtures")
            con.execute("INSERT INTO all_fixtures SELECT * FROM all_fixtures_new")
            con.execute("COMMIT")
            print(f"✅ {len(df)} mérkőzés mentve az all_fixtures táblába.")
        except Exception as e:
            con.execute("ROLLBACK")
            print(f"❌ Adatbázis-írás sikertelen, visszaállítva a régi adat: {e}")
        finally:
            con.execute("DROP TABLE IF EXISTS all_fixtures_new")
    finally:
        con.close()


# ── Közvetlen futtatás ────────────────────────────────────────────────
if __name__ == "__main__":
    update_espn_fixtures()