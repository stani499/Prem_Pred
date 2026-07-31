"""
update_espn.py  –  ESPN fixture-adatok letöltése és szinkronizálása
====================================================================

Két üzemmód:
  1. update_espn_fixtures(con)          – Gyors frissítés (rendszeres, admin gomb)
       Csak az aktuális + előző szezon, minden verseny, lookback_days ablakkal.

  2. backfill_cup_fixtures(con)         – Egyszeri visszatöltés (külön admin gomb)
       Minden szezon, CSAK kupa/európai meccsek (PL-adatok már a matches-ben vannak).
       Cél: a teljes tanítóhalmaz (2010–) pihenőnap-featureének feltöltése.

Miért kell a kupa a pihenőnaphoz?
  Az xgboost log_rest_days_diff featurehez ismerni kell az ÖSSZES korábbi meccset
  (PL + BL + EL + FA Kupa + Ligakupa), különben a BL-csütörtök → PL-vasárnap
  dupla terhelés láthatatlan marad a modell számára.

all_fixtures tábla végső tartalma:
  PL meccsek    → a matches táblából szinkronizálva (sync_pl_to_fixtures)
  Kupa meccsek  → ESPN-ről (backfill + rendszeres frissítés)
"""

import datetime
import requests
import pandas as pd


# ── Névleképzések ──────────────────────────────────────────────────────
TEAM_NAME_MAPPING = {
    "Manchester City":           "Man City",
    "Manchester United":         "Man United",
    "Tottenham Hotspur":         "Tottenham",
    "Wolverhampton Wanderers":   "Wolves",
    "Nottingham Forest":         "Nott'm Forest",
    "Newcastle United":          "Newcastle",
    # Régebbi szezonok csapatai
    "Birmingham City":           "Birmingham",
    "Blackburn Rovers":          "Blackburn",
    "Bolton Wanderers":          "Bolton",
    "Brighton & Hove Albion":    "Brighton",
    "Cardiff City":              "Cardiff",
    "Huddersfield Town":         "Huddersfield",
    "Hull City":                 "Hull",
    "Ipswich Town":              "Ipswich",
    "Leeds United":              "Leeds",
    "Leicester City":            "Leicester",
    "Luton Town":                "Luton",
    "Norwich City":              "Norwich",
    "Queens Park Rangers":       "QPR",
    "Stoke City":                "Stoke",
    "Swansea City":              "Swansea",
    "West Ham United":           "West Ham",
    "Wigan Athletic":            "Wigan",
}

# ── Versenyek azonosítása ESPN season.slug / season.displayName alapján ──
# Az ESPN az `event["season"]["slug"]` mezőben adja a liga rövidítését.
# Ezek a Premier League-et azonosítják – ezeket KIHAGYJUK a kupa-letöltésnél,
# mert a PL-adatok már megvannak a matches táblában.
# Minden más (BL, EL, ECNKL, FA Kupa, Ligakupa, Community Shield) mentésre kerül.
PL_SLUGS = {
    "eng.1",                          # Premier League (slug)
    "premier-league",                 # alternatív slug-forma
}
PL_DISPLAY_NAMES = {
    "Premier League",
    "English Premier League",
}

# Ezek biztosan kupa/európai versenyek – ha a slug-alapú szűrés kérdéses,
# ez a pozitív lista is segít debuggolni.
CUP_DISPLAY_NAMES = {
    "UEFA Champions League",
    "UEFA Europa League",
    "UEFA Europa Conference League",
    "FA Cup",
    "EFL Cup",                        # Ligakupa (Carabao Cup)
    "English League Cup",
    "Community Shield",
    "UEFA Super Cup",
}


def _is_pl(event: dict) -> bool:
    """
    True ha a mérkőzés Premier League.
    A slug mindig None az ESPN-en, a displayName évszámmal prefixelt:
    pl. '2024-25 English Premier League' → substring-egyezést használunk.
    """
    display = event.get("season", {}).get("displayName", "")
    return "Premier League" in display and "UEFA" not in display


def _fetch_team_schedule(team_id: str, season: str) -> list[dict]:
    """Egy csapat egy szezonjának teljes naptárát adja vissza az ESPN-ről."""
    url = (
        f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
        f"all/teams/{team_id}/schedule?season={season}"
    )
    try:
        res = requests.get(url, timeout=15)
        if res.status_code != 200:
            return []
        return res.json().get("events", [])
    except requests.RequestException:
        return []


def _parse_event(event: dict, team_name: str, mapped_team: str) -> dict | None:
    """
    Egy ESPN event dict-ből kinyeri a szükséges mezőket.
    Visszaad None-t, ha az event nem értelmezhető.
    """
    try:
        comp        = event["competitions"][0]
        ev_date     = datetime.date.fromisoformat(event["date"][:10])
        league_disp = event.get("season", {}).get("displayName", "Unknown")
        league_slug = event.get("season", {}).get("slug", "")
        competitors = comp["competitors"]
        home_team   = next(
            c["team"]["displayName"] for c in competitors if c["homeAway"] == "home"
        )
        away_team   = next(
            c["team"]["displayName"] for c in competitors if c["homeAway"] == "away"
        )
        opponent   = away_team if home_team == team_name else home_team
        mapped_opp = TEAM_NAME_MAPPING.get(opponent, opponent)
        return {
            "Date":        str(ev_date),
            "Team":        mapped_team,
            "Opponent":    mapped_opp,
            "Competition": league_disp,
            "Slug":        league_slug,   # csak belső szűréshez, DB-be nem kerül
        }
    except (KeyError, StopIteration, ValueError):
        return None


def _get_team_ids(con) -> list[tuple[str, str]]:
    """
    Lekéri a PL-csapatok ESPN azonosítóit.
    Visszatér: [(id, displayName), ...]
    """
    teams_url = "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/teams"
    res = requests.get(teams_url, timeout=15)
    if res.status_code != 200:
        print(f"❌ ESPN csapatlista lekérése sikertelen (HTTP {res.status_code})")
        return []
    teams_data = res.json()
    team_ids = [
        (t["team"]["id"], t["team"]["displayName"])
        for t in teams_data["sports"][0]["leagues"][0]["teams"]
    ]
    print(f"✅ {len(team_ids)} Premier League-csapat azonosítója letöltve.")
    return team_ids


def _save_to_fixtures(con, df_new: pd.DataFrame, cutoff_date: datetime.date | None = None):
    """
    Menti a df_new-t az all_fixtures táblába.
    Ha cutoff_date meg van adva: az ennél újabb meglévő sorokat felváltja,
    a régebbiek megmaradnak (inkrementális frissítés).
    Ha None: teljes csere (backfill után).
    """
    if df_new.empty:
        print("⚠️ Nincs mentendő adat.")
        return

    try:
        con.execute("DROP TABLE IF EXISTS all_fixtures_new")
        con.execute("CREATE TABLE all_fixtures_new AS SELECT * FROM all_fixtures WHERE 1=0")
        con.execute("BEGIN TRANSACTION")
        try:
            if cutoff_date is not None:
                # Régi sorok megőrzése a cutoff előttről
                con.execute(f"""
                    INSERT INTO all_fixtures_new
                    SELECT * FROM all_fixtures
                    WHERE Date < '{cutoff_date}'
                """)
            con.append("all_fixtures_new", df_new)
            con.execute("DELETE FROM all_fixtures")
            con.execute("INSERT INTO all_fixtures SELECT DISTINCT * FROM all_fixtures_new")
            con.execute("COMMIT")
            total = con.execute("SELECT COUNT(*) FROM all_fixtures").fetchone()[0]
            print(f"✅ all_fixtures frissítve: {len(df_new)} új sor → összesen {total} sor.")
        except Exception as e:
            con.execute("ROLLBACK")
            print(f"❌ Adatbázis-írás sikertelen, visszaállítva: {e}")
    finally:
        con.execute("DROP TABLE IF EXISTS all_fixtures_new")


def sync_pl_to_fixtures(con):
    """
    A matches táblából átmásolja az összes PL meccset az all_fixtures-be
    (mindkét csapat nézőpontjából), hogy a _get_last_match_date teljes képet
    láthasson PL-meccsekből is – ne csak a kupákból.

    Ezt minden frissítés ELEJÉN kell hívni, mert a matches-ben lehetnek
    frissen hozzáadott meccsek (pl. 2026/27 élő feed).
    """
    try:
        # Töröljük a régi PL-sorokat (Competition = 'Premier League'),
        # majd újraírjuk a matches táblából.
        con.execute("DELETE FROM all_fixtures WHERE Competition = 'Premier League'")
        con.execute("""
            INSERT INTO all_fixtures (Date, Team, Opponent, Competition)
            SELECT Date, HomeTeam, AwayTeam, 'Premier League' FROM matches
            UNION ALL
            SELECT Date, AwayTeam, HomeTeam, 'Premier League' FROM matches
        """)
        n = con.execute(
            "SELECT COUNT(*) FROM all_fixtures WHERE Competition = 'Premier League'"
        ).fetchone()[0]
        print(f"✅ PL meccsek szinkronizálva az all_fixtures-be: {n} sor.")
    except Exception as e:
        print(f"❌ PL→fixtures szinkronizálás sikertelen: {e}")


# ══════════════════════════════════════════════════════════════════════
#  1. RENDSZERES FRISSÍTÉS
# ══════════════════════════════════════════════════════════════════════

def update_espn_fixtures(con, lookback_days: int = 60):
    """
    Gyors frissítés – rendszeres admin gomb.

    Letölti az aktuális + előző ESPN-szezon ÖSSZES meccsét (PL + kupa),
    de csak a lookback_days-es ablakba eső múltat + a jövőbeli meccseket.
    A régi historikus sorok megmaradnak az adatbázisban.

    Lépések:
      1. PL meccsek szinkronizálása matches → all_fixtures (sync_pl_to_fixtures)
      2. ESPN: aktuális 2 szezon letöltése, ablakszűréssel
      3. Inkrementális mentés (cutoff_date előtti sorok megőrzve)
    """
    # 1. PL-adatok frissítése a matches-ből
    sync_pl_to_fixtures(con)

    team_ids = _get_team_ids(con)
    if not team_ids:
        return

    today       = datetime.date.today()
    cutoff_date = today - datetime.timedelta(days=lookback_days)
    espn_year   = today.year if today.month >= 8 else today.year - 1
    szezonok    = [str(espn_year - 1), str(espn_year)]
    print(f"📅 ESPN szezonok: {', '.join(szezonok)} | Ablak: {cutoff_date} → jövő")

    all_matches = []
    total_reqs  = len(team_ids) * len(szezonok)
    done        = 0

    for team_id, team_name in team_ids:
        mapped_team = TEAM_NAME_MAPPING.get(team_name, team_name)
        for season in szezonok:
            done += 1
            events = _fetch_team_schedule(team_id, season)
            for event in events:
                comp    = event["competitions"][0]
                state   = comp["status"]["type"]["state"]
                ev_date = datetime.date.fromisoformat(event["date"][:10])

                # Múltbeli PL-meccseket kihagyjuk (sync_pl_to_fixtures kezeli)
                if _is_pl(event) and state == "post":
                    continue
                # Régi múltbeli meccseket (ablakon kívül) kihagyjuk
                if state == "post" and ev_date < cutoff_date:
                    continue

                row = _parse_event(event, team_name, mapped_team)
                if row:
                    all_matches.append(row)

            if done % max(1, len(szezonok) * 5) == 0 or done == total_reqs:
                print(f"   ↳ {done}/{total_reqs} kérés teljesítve...")

    if all_matches:
        df = pd.DataFrame(all_matches).drop(columns=["Slug"])
        df = df.drop_duplicates(subset=["Date", "Team", "Competition"]).reset_index(drop=True)
        _save_to_fixtures(con, df, cutoff_date=cutoff_date)
    else:
        print("⚠️ Nem érkezett le egyetlen mérkőzés sem.")


# ══════════════════════════════════════════════════════════════════════
#  2. EGYSZERI VISSZATÖLTÉS (backfill)
# ══════════════════════════════════════════════════════════════════════

def backfill_cup_fixtures(con):
    """
    Egyszeri visszatöltés – külön admin gomb, csak egyszer kell futtatni.

    Letölti az adatbázis ÖSSZES szezonjának kupa/európai meccseit ESPN-ről,
    de a Premier League meccseket KIHAGYJA (azok a matches táblából jönnek).

    Miért csak kupák? Mert a PL-adatok már megvannak a matches-ben,
    és a sync_pl_to_fixtures() mindig szinkronizálja azokat. A visszatöltés
    célja kizárólag a BL/EL/FA Kupa/Ligakupa adatok pótlása, hogy a
    pihenőnap-feature a teljes tanítóhalmazon (2010–) értelmes értéket kapjon.

    Várható futásidő: ~5-15 perc (20 csapat × N szezon × 1 API hívás).
    Előrehaladás: konzolra kiírva.
    """
    # 1. PL-adatok szinkronizálása először
    sync_pl_to_fixtures(con)

    team_ids = _get_team_ids(con)
    if not team_ids:
        return

    # Szezonok meghatározása az adatbázisból
    try:
        min_s = con.execute("SELECT MIN(Season) FROM matches").fetchone()[0]
        start_year = int(min_s[:4])   # '2010/2011' → 2010
    except Exception:
        start_year = 2010

    today      = datetime.date.today()
    espn_year  = today.year if today.month >= 8 else today.year - 1
    szezonok   = [str(y) for y in range(start_year, espn_year + 1)]
    print(f"📅 Backfill: {len(szezonok)} szezon ({szezonok[0]}–{szezonok[-1]}), "
          f"CSAK kupa/európai meccsek.")
    print(f"   Becsült API hívások: {len(team_ids)} × {len(szezonok)} = "
          f"{len(team_ids) * len(szezonok)}")

    cup_matches  = []
    total_reqs   = len(team_ids) * len(szezonok)
    done         = 0
    skipped_pl   = 0
    found_cups   = 0

    for team_id, team_name in team_ids:
        mapped_team = TEAM_NAME_MAPPING.get(team_name, team_name)
        for season in szezonok:
            done += 1
            events = _fetch_team_schedule(team_id, season)
            for event in events:
                comp  = event["competitions"][0]
                state = comp["status"]["type"]["state"]
                if state != "post":
                    # Jövőbeli meccseket a backfill nem tárolja
                    # (update_espn_fixtures feladata)
                    continue

                if _is_pl(event):
                    skipped_pl += 1
                    continue   # PL → kihagyva, matches táblából jön

                row = _parse_event(event, team_name, mapped_team)
                if row:
                    cup_matches.append(row)
                    found_cups += 1

            # Progress: 10 csapatonként
            if done % (len(szezonok) * 10) == 0 or done == total_reqs:
                print(f"   ↳ {done}/{total_reqs} kérés | "
                      f"{found_cups} kupa-meccs | {skipped_pl} PL kihagyva...")

    print(f"\n📊 Összesítés: {found_cups} kupa-meccs letöltve, {skipped_pl} PL kihagyva.")

    if cup_matches:
        df = pd.DataFrame(cup_matches).drop(columns=["Slug"])
        df = df.drop_duplicates(subset=["Date", "Team", "Competition"]).reset_index(drop=True)
        # Teljes csere a kupa-sorok tekintetében:
        # Töröljük a régi kupa-sorokat, majd beírjuk az újakat.
        # A PL-sorok (Competition = 'Premier League') érintetlenek maradnak.
        try:
            con.execute("DELETE FROM all_fixtures WHERE Competition != 'Premier League'")
            con.execute("BEGIN TRANSACTION")
            con.append("all_fixtures", df)
            con.execute("COMMIT")
            total = con.execute("SELECT COUNT(*) FROM all_fixtures").fetchone()[0]
            print(f"✅ Backfill kész: {len(df)} kupa-sor mentve, "
                  f"összesen {total} sor az all_fixtures-ben.")
        except Exception as e:
            con.execute("ROLLBACK")
            print(f"❌ Backfill mentés sikertelen: {e}")
    else:
        print("⚠️ Egyetlen kupa-meccs sem érkezett le.")


# ── Közvetlen futtatás ────────────────────────────────────────────────
if __name__ == "__main__":
    import duckdb
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "update"
    test_con = duckdb.connect("premier_league.db")
    try:
        if mode == "backfill":
            backfill_cup_fixtures(test_con)
        else:
            update_espn_fixtures(test_con)
    finally:
        test_con.close()