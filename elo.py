"""
elo.py
======
Elo-értékelési rendszer Premier League csapatok számára.

Működése:
  - Az adatbázis összes meccsét időrendben feldolgozza
  - Minden meccs előtti Elo-pontszámot eltárolja (history)
  - Predikciónál visszaadja a meccs napján érvényes értéket
"""

import threading
import pandas as pd


# ══════════════════════════════════════════════════════════════
#  Konstansok
# ══════════════════════════════════════════════════════════════

DEFAULT_RATING   = 1500.0   # Kezdő Elo-pontszám bennmaradó csapatoknak
PROMOTED_RATING  = 1380.0   # Feljutott/újonc csapatok Elo-startértéke
                             # ~120 pontos hátrány ≈ ~65-35% esélykülönbség egy átlagos PL csapat ellen
DEFAULT_K_FACTOR = 20       # Elo frissítés mértéke meccsenként


# ══════════════════════════════════════════════════════════════
#  EloManager
# ══════════════════════════════════════════════════════════════

class EloManager:
    """
    Elo-alapú erősorrendet számít és tárol Premier League csapatokhoz.

    Attribútumok:
        db        : adatbázis-kapcsolat (DatabaseManager)
        k_factor  : Elo frissítési együttható (alapértelmezett: 20)
        ratings   : { csapat_neve: legfrissebb_elo }
        history   : { 'DÁTUM_CSAPAT': meccs_előtti_elo }
    """

    def __init__(self, db, k_factor: int = DEFAULT_K_FACTOR):
        self.db       = db
        self.k_factor = k_factor
        self.ratings: dict[str, float] = {}
        self.history: dict[str, float] = {}
        self._built   = False   # Guard: a build_history() csak egyszer fut le ténylegesen
        self._lock    = threading.Lock()  # Szál-biztos guard

    # ──────────────────────────────────────────────────────────
    #  Történelem felépítése
    # ──────────────────────────────────────────────────────────

    def build_history(self) -> None:
        """
        Feldolgozza az összes meccset és felépíti az Elo-történelmet.
        Guard-dal védett: többszöri hívás esetén csak az első fut le.
        Szál-biztos: threading.Lock védi a dupla belépést.
        """
        with self._lock:
            if self._built:
                return
            self._built = True

        df = self.db.execute_query(
            "SELECT HomeTeam, AwayTeam, FTR, Date, Season FROM matches ORDER BY Date ASC"
        )

        if df.empty:
            return

        # Csapatok Elo-startértéke:
        # - Bennmaradó csapatok (az előző szezonban is szerepeltek): DEFAULT_RATING (1500)
        # - Feljutott/újonc csapatok (nem szerepeltek az előző szezonban): PROMOTED_RATING (1380)
        # Az "előző szezon" = az adatbázis legkorábbi szezonja előtti időszak;
        # a gyakorlatban az első szezonban mindenki 1500-ról indul, és csak az
        # újonnan belépő csapatok (akik addig egyetlen meccsen sem szerepeltek) kapnak 1380-at.
        all_teams    = pd.concat([df["HomeTeam"], df["AwayTeam"]]).unique()
        seen_teams: set[str] = set()   # Csapatok akik már legalább egy meccset játszottak
        current: dict[str, float] = {}
        last_season_played: dict[str, str] = {}
        # Első menet: meghatározzuk melyik csapat "újonc" az első megjelenésekor
        # Egy csapat újoncnak számít, ha az adatbázisban az első meccse előtt
        # egyetlen korábbi meccsben sem szerepelt (sem hazai, sem vendégként).
        # Megoldás: az összes csapatot alapból 1380-ra inicializáljuk,
        # majd az első meccsük előtt emeljük 1500-ra ha már "ismert" (bennmaradó).
        # Egyszerűbb megközelítés: az adatbázis legelső szezonjában mindenki 1500-ról indul;
        # az azt követő szezonokban belépő új csapatok 1380-ról.
        first_season_teams: set[str] = set()
        if not df.empty:
            # Season-label alapján szűrünk (pl. "2010/2011"), nem év szerint.
            # Év szerinti szűrésnél a 2010/11-es szezon januári meccsei (2011-es dátummal)
            # kiestek volna, és az érintett csapatok PROMOTED_RATING-et kaptak volna tévesen.
            first_season_label = df.iloc[0]["Season"]
            first_season_df    = df[df["Season"] == first_season_label]
            first_season_teams = set(
                pd.concat([first_season_df["HomeTeam"], first_season_df["AwayTeam"]]).unique()
            )

        for team in all_teams:
            current[team] = DEFAULT_RATING if team in first_season_teams else PROMOTED_RATING

        for _, row in df.iterrows():
            home, away, date, season = row["HomeTeam"], row["AwayTeam"], row["Date"], row["Season"]

            curr_year = int(str(season)[:4])
            for team in (home, away):
                if team in last_season_played:
                    prev_year = int(str(last_season_played[team])[:4])
                    if curr_year - prev_year > 1:
                        # Ha kihagyott legalább egy évet, visszaesik újonc szintre
                        current[team] = max(current[team] - 150.0, PROMOTED_RATING)
                last_season_played[team] = season

            # Meccs ELŐTTI értékeket mentjük a history-ba
            self.history[f"{date}_{home}"] = current.get(home, PROMOTED_RATING)
            self.history[f"{date}_{away}"] = current.get(away, PROMOTED_RATING)

            # Várható eredmény és tényleges pontszám
            r_home = current.get(home, PROMOTED_RATING)
            r_away = current.get(away, PROMOTED_RATING)
            expected_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
            actual_home   = 1.0 if row["FTR"] == "H" else (0.5 if row["FTR"] == "D" else 0.0)

            # Elo frissítés
            delta = self.k_factor * (actual_home - expected_home)
            current[home] = r_home + delta
            current[away] = r_away - delta

        self.ratings = current

    # ──────────────────────────────────────────────────────────
    #  Lekérdezés
    # ──────────────────────────────────────────────────────────

    def get_rating(self, team: str, date: str | None = None) -> float:
        """
        Visszaadja egy csapat Elo-értékét.
        """
        if not self._built:
            self.build_history()

        if date:
            key = f"{date}_{team}"
            if key in self.history:
                return self.history[key]
            # ÚJ: Ha jövőbeli (élő) dátumot kapunk, a legfrissebb aktuális értéket adjuk vissza!
            if team in self.ratings:
                return self.ratings[team]

        return self.ratings.get(team, PROMOTED_RATING)

    # ──────────────────────────────────────────────────────────
    #  Karbantartás
    # ──────────────────────────────────────────────────────────

    def rebuild(self) -> None:
        """Kényszer-újraépítés (pl. adatfrissítés után)."""
        self._built  = False
        self.ratings = {}
        self.history = {}
        self.build_history()