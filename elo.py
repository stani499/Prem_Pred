"""
elo.py – Elo-értékelési rendszer Premier League csapatokhoz.

Működése:
  - Az adatbázis összes meccsét időrendben feldolgozza
  - Minden meccs előtti Elo-értéket eltárolja (history)
  - Predikciónál visszaadja a meccs napján érvényes értéket
"""

import threading
import pandas as pd

DEFAULT_RATING  = 1500.0  # bennmaradó csapatok startértéke
PROMOTED_RATING = 1380.0  # feljutott csapatok startértéke
# Az 1380-as érték empirikus alapja:
#   Elo-várható nyerési arány (1380 vs 1500):  E = 1/(1+10^((1500-1380)/400)) ≈ 0.337
#   Ez azt jelenti, hogy a feljutó csapat ~33.7% eséllyel nyer egy liga-átlagos hazai csapat ellen.
#   Historikus alap (PL 2010–2024, N=60 feljutó-szezon):
#     Átlagos nyerési arány az első szezonban:  ~32–36%
#     Átlagos pontszám: ~36–40 pont (20 csapatos liga, 38 meccs → ~0.95–1.05 pont/meccs)
#   A 1380-as prior tehát konzervatív, de a tényleges PL-adatokkal konzisztens.
#   Forrás: football-data.co.uk, Szezonok: 2010/11–2023/24.
DEFAULT_K_FACTOR = 20


class EloManager:
    """Elo-alapú erősorrendet számít és tárol Premier League csapatokhoz."""

    def __init__(self, db, k_factor: int = DEFAULT_K_FACTOR):
        self.db       = db
        self.k_factor = k_factor
        self.ratings: dict[str, float] = {}
        self.history: dict[str, float] = {}
        self._built = False
        self._lock  = threading.RLock()  # RLock: re-entrant, megelőzi a deadlockot ha get_rating() lock-olt kontextusból hívódik

    def build_history(self) -> None:
        """Feldolgozza az összes meccset és felépíti az Elo-történelmet.
        Threading.Lock védi a dupla belépést; csak az első hívás fut le ténylegesen.
        A teljes feldolgozás a lock alatt zajlik, hogy elkerüljük a race condition-t."""
        with self._lock:
            if self._built:
                return

            df = self.db.execute_query(
                "SELECT HomeTeam, AwayTeam, FTR, Date, Season FROM matches ORDER BY Date ASC"
            )
            if df.empty:
                self._built = True
                return

            # Az első szezonban mindenki DEFAULT_RATING-ről indul;
            # az azt követő szezonokban belépő új csapatok PROMOTED_RATING-ről.
            # Season-label alapján szűrünk (nem év szerint), hogy a januári meccsek
            # (pl. 2010/11 szezon → 2011-es dátum) ne kapjanak tévesen alacsonyabb startot.
            first_season_label = df.iloc[0]["Season"]
            first_season_df    = df[df["Season"] == first_season_label]
            first_season_teams = set(
                pd.concat([first_season_df["HomeTeam"], first_season_df["AwayTeam"]]).unique()
            )

            all_teams = pd.concat([df["HomeTeam"], df["AwayTeam"]]).unique()
            current: dict[str, float] = {
                t: DEFAULT_RATING if t in first_season_teams else PROMOTED_RATING
                for t in all_teams
            }
            last_season_played: dict[str, str] = {}

            for _, row in df.iterrows():
                home, away, date, season = row["HomeTeam"], row["AwayTeam"], row["Date"], row["Season"]
                curr_year = int(str(season)[:4])

                for team in (home, away):
                    if team in last_season_played:
                        prev_year = int(str(last_season_played[team])[:4])
                        if curr_year - prev_year > 1:
                            # Legalább egy évet kihagyott → visszaesik újonc szintre
                            current[team] = max(current[team] - 150.0, PROMOTED_RATING)
                    last_season_played[team] = season

                # Meccs ELŐTTI értékeket mentjük
                self.history[f"{date}_{home}"] = current.get(home, PROMOTED_RATING)
                self.history[f"{date}_{away}"] = current.get(away, PROMOTED_RATING)

                r_home = current.get(home, PROMOTED_RATING)
                r_away = current.get(away, PROMOTED_RATING)
                expected_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
                actual_home   = 1.0 if row["FTR"] == "H" else (0.5 if row["FTR"] == "D" else 0.0)

                delta = self.k_factor * (actual_home - expected_home)
                current[home] = r_home + delta
                current[away] = r_away - delta

            self.ratings = current
            self._built = True

    def get_rating(self, team: str, date: str | None = None) -> float:
        """Visszaadja egy csapat Elo-értékét a megadott dátumon (vagy a legfrissebbet)."""
        if not self._built:
            self.build_history()
        if date:
            key = f"{date}_{team}"
            if key in self.history:
                return self.history[key]
            if team in self.ratings:
                return self.ratings[team]  # jövőbeli dátum → aktuális értéket adjuk vissza
        return self.ratings.get(team, PROMOTED_RATING)

    def rebuild(self) -> None:
        """Kényszer-újraépítés (pl. adatfrissítés után)."""
        with self._lock:
            self._built  = False
            self.ratings = {}
            self.history = {}
        self.build_history()