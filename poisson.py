"""
poisson.py
==========
Dixon-Coles korrekciójú Poisson-modell Premier League meccsek előrejelzéséhez.

Működése:
  - Exponenciálisan súlyozott csapatstatisztikák (régebbi meccsek kevesebbet számítanak)
  - Helyszín-súlyozás: hazai meccseknél a hazai statisztika, vendégnél a vendég számít jobban
  - Dixon-Coles korrekcióval pontosítja a 0-0, 1-0, 0-1, 1-1 végeredményeket
  - Liga-átlaghoz normalizált támadó / védekező erő alapján számol várható gólokat
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson


# ══════════════════════════════════════════════════════════════
#  Közös segédfüggvény – importálható logistic.py és xgboost.py-ból is
# ══════════════════════════════════════════════════════════════

def is_promoted_team(db, team: str, season: str) -> bool:
    """
    Megállapítja, hogy a csapat újonc-e az adott szezonban.
    Újonc = az előző PL szezonban egyetlen mérkőzésen sem szerepelt.

    Ez a modul-szintű verzió a kanonikus implementáció; a PoissonModel,
    LogisticModel és XGBoostModel mind ezt hívja, így nincs duplikáció.

    Args:
        db     : DataLayer példány (execute_query metódussal)
        team   : csapat belső neve
        season : aktuális szezon, pl. '2025/2026'

    Returns:
        True ha újonc (feljutó), False ha bennmaradó
    """
    parts       = season.split("/")
    prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
    safe_team   = team.replace("'", "''")
    df = db.execute_query(f"""
        SELECT COUNT(*) as cnt FROM matches
        WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
          AND Season = '{prev_season}'
    """)
    if df.empty:
        return True
    return int(df.iloc[0]["cnt"]) == 0


# ══════════════════════════════════════════════════════════════
#  Konstansok
# ══════════════════════════════════════════════════════════════

TIME_DECAY_ALPHA   = 0.0035   # Exponenciális időbeli decay (napokra)
DIXON_COLES_RHO    = -0.11    # Dixon-Coles korrekciós együttható
HOME_LOCATION_W    = 1.0      # Elsődleges helyszín súlya
AWAY_LOCATION_W    = 0.85     # Másodlagos helyszín súlya
MAX_GOALS          = 7        # Poisson-mátrix mérete (0..6 gól)
LAMBDA_MIN         = 0.1      # Várható gól alsó korlát
LAMBDA_MAX         = 6.0      # Várható gól felső korlát
LEAGUE_FALLBACK_H  = 1.5      # Liga-átlag fallback (hazai gól)
LEAGUE_FALLBACK_A  = 1.2      # Liga-átlag fallback (vendég gól)
RECENT_MATCH_LIMIT = 15       # Max. ennyi meccset vesz figyelembe egy csapatnál
MIN_MATCHES_BLEND  = 30       # Ez alatt előző szezon adataival keveredik


# ══════════════════════════════════════════════════════════════
#  PoissonModel
# ══════════════════════════════════════════════════════════════

class PoissonModel:
    """
    Poisson-alapú meccs-eredmény előrejelző.

    Attribútumok:
        db            : adatbázis-kapcsolat (DatabaseManager)
        alpha         : időbeli decay együttható
        rho           : Dixon-Coles korrekcióhoz
        HOME_WEIGHT   : hazai meccsek súlya hazai predikciónál
        AWAY_WEIGHT   : vendég meccsek súlya hazai predikciónál
    """

    def __init__(self, db):
        self.db          = db
        self.alpha       = TIME_DECAY_ALPHA
        self.rho         = DIXON_COLES_RHO
        self.HOME_WEIGHT = HOME_LOCATION_W
        self.AWAY_WEIGHT = AWAY_LOCATION_W
        self._cache: dict = {}   # { (home, away, season, up_to_date): result }

    # ──────────────────────────────────────────────────────────
    #  Publikus API
    # ──────────────────────────────────────────────────────────

    def calculate(
        self,
        home_team: str,
        away_team: str,
        mode: str = "avg_goals",
        season: str = "2025/2026",
        up_to_date: str | None = None,
    ) -> dict | None:
        """
        Kiszámítja a meccs kimenetelének valószínűségeit.

        Args:
            home_team   : hazai csapat neve
            away_team   : vendég csapat neve
            mode        : számítási mód (jelenleg: 'avg_goals')
            season      : aktuális szezon (pl. '2025/2026')
            up_to_date  : ennél régebbi meccsekből számol (YYYY-MM-DD)

        Returns:
            dict (home_win_prob, draw_prob, away_win_prob, home_exp, away_exp, matrix)
            vagy None, ha egyik csapat neve '_'-szel kezdődik/végződik (liga-átlag jelölő)
        """
        # Liga-átlag jelölők esetén nem számolunk
        if home_team.startswith("_") or away_team.startswith("_"):
            return None

        cache_key = (home_team, away_team, season, up_to_date)
        if cache_key in self._cache:
            return self._cache[cache_key]

        league_avg_h, league_avg_a = self._get_league_means(season, up_to_date)

        h_att, h_def = self._get_weighted_stats(home_team, is_home=True,  season=season, up_to_date=up_to_date)
        a_att, a_def = self._get_weighted_stats(away_team, is_home=False, season=season, up_to_date=up_to_date)

        safe_avg_h = max(league_avg_h, 0.1)
        safe_avg_a = max(league_avg_a, 0.1)

        # Dixon-Coles stílusú várható gólszámítás
        lambda_home = (h_att / safe_avg_h) * (a_def / safe_avg_a) * safe_avg_h
        lambda_away = (a_att / safe_avg_a) * (h_def / safe_avg_h) * safe_avg_a

        # H2H korrekció: ha a két csapat egymás ellen historikusan
        # szignifikánsan eltérően teljesít az általános formájuktól,
        # a lambda értékeket arányosan módosítjuk (max ±35%).
        # JAVÍTÁS: a modell saját lambda-ját adjuk referenciaként (nem liga-átlagot),
        # így az erős csapatok egymás elleni meccseinél is pontos a korrekció.
        h2h_adj_h, h2h_adj_a = self._get_h2h_lambda_adjustment(
            home_team, away_team, lambda_home, lambda_away, up_to_date
        )
        lambda_home = lambda_home * h2h_adj_h
        lambda_away = lambda_away * h2h_adj_a

        lambda_home = max(min(lambda_home, LAMBDA_MAX), LAMBDA_MIN)
        lambda_away = max(min(lambda_away, LAMBDA_MAX), LAMBDA_MIN)

        result = self._build_result(lambda_home, lambda_away)
        self._cache[cache_key] = result
        return result

    def calculate_with_prior(
        self,
        home_team: str,
        away_team: str,
        lambda_home: float,
        lambda_away: float,
    ) -> dict:
        """
        Előre megadott várható gólokból számít eredmény-eloszlást.
        (Külső prior integrálásához, pl. taktikai input esetén.)
        """
        lambda_home = max(float(lambda_home), LAMBDA_MIN)
        lambda_away = max(float(lambda_away), LAMBDA_MIN)
        return self._build_result(lambda_home, lambda_away)

    # ──────────────────────────────────────────────────────────
    #  Head-to-Head lambda korrekció
    # ──────────────────────────────────────────────────────────

    def _get_h2h_lambda_adjustment(
        self,
        home_team: str,
        away_team: str,
        lambda_home: float,
        lambda_away: float,
        up_to_date: str | None,
        min_matches: int = 4,
        max_matches: int = 8,
        max_adj: float = 0.35,
    ) -> tuple[float, float]:
        """
        H2H alapú lambda szorzót számít: mennyivel tér el a két csapat
        egymás elleni historikus teljesítménye a modell által már kiszámított
        várható gólszámtól.

        Az eredményeket mindig a jelenlegi hazai csapat szemszögéből
        értelmezi (CASE WHEN normalizáció), így a helyszín nem torzít.

        Args:
            home_team    : jelenlegi hazai csapat
            away_team    : jelenlegi vendég csapat
            lambda_home  : a modell által számított, H2H-korrekció előtti hazai várható gól.
                           JAVÍTÁS: korábban league_avg_h volt a nevező, ami erős csapatok
                           egymás elleni meccseinél alul- vagy felülbecsülte a korrekciót.
                           Pl. ha a modell lambda_home=2.8-at jósol, de H2H-ban csak 1.2 gól
                           esett, az adj = 1.2/1.5 (liga-átlag) = 0.80 helyett
                           1.2/2.8 = 0.43 (cap után 0.65) – pontosabban tükrözi a H2H hatást.
            lambda_away  : a modell által számított, H2H-korrekció előtti vendég várható gól.
            up_to_date   : csak ennél korábbi meccsek számítanak
            min_matches  : ennél kevesebb H2H adat esetén nincs korrekció
            max_matches  : legfrissebb ennyi H2H meccset vesz figyelembe
            max_adj      : maximális korrekció mértéke (±35%)

        Returns:
            (adj_h, adj_a) – szorzók a lambda_home és lambda_away értékekre.
            Ha nincs elég H2H adat, (1.0, 1.0) – nincs korrekció.
        """
        safe_h = home_team.replace("'", "''")
        safe_a = away_team.replace("'", "''")

        date_filter = f"AND Date < '{up_to_date}'" if up_to_date else ""

        df = self.db.execute_query(f"""
            SELECT
                CASE WHEN HomeTeam = '{safe_h}' THEN FTHG ELSE FTAG END AS h_goals,
                CASE WHEN HomeTeam = '{safe_h}' THEN FTAG ELSE FTHG END AS a_goals
            FROM matches
            WHERE (
                (HomeTeam = '{safe_h}' AND AwayTeam = '{safe_a}')
                OR
                (HomeTeam = '{safe_a}' AND AwayTeam = '{safe_h}')
            )
            {date_filter}
            ORDER BY Date DESC
            LIMIT {max_matches}
        """)

        if df is None or len(df) < min_matches:
            return 1.0, 1.0

        h2h_avg_h = float(df["h_goals"].mean())
        h2h_avg_a = float(df["a_goals"].mean())

        # Szorzó = H2H átlag / modell lambda (nem liga-átlag!)
        # Példa: Arsenal vs Wolves → modell lambda_home=2.8, H2H átlag=1.2
        # adj_h = 1.2 / 2.8 = 0.43 → cap után 0.65 (35% csökkentés)
        # Liga-átlaggal: 1.2 / 1.5 = 0.80 → kisebb korrekció, holott a modell
        # már 87%-kal a liga-átlag fölé tette Arsenalt → az eltérés valójában nagyobb.
        adj_h = h2h_avg_h / max(lambda_home, 0.1)
        adj_a = h2h_avg_a / max(lambda_away, 0.1)

        # Korlátozás: max ±35% eltérés az általános formától
        adj_h = max(1.0 - max_adj, min(1.0 + max_adj, adj_h))
        adj_a = max(1.0 - max_adj, min(1.0 + max_adj, adj_a))

        return adj_h, adj_a

    # ──────────────────────────────────────────────────────────
    #  Poisson-mátrix és valószínűségek
    # ──────────────────────────────────────────────────────────

    def _build_result(self, lambda_home: float, lambda_away: float) -> dict:
        """
        Poisson-eloszlásból és Dixon-Coles korrekcióból számítja
        a hazai győzelem / döntetlen / vendég győzelem valószínűségét.
        """
        home_probs = [poisson.pmf(i, lambda_home) for i in range(MAX_GOALS)]
        away_probs = [poisson.pmf(i, lambda_away) for i in range(MAX_GOALS)]
        matrix     = np.outer(home_probs, away_probs)

        # Dixon-Coles korrekció az alacsony gólszámú eredményekre
        for i in range(2):
            for j in range(2):
                matrix[i, j] *= self._dixon_coles_tau(i, j, lambda_home, lambda_away)

        # Normalizálás
        total = matrix.sum()
        if total > 0:
            matrix /= total

        return {
            "home_exp":      round(lambda_home, 2),
            "away_exp":      round(lambda_away, 2),
            "home_win_prob": round(float(np.sum(np.tril(matrix, -1))) * 100, 2),
            "draw_prob":     round(float(np.sum(np.diag(matrix)))    * 100, 2),
            "away_win_prob": round(float(np.sum(np.triu(matrix,  1))) * 100, 2),
            "matrix":        matrix,
        }

    @staticmethod
    def _dixon_coles_tau(
        x: int, y: int,
        lam_h: float, lam_a: float,
        rho: float = DIXON_COLES_RHO,
    ) -> float:
        """Dixon-Coles τ korrekciós szorzó az alacsony gólszámú cellákra."""
        if   x == 0 and y == 0: return 1 - lam_h * lam_a * rho
        elif x == 1 and y == 0: return 1 + lam_a * rho
        elif x == 0 and y == 1: return 1 + lam_h * rho
        elif x == 1 and y == 1: return 1 - rho
        return 1.0

    # ──────────────────────────────────────────────────────────
    #  Súlyozott csapatstatisztikák
    # ──────────────────────────────────────────────────────────

    def _is_promoted_team(self, team: str, season: str) -> bool:
        """Delegál a modul-szintű is_promoted_team()-hez (egy implementáció)."""
        return is_promoted_team(self.db, team, season)

    def _get_weighted_stats(
        self,
        team: str,
        is_home: bool,
        season: str,
        up_to_date: str | None,
    ) -> tuple[float, float]:
        """
        Exponenciálisan és helyszín szerint súlyozott támadó/védekező erőt számít.

        Az összes elérhető meccset (max RECENT_MATCH_LIMIT) figyelembe veszi,
        de a nem-elsődleges helyszínű meccsek kisebb súlyt kapnak. Ez stabilabb
        becslést ad, mint kizárólag hazai v. vendég meccseket nézni.

        JAVÍTÁS: Ha a csapat újonc (nem szerepelt az előző PL szezonban),
        gyenge prior-t kap (att=0.65, def=1.80) ahelyett hogy 1.0/1.0 lenne,
        ami ligaátlag-szerű erőt sugallna.

        Returns:
            (att, def_) : gólszerzési és gólengedési átlag (súlyozott)
        """
        safe_team = team.replace("'", "''")

        query = f"""
            SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, HxG, AxG
            FROM matches
            WHERE (HomeTeam = '{safe_team}' OR AwayTeam = '{safe_team}')
        """
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"
        query += f" ORDER BY Date DESC LIMIT {RECENT_MATCH_LIMIT}"

        df = self.db.execute_query(query)
        if df.empty:
            # JAVÍTÁS: újonc csapat → gyenge attack, erős defense érték (sok gólt kap)
            if self._is_promoted_team(team, season):
                return 0.65, 1.80   # Feljutott csapat: gyenge támadás, sok gólt kap
            return 0.90, 1.55       # Bennmaradó, de szezon eleji adat hiány

        df = df.copy()
        df["Date"]        = pd.to_datetime(df["Date"])
        ref_date          = pd.to_datetime(up_to_date) if up_to_date else df["Date"].max()
        df["days_ago"]    = (ref_date - df["Date"]).dt.days
        df["time_weight"] = np.exp(-self.alpha * df["days_ago"])

        # Elsődleges helyszín súlya: hazai predikciónál a hazai meccs fontosabb
        df["loc_weight"] = df.apply(
            lambda r: (
                self.HOME_WEIGHT if r["HomeTeam"] == team else self.AWAY_WEIGHT
            ) if is_home else (
                self.AWAY_WEIGHT if r["HomeTeam"] == team else self.HOME_WEIGHT
            ),
            axis=1,
        )
        df["w"]  = df["time_weight"] * df["loc_weight"]
        total_w  = df["w"].sum()

        if total_w == 0:
            return 1.0, 1.0

        # xG-oszlopot csak akkor használjuk, ha a sorok többségében (>50%) van adat.
        # Egyetlen nem-null érték esetén az összes többi NaN torzítaná a súlyozott átlagot.
        h_col = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
        a_col = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"

        df["scored"]   = df.apply(lambda r: r[h_col] if r["HomeTeam"] == team else r[a_col], axis=1)
        df["conceded"] = df.apply(lambda r: r[a_col] if r["HomeTeam"] == team else r[h_col], axis=1)

        att  = float((df["scored"]   * df["w"]).sum() / total_w)
        def_ = float((df["conceded"] * df["w"]).sum() / total_w)
        return att, def_

    # ──────────────────────────────────────────────────────────
    #  Liga-átlagok
    # ──────────────────────────────────────────────────────────

    def _get_league_means(
        self,
        season: str,
        up_to_date: str | None,
    ) -> tuple[float, float]:
        """
        Exponenciálisan súlyozott liga-átlagot számít.
        Ha kevés meccs áll rendelkezésre, az előző szezon adataival keveri.
        """
        query = f"SELECT Date, FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{season}'"
        if up_to_date:
            query += f" AND Date < '{up_to_date}'"  
        df = self.db.execute_query(query)

        if df.empty:
            return self._prev_season_means(season)

        df       = df.copy()
        df["Date"]   = pd.to_datetime(df["Date"])
        ref_date     = pd.to_datetime(up_to_date) if up_to_date else df["Date"].max()
        df["weight"] = np.exp(-self.alpha * (ref_date - df["Date"]).dt.days)

        # xG-oszlopot csak akkor használjuk, ha a sorok többségében (>50%) van adat.
        h_col  = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
        a_col  = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"
        w_sum  = df["weight"].sum()
        curr_h = float((df[h_col] * df["weight"]).sum() / w_sum)
        curr_a = float((df[a_col] * df["weight"]).sum() / w_sum)

        if len(df) >= MIN_MATCHES_BLEND:
            return curr_h, curr_a

        # Kevés adat: az előző szezonnal keverve
        prev_h, prev_a = self._prev_season_means(season)
        w_curr = min(len(df) / 10.0, 1.0)
        w_prev = 1.0 - w_curr
        return (
            round(w_curr * curr_h + w_prev * prev_h, 4),
            round(w_curr * curr_a + w_prev * prev_a, 4),
        )

    def _prev_season_means(self, current_season: str) -> tuple[float, float]:
        """Az előző szezon átlagos hazai/vendég gólszámát adja vissza."""
        try:
            parts       = current_season.split("/")
            prev_season = f"{int(parts[0]) - 1}/{int(parts[1]) - 1}"
            df = self.db.execute_query(
                f"SELECT FTHG, FTAG, HxG, AxG FROM matches WHERE Season = '{prev_season}'"
            )
            if not df.empty:
                # xG-oszlopot csak akkor használjuk, ha a sorok többségében (>50%) van adat.
                h_col = "HxG" if df["HxG"].notnull().mean() > 0.5 else "FTHG"
                a_col = "AxG" if df["AxG"].notnull().mean() > 0.5 else "FTAG"
                return float(df[h_col].mean()), float(df[a_col].mean())
        except Exception:
            pass
        return LEAGUE_FALLBACK_H, LEAGUE_FALLBACK_A