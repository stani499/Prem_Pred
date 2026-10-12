"""app.py  Premier League Predikciós Rendszer"""
import os, json, datetime, threading, time, logging
import pandas as pd
import streamlit as st
import copy
import hmac
from collections import defaultdict
from sklearn.utils.validation import check_is_fitted
from database import DataLayer, get_current_season, SEASON_START_MONTH
from predictor import PredictionEngine
from src.competition import render_competition_tab, calculate_points
from view.ui_components import (
    inject_css, file_to_b64, logo_b64, logo_img_tag,
    render_header, render_sidebar_profile, render_profile_card,
    render_stat_cards, render_standings_table,render_tipping_match_card, 
    render_prediction_header,render_tipped_badge, render_round_info, 
    render_filter_label, render_form_box, render_h2h_row, 
    render_fixture_summary, render_credit_box,render_history_entry,
   
)

st.set_page_config(page_title="Premier League · Predikciós Rendszer", page_icon="⚽",
                   layout="wide", initial_sidebar_state="collapsed")
inject_css()

MEROZESEK_FAJL = "data/fixtures_2627.json"
KIMENETELEK = {'H': 'Hazai győzelem', 'D': 'Döntetlen', 'A': 'Vendég győzelem'}


def _load_admin_password() -> str:
    """Admin jelszó: ADMIN_PASSWORD környezeti változó, vagy .streamlit/secrets.toml [admin] password.
    Ha egyik sincs beállítva, üres stringet ad vissza -> az admin belépés tiltott (biztonságos alapértelmezés)."""
    env_pw = os.environ.get("ADMIN_PASSWORD", "")
    if env_pw:
        return env_pw
    try:
        return str(st.secrets.get("admin", {}).get("password", ""))
    except Exception:
        return ""

_ADMIN_PW = _load_admin_password()

# ── DB + Predictor (cache_resource = singleton) 
@st.cache_resource
def adatbazis_lekerese(): return DataLayer()
@st.cache_resource
def elorejelzo_lekerese(): return PredictionEngine(adatbazis_lekerese())

db        = adatbazis_lekerese()
predictor = elorejelzo_lekerese()

AUTO_REFRESH_HOURS   = 6
AUTO_REFRESH_SECONDS = AUTO_REFRESH_HOURS * 3600

# ── Háttér auto-frissítő ──────────────────────────────────────────────────────────────────────────
RETRAIN_INTERVAL_HOURS = 24   # modell-újratanítás max 1×/nap, ha érkezett új meccs

@st.cache_resource
def _get_refresh_state() -> dict:
    return {
        "running":          False,
        "last_ok":          None,
        "last_error":       None,
        "thread":           None,
        "last_retrain":     None,   # mikor tanítottuk utoljára a modelleket
        "last_weights_opt": None,   # mikor futott utoljára optimize_hybrid_weights()
        "_lock":            threading.Lock(),   # kizárólagos futtatás (a teljes frissítés alatt tartva)
        "_flag_lock":       threading.Lock(),   # csak a jelzőbitekhez, rövid ideig tartva (a UI nem blokkolódik)
    }

def _do_refresh(state: dict, force_retrain: bool = False, force_weights: bool = False) -> None:
    """Háromszintű frissítés: adatok, modellek (kiértékelés -> súlyok -> éles újratanítás).
    A tanítás háttérpéldányokon fut, a model_lock-ot csak a végén az atomi csere idejére tartjuk."""
    lock: threading.Lock = state["_lock"]
    if not lock.acquire(blocking=False):
        print("[AutoRefresh] Kihagyva, másik session már futtatja.")
        return
    
    state["running"]    = True
    state["last_error"] = None
    try:
        now = datetime.datetime.now()

        # ── 1. Adatfrissítés ──────────────────────────────────────────────
        new_matches = db.update_data()
        got_new = bool(new_matches)
        predictor.full_refresh()
        print(f"[AutoRefresh] Adatfrissítés kész. Új meccs: {got_new}")

        # ── 2. Modell-újratanítás és Súlyoptimalizálás ───────────────────
        hours_since_retrain = float("inf")
        if state["last_retrain"]:
            hours_since_retrain = (now - state["last_retrain"]).total_seconds() / 3600

        try:
            check_is_fitted(predictor.xgb.scaler)
            models_ready = predictor.xgb.xgb_model is not None and predictor.logistic.model is not None
        except Exception:
            models_ready = False

        should_retrain = (
            force_retrain
            or force_weights
            or not models_ready
            or (got_new and hours_since_retrain >= RETRAIN_INTERVAL_HOURS)
        )

        if should_retrain:
            print("[AutoRefresh] Modellek tanítása háttérpéldányokon 80/10/10 felosztással...")
            
            predictor.retrain(optimize_weights=force_weights)
            state["last_retrain"] = now
            if force_weights:
                state["last_weights_opt"] = now
                print("[AutoRefresh] Súlyoptimalizálás és éles újratanítás kész.")

        # A jelzőbitek a rövid ideig tartott _flag_lock alatt íródnak (a UI szál ugyanezzel olvassa őket)
        with state["_flag_lock"]:
            state["last_ok"]           = now
            state["needs_cache_clear"] = True
            state["needs_rerun"]       = True
        print(f"[AutoRefresh] OK {now.strftime('%Y-%m-%d %H:%M')}")

    except Exception as e:
        state["last_error"] = str(e)
        print(f"[AutoRefresh] HIBA: {e}")
    finally:
        state["running"] = False
        lock.release()

def _refresh_loop(state: dict, interval_sec: int) -> None:
    time.sleep(120)
    while True:
        try:
            if not state["running"]:
                _do_refresh(state, force_retrain=False, force_weights=False)
        except Exception:
            # A háttérszál egyetlen váratlan hiba miatt sem állhat le
            logging.exception("[AutoRefresh] váratlan hiba a frissítő ciklusban")
        time.sleep(interval_sec)

@st.cache_resource
def _start_background_refresh() -> dict:
    state  = _get_refresh_state()
    thread = threading.Thread(
        target=_refresh_loop,
        args=(state, AUTO_REFRESH_SECONDS),
        daemon=True,
        name="AutoRefreshThread",
    )
    thread.start()
    state["thread"] = thread
    print(f"[AutoRefresh] Elindult ({AUTO_REFRESH_HOURS}h, első futás: 2 perc múlva)")
    return state

_refresh_state = _start_background_refresh()


# Admin műveletek: (gomb felirat, spinner szöveg, siker-üzenet, _do_refresh paraméterek, gomb típusa)
ADMIN_ACTIONS = [
    ("🔄 Adatfrissítés (gyors)", "⏳ Adatok frissítése folyamatban...",
     "✅ Adatok frissítve! (Modellek érintetlenek.)",
     {"force_retrain": False, "force_weights": False}, "secondary"),
    ("🧠 Adatfrissítés + Modellek újratanítása", "⏳ Frissítés + újratanítás folyamatban... (~5-10 perc)",
     "✅ Kész! Adatok + modellek frissítve.",
     {"force_retrain": True, "force_weights": False}, "primary"),
    ("⚙️ Teljes újratanítás + Súlyoptimalizálás", "⏳ Teljes frissítés folyamatban... (türelem!)",
     "✅ Teljes frissítés kész! Hibrid súlyok optimalizálva.",
     {"force_retrain": True, "force_weights": True}, "secondary"),
]


def _run_admin_action(spinner_msg: str, ok_msg: str, **refresh_kwargs) -> None:
    """Lefuttat egy admin frissítést, az eredményt session_state-be teszi, majd újrarajzol."""
    with st.spinner(spinner_msg):
        _do_refresh(_refresh_state, **refresh_kwargs)
    err = _refresh_state.get("last_error")
    st.session_state.admin_msg = ("error", f"❌ Hiba: {err}") if err else ("success", ok_msg)
    st.rerun()


def _season_slug(date_iso: str) -> str:
    """'2026-08-22' -> '2627': a PL-szezon rövid azonosítója a dátumból (a szezon augusztusban kezdődik).
    Érvénytelen dátumra üres stringet ad."""
    try:
        d = datetime.date.fromisoformat(str(date_iso)[:10])
    except ValueError:
        return ""
    start = d.year if d.month >= SEASON_START_MONTH else d.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


# ── Menetrend betöltése ──
@st.cache_data(ttl=300, show_spinner=False)
def _load_upcoming_fixtures(team_mapping_items: tuple) -> tuple[list, str]:
    team_mapping = dict(team_mapping_items)
    
    if not os.path.exists(MEROZESEK_FAJL):
        return [], "Fájl nem található"
    
    try:
        with open(MEROZESEK_FAJL, encoding='utf-8') as f:
            data = json.load(f)
        raw_fixtures = data if isinstance(data, list) else data.get('fixtures', [])

        today_str = datetime.date.today().isoformat() 
        clean = []
        
        for fx in raw_fixtures:
            # 1. Dátum normalizálás
            raw_date = str(fx.get('Date', fx.get('date', '')))
            date_part = raw_date.split(' ')[0] if raw_date else ''
            
            if '/' in date_part:
                _p = date_part.split('/')
                if len(_p) == 3:
                    date_part = "-".join([_p[2], _p[1], _p[0]])
            
                
            # 2. Forduló és Nevek javítása
            raw_round = fx.get('Round Number', fx.get('round', 1))
            try: round_num = int(raw_round)
            except (ValueError, TypeError): round_num = 1
            
            raw_home = fx.get('Home Team', fx.get('home', ''))
            raw_away = fx.get('Away Team', fx.get('away', ''))
            
            home = team_mapping.get(raw_home, raw_home)
            away = team_mapping.get(raw_away, raw_away)

            # 3. Azonosító: a meccssorszám csak egy szezonon belül egyedi (1-380), ezért szezon-előtagot kap
            #    (pl. "2627-5"), különben a következő szezon fájlja ütközne a korábbi tippek azonosítóival.
            #    A sorszám (és nem a dátum) az alap, így egy elhalasztott meccs tippje is megmarad.
            match_no = str(fx.get('Match Number', fx.get('id', ''))).strip()
            slug     = _season_slug(date_part)
            fid      = f"{slug}-{match_no}" if (match_no and slug) else f"{date_part}_{home}_{away}"

            # 4. Kártya mentése
            fx_data = {
                'id':    fid,
                'date':  date_part,
                'home':  home,
                'away':  away,
                'round': round_num,
            }
            clean.append(fx_data)
            
        return clean, "Betöltve"
    except Exception as e:
        return [], str(e)


def get_fixtures() -> tuple[list, str]:
    return _load_upcoming_fixtures(tuple(db.team_mapping.items()))


def _safe_predict(home, away, algorithm, date):
    try:
        return predictor.get_prediction(home, away, algorithm=algorithm, prediction_date=date)
    except Exception:
        # A UI nem dőlhet el, de a hiba nem tűnhet el nyomtalanul (pl. adatbázishiba)
        logging.exception("Predikció sikertelen: %s vs %s (%s)", home, away, algorithm)
        return None

def _na_safe(v, default=""):
    """pd.NA / None biztos string konverzió."""
    return default if pd.isna(v) or str(v) == "<NA>" else str(v)   

# ── Profil ──
_DEFAULT_PROFILE = {
    "username": "PL_Analyst", "user_level": 1, "user_xp": 0,
    "correct_tips": 0, "total_tips": 0, "max_streak": 0,
    "current_streak": 0, "beat_computer": 0, "credits": 0, "history": []
}
_PROFILE_USERNAME = "PL_Analyst"



def load_profile() -> dict:
    try:
        df = db.execute_query("SELECT * FROM user_profile WHERE username = ? LIMIT 1", [_PROFILE_USERNAME])
        
        if not df.empty:
            row = df.iloc[0].to_dict()
            
            def _safe_int(v, default=0):
                if v is None or v is pd.NA: return default
                try: return int(v)
                except (TypeError, ValueError): return default
                
            def _safe_str(v, default=""):
                if v is None or v is pd.NA: return default
                return str(v)
                
            p = copy.deepcopy(_DEFAULT_PROFILE)
            p["username"] = _safe_str(row.get("username"), _DEFAULT_PROFILE["username"])
            p["history"]  = json.loads(_safe_str(row.get("history_json"), "[]") or "[]")

            # Migráció: a régi, csak meccssorszámos fixture_id-k ("5") szezon-előtagot kapnak ("2627-5"),
            # a tipp dátumából származtatva. Így a korábbi tippek az új azonosítókkal is egyeznek.
            for h in p["history"]:
                old_id = str(h.get("fixture_id", ""))
                if old_id.isdigit():
                    slug = _season_slug(h.get("date", ""))
                    if slug:
                        h["fixture_id"] = f"{slug}-{old_id}"

            for key in ["user_level", "user_xp", "correct_tips", "total_tips", "max_streak", "current_streak", "beat_computer", "credits"]:
                p[key] = _safe_int(row.get(key), _DEFAULT_PROFILE[key])
                
            return p
            
    except Exception as e:
        print(f"⚠️ load_profile hiba: {e}")

    # Nincs mentett profil: mélymásolat, hogy sose legyen None.
    return copy.deepcopy(_DEFAULT_PROFILE)
        


def save_profile(p: dict):
    try:
        history_json = json.dumps(p.get("history", []), ensure_ascii=False)
        
        params = [
            _PROFILE_USERNAME,
            int(p.get("user_level",     1)), 
            int(p.get("user_xp",        0)),
            int(p.get("correct_tips",   0)), 
            int(p.get("total_tips",     0)),
            int(p.get("max_streak",     0)), 
            int(p.get("current_streak", 0)),
            int(p.get("beat_computer",  0)), 
            int(p.get("credits",        0)),
            history_json,
        ]
        
        with db.lock:
            exists = db.con.execute(
                "SELECT COUNT(*) FROM user_profile WHERE username = ?", [_PROFILE_USERNAME]
            ).fetchone()[0]
            
            if exists:
                db.con.execute("""
                    UPDATE user_profile SET
                        user_level=?, user_xp=?, correct_tips=?, total_tips=?,
                        max_streak=?, current_streak=?, beat_computer=?, credits=?, history_json=?
                    WHERE username=?
                """, params[1:] + [params[0]])
            else:
                db.con.execute("""
                    INSERT INTO user_profile
                        (username, user_level, user_xp, correct_tips, total_tips,
                         max_streak, current_streak, beat_computer, credits, history_json)
                    VALUES (?,?,?,?,?,?,?,?,?,?)
                """, params)
                
    except Exception as e:
        print(f"⚠️ save_profile hiba az adatbázis mentésnél: {e}")

def get_req_xp(level: int) -> int:
    return 1000 + ((level - 1) // 10) * 200

def add_xp(prof: dict, n: int):
    prof["user_xp"] += n
    req = get_req_xp(prof["user_level"])
    while prof["user_xp"] >= req:
        prof["user_xp"] -= req
        prof["user_level"] += 1
        st.balloons()
        req = get_req_xp(prof["user_level"])

def computer_pick(res: dict) -> str:
    p = {'Hazai győzelem': res['home_win_prob'], 'Döntetlen': res['draw_prob'],
         'Vendég győzelem': res['away_win_prob']}
    return max(p, key=p.get)

if "profile" not in st.session_state:
    st.session_state.profile = load_profile()
prof = st.session_state.profile

# ── Sidebar ──
with st.sidebar:
    b = file_to_b64("kepek/logo2.png")
    st.markdown(
        f'<div style="text-align:center;margin-bottom:8px;">'
        f'<img src="data:image/png;base64,{b}" style="width:360px;"></div>' if b
        else '<div style="text-align:center;font-size:40px;margin-bottom:8px;">⚽</div>',
        unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:#6c3fc5;font-weight:700;font-size:12px;'
                'letter-spacing:2px;text-transform:uppercase;margin-bottom:20px;">Predikciós Rendszer</p>',
                unsafe_allow_html=True)
    st.divider()
    render_sidebar_profile(prof)

    with st.expander("🔐 Admin felület"):
        pw = st.text_input("Jelszó:", type="password")
        if "admin_msg" in st.session_state:
            kind, msg = st.session_state.pop("admin_msg")
            getattr(st, kind)(msg)

        if _ADMIN_PW and hmac.compare_digest(pw.encode(), _ADMIN_PW.encode()):
            st.success("Admin belépés sikeres!")
            st.divider()
            st.markdown("### ⚙️ Rendszer Karbantartás")

            for label, spinner_msg, ok_msg, kwargs, btn_type in ADMIN_ACTIONS:
                if st.button(label, use_container_width=True, type=btn_type):
                    _run_admin_action(spinner_msg, ok_msg, **kwargs)


            if st.button("💰 +50 Kredit (Teszt)"):
                st.session_state.profile["credits"] = st.session_state.profile.get("credits", 0) + 50
                save_profile(st.session_state.profile)
                st.session_state.admin_msg = ("success", "50 Kredit hozzáadva!")
                st.rerun()
    

            st.divider()
            st.markdown("#### Automatikus frissítő állapota")
            rs = _refresh_state
            if rs.get("running"):
                st.info("⏳ Háttérfrissítés folyamatban...")
            elif rs.get("last_ok"):
                st.success(f"✅ Utolsó adatfrissítés: {rs['last_ok'].strftime('%Y-%m-%d %H:%M')}")
            else:
                st.warning("Még nem futott le automatikus frissítés.")
            if rs.get("last_retrain"):
                st.caption(f"🧠 Utolsó modell-újratanítás: {rs['last_retrain'].strftime('%Y-%m-%d %H:%M')}")
            else:
                st.caption("🧠 Modellek: még nem tanítva manuálisan")
            if rs.get("last_weights_opt"):
                st.caption(f"⚖️ Utolsó súlyoptimalizálás: {rs['last_weights_opt'].strftime('%Y-%m-%d %H:%M')}")
            else:
                st.caption("⚖️ Súlyoptimalizálás: még nem futott")
            if rs.get("last_error"):
                st.error(f"❌ Utolsó hiba: {rs['last_error']}")
            st.caption(f"🕐 Automatikus adatfrissítés: {AUTO_REFRESH_HOURS} óránként | Modell-újratanítás: max {RETRAIN_INTERVAL_HOURS}h-nként (ha új meccs érkezett)")

# ── Háttérfrissítés utáni cache-törlés és automatikus rerun ──
# Ha a háttérszál lefutott, a needs_cache_clear flag jelzi hogy a főszálnak
# kell törölnie a cache-t (st.cache_data.clear() nem hívható háttérszálból).
_rs_lock = _refresh_state.setdefault("_flag_lock", threading.Lock())   # NEM a hosszan tartott "_lock" – különben minden oldalbetöltés megvárná a frissítést
with _rs_lock:
    _needs_cache = _refresh_state.get("needs_cache_clear", False)
    _needs_rerun = _refresh_state.get("needs_rerun", False)
    _last_bg_refresh = _refresh_state.get("last_ok")
    if _needs_cache:
        _refresh_state["needs_cache_clear"] = False
if _needs_cache:
    st.cache_data.clear()

_session_saw_refresh = st.session_state.get("_last_seen_refresh")
if (
    _needs_rerun
    and _last_bg_refresh is not None
    and _last_bg_refresh != _session_saw_refresh
):
    st.session_state["_last_seen_refresh"] = _last_bg_refresh
    with _rs_lock:
        _refresh_state["needs_rerun"] = False
    st.rerun()

@st.cache_data(ttl=300, show_spinner=False)
def _get_recent_results_for_evaluation():
    """Gyorsítótárazott lekérdezés a kiértékelés felgyorsításához."""
    return db.execute_query("""
        SELECT HomeTeam, AwayTeam, CAST(Date AS TEXT) AS Date,
               FTHG, FTAG, FTR FROM matches
        WHERE FTR IS NOT NULL
        ORDER BY Date DESC LIMIT 2000
    """)

def _evaluate_pending_tips():
    fixtures_all, _ = get_fixtures()
    done_map = {}
    try:
        _db_results = _get_recent_results_for_evaluation()
        for _, _row in _db_results.iterrows():
            _home = str(_row["HomeTeam"]); _away = str(_row["AwayTeam"])
            _date = str(_row["Date"])[:10]
            _home_m = db.team_mapping.get(_home, _home)
            _away_m = db.team_mapping.get(_away, _away)
            _entry = {
                "home": _home, "away": _away, "date": _date,
                "is_result": True,
                "home_goals": int(_row["FTHG"]),
                "away_goals": int(_row["FTAG"]),
                "result": KIMENETELEK.get(str(_row["FTR"]), ""),
            }
            done_map.setdefault((_home,   _away,   _date), _entry)
            done_map.setdefault((_home_m, _away_m, _date), {**_entry, "home": _home_m, "away": _away_m})

    except Exception as _e:
        logging.debug("[evaluate] DB done_map hiba: %s", _e)

    # date_index: dátum → [(home, away, entry), ...] – az O(n²) keresés helyett O(1) bucket lookup
    date_index: dict[str, list] = defaultdict(list)
    for (mh, ma, md), entry in done_map.items():
        date_index[md].append((mh, ma, entry))

    changed = False


    for h in prof["history"]:
        if _na_safe(h.get("status"), "⏳ Függőben") != "⏳ Függőben": continue
        try: home, away = _na_safe(h.get("match", "")).split(" vs ", 1)
        except ValueError: continue

        # 1. Pontos egyezés
        fx = done_map.get((home, away, h["date"]))

        # 2. Fallback: ±2 napos dátum tolerancia + pontos (normalizált) névegyezés
        if not fx:
            try:
                base_date = datetime.date.fromisoformat(h["date"])
            except (ValueError, KeyError):
                continue
            home_m = db.team_mapping.get(home, home)
            away_m = db.team_mapping.get(away, away)
            for delta in (0, 1, -1, 2, -2):
                check_date = (base_date + datetime.timedelta(days=delta)).isoformat()
                for (mh, ma, candidate) in date_index.get(check_date, []):
                    h_match = mh in (home, home_m)
                    a_match = ma in (away, away_m)
                    if h_match and a_match:
                        fx = candidate
                        break
                if fx:
                    break

        if not fx: continue

        _raw_result  = fx['result']
        actual       = KIMENETELEK.get(_raw_result, _raw_result)
        actual_score = f"{fx['home_goals']}-{fx['away_goals']}"
        try:
            actual_btts = "Igen" if (int(fx['home_goals']) > 0 and int(fx['away_goals']) > 0) else "Nem"
        except (TypeError, ValueError):
            actual_btts = ""

        h["real_result"] = actual
        h["real_score"]  = actual_score
        h["real_btts"]   = actual_btts

        u_result  = calculate_points(h.get("user_tip",""), actual, h.get("score_tip",""), actual_score, h.get("btts_tip",""), actual_btts)
        _c_score = h.get("computer_score_tip","") or ""
        if "-" not in _c_score: _c_score = ""
        _c_btts = h.get("computer_btts_tip","") or ""
        if not _c_btts and "-" in _c_score:
            try:
                _cp = _c_score.split("-")
                _c_btts = "Igen" if int(_cp[0]) > 0 and int(_cp[1]) > 0 else "Nem"
            except (ValueError, IndexError):
                _c_btts = ""
        c_result  = calculate_points(h.get("computer_tip",""), actual, _c_score, actual_score, _c_btts, actual_btts)
        user_pts  = u_result["points"]
        comp_pts  = c_result["points"]

        h["user_points"]       = user_pts
        h["computer_points"]   = comp_pts
        h["user_btts_correct"] = u_result.get("btts_correct", False)
        h["ai_btts_correct"]   = c_result.get("btts_correct", False)
        h["u_result"] = {"exact_score": u_result.get("exact_score", False)}
        h["c_result"] = {"exact_score": c_result.get("exact_score", False)}
        h["computer_btts_tip"] = _c_btts

        is_correct = u_result["outcome_correct"]
        ai_correct = c_result["outcome_correct"]
        if is_correct:
            prof["correct_tips"]   += 1
            prof["current_streak"] += 1
            prof["max_streak"] = max(prof["max_streak"], prof["current_streak"])
            if not ai_correct:
                prof["beat_computer"] = prof.get("beat_computer", 0) + 1
        else:
            prof["current_streak"] = 0

        xp_earned = 50 + (user_pts * 40)
        add_xp(prof, xp_earned)

        credits_earned = 0
        if is_correct:                      credits_earned += 3
        if u_result.get("exact_score"):     credits_earned += 5
        if u_result.get("btts_correct"):    credits_earned += 1
        prof["credits"] = prof.get("credits", 0) + credits_earned
        h["credits_earned"] = credits_earned

        extras = []
        if u_result.get("exact_score"):  extras.append("🎯 Pontos végeredmény!")
        if u_result.get("btts_correct"): extras.append("🤝 BTTS eltalálva!")
        extra_str = " · ".join(extras)
        h["status"] = f"✅ Befejezett (+{user_pts} Pont)" + (f" · {extra_str}" if extra_str else "") if user_pts > 0 else "❌ Befejezett (0 Pont)"
        h["xp"]     = f"+{xp_earned} XP"
        changed     = True

    if changed:
        save_profile(prof)
        st.session_state["_tips_evaluated"] =   True

# ── Fejléc + Fülek ──
render_header()
_evaluate_pending_tips()
# Rerun itt, a tabs() ELŐTT, hogy a megszakítás ne hagyjon fél-renderelt UI-t
if st.session_state.pop("_tips_evaluated", False):
    st.rerun()
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "⚔️ Verseny", "🎯 Tippjáték", "📊 Egymás elleni",
    "📅 Meccsek,Eredmények", "📋 Tabella", "👤 Profil & Napló",
])

# ── Tab 1: Verseny ──
with tab1:
    render_competition_tab(prof)

# ── Tab 2: Tippjáték (fordulónkénti master-detail) ──
@st.fragment
def render_tab2():
    fixtures_all, _ = get_fixtures()
    upcoming_all = sorted(fixtures_all, key=lambda f: f['date'])
    if "t2_selected_id" not in st.session_state:
        st.session_state.t2_selected_id = None

    # tipped_ids egyszer számolódik ki az egész Tab 2-re (lista + részletes nézet)
    _tipped_ids = {h.get("fixture_id") for h in prof.get("history", [])}

    if st.session_state.t2_selected_id is None:
        st.markdown(
            '<div class="fixtures-header">🔮 Következő Mérkőzések</div>'
            '<div class="fixtures-sub">Válassz fordulót, majd kattints egy mérkőzésre az elemzéshez és tippeléshez.</div>',
            unsafe_allow_html=True)

        if not upcoming_all:
            st.info("ℹ️ Nincs betöltött jövőbeli mérkőzés. Ellenőrizd a fixtures_2627.json fájlt.")
        else:
            all_rounds = sorted({f['round'] for f in fixtures_all})
            # Soron következő forduló: dátum alapján, session state-től függetlenül
            _today_str  = datetime.date.today().isoformat()
            _next_fx    = next((f for f in upcoming_all if f['date'] >= _today_str), None)
            _next_round = _next_fx['round'] if _next_fx else (all_rounds[0] if all_rounds else 1)
            
            # Csak az aktuális és a jövőbeli fordulók
            rounds = [r for r in all_rounds if r >= _next_round]
            
            # Biztonsági ellenőrzés: ha a session state-ben ragadt régi forduló van, nullázzuk
            if "tip_round" not in st.session_state or st.session_state.get("tip_round_auto") or st.session_state.tip_round not in rounds:
                st.session_state.tip_round = _next_round
                st.session_state.tip_round_auto = True

            rc1, rc2 = st.columns([1, 3], gap="medium")
            with rc1:
                sel_round = st.selectbox(
                    "Forduló", rounds,
                    index=rounds.index(st.session_state.tip_round) if st.session_state.tip_round in rounds else 0,
                    format_func=lambda r: f"{r}. forduló",
                    label_visibility="collapsed", key="tip_round_select"
                )
                if sel_round != st.session_state.tip_round:
                    st.session_state.tip_round = sel_round
                    st.session_state.tip_round_auto = False

            round_fx = [f for f in fixtures_all if f['round'] == sel_round]
            with rc2:
                render_round_info(sel_round, len(round_fx))

            tipped_ids = _tipped_ids

            for i in range(0, len(round_fx), 2):
                cols = st.columns(2, gap="medium")
                for j, col in enumerate(cols):
                    if i + j >= len(round_fx): break
                    fx  = round_fx[i + j]
                    raw_date = str(fx['date']).split(' ')[0]
                    if '/' in raw_date:
                        parts = raw_date.split('/')
                        if len(parts) == 3 and len(parts[2]) == 4:
                            raw_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
                    fx['date'] = raw_date
                    fid = fx.get('id', f"{fx['date']}_{fx['home']}_{fx['away']}")
                    is_tipped = fid in tipped_ids

                    h_b64 = logo_b64(fx['home'])
                    a_b64 = logo_b64(fx['away'])

                    with col:
                        date_str, time_str = fx['date'], fx.get('time', '') or ''
                        h_logo_html = (
                            f'<img src="data:image/png;base64,{h_b64}" style="width:60px;height:60px;object-fit:contain;display:block;">'
                            if h_b64 else '<span style="font-size:36px;">⚽</span>'
                        )
                        a_logo_html = (
                            f'<img src="data:image/png;base64,{a_b64}" style="width:60px;height:60px;object-fit:contain;display:block;">'
                            if a_b64 else '<span style="font-size:36px;">⚽</span>'
                        )
                        
                        is_past = fx['date'] <= _today_str  # meccsnap = zárt (napi pontosságú zárás)
                        tipped_badge_html = render_tipped_badge(is_tipped, small=False, is_past=is_past)
                        
                        if is_tipped:
                            btn_label = "✅ Tippelve · Részletek"
                        elif is_past:
                            btn_label = "🔒 Lezárva · Adatok"
                        else:
                            btn_label = "🔮 Elemzés & Tippelés"
                            
                        render_prediction_header(
                            fid=fid, date_str=date_str, time_str=time_str,
                            tipped_badge_html=tipped_badge_html,
                            h_logo_html=h_logo_html, home_team=fx['home'],
                            a_logo_html=a_logo_html, away_team=fx['away'],
                            btn_label=btn_label,
                        )

                        def open_match(match_id):
                            st.session_state.t2_selected_id = match_id

                        st.button(btn_label, key=f"tip_open_{fid}", use_container_width=True, on_click=open_match, args=(fid,))

    else:
        fid = st.session_state.t2_selected_id
        fx  = next(
            (f for f in upcoming_all if f.get('id', f"{f['date']}_{f['home']}_{f['away']}") == fid),
            None
        )
        def close_match():
            st.session_state.t2_selected_id = None

        st.button("⬅️ Vissza a mérkőzésekhez", type="primary", on_click=close_match)

        if fx:
            is_tipped = fid in _tipped_ids

            if not is_tipped:
                res = _safe_predict(fx['home'], fx['away'], algorithm="Hibrid (Profi)", date=fx['date'])
                cp  = computer_pick(res) if res else None
            else:
                res, cp = None, None

            def make_submit(fx=fx, fid=fid, cp=cp, res=res, _algo="Hibrid (Profi)"):
                def on_submit(outcome, score, btts):
                    # Szerver oldali védelem: a UI-n kívül sem fogadunk el tippet a meccsnapon vagy utána.
                    if str(fx["date"])[:10] <= datetime.date.today().isoformat():
                        return
                    comp_score = "1-0"
                    btts_yes_prob = 50.0
                    if res and res.get("extended"):
                        if res["extended"].get("top_scores"):
                            comp_score = res["extended"]["top_scores"][0]["score"]
                        btts_yes_prob = float(res["extended"].get("btts_yes", 50.0))
                    # A modell tényleges btts_yes valószínűsége dönt.
                    comp_btts = "Igen" if btts_yes_prob >= 50.0 else "Nem"
                    prof["total_tips"] += 1
                    prof["history"].insert(0, {
                        "date": fx["date"], "match": f"{fx['home']} vs {fx['away']}",
                        "algorithm": _algo, "user_tip": outcome,
                        "score_tip": score, "computer_tip": cp or "N/A",
                        "computer_score_tip": comp_score, "btts_tip": btts,
                        "computer_btts_tip": comp_btts,
                        "real_result": "Még nincs lejátszva", "status": "⏳ Függőben",
                        "fixture_id": fid,
                    })
                    save_profile(prof)
                    st.session_state.t2_selected_id = None
                return on_submit

            render_tipping_match_card(
                fx=fx, res=res, is_tipped=is_tipped,
                form_key=f"tip_form_{fid}", on_submit=make_submit(),
                prof=prof, save_profile_func=save_profile,
                predictor=predictor,
            )

with tab2:
    render_tab2()

# ── Tab 3: Csapat Elemző ──
with tab3:
    st.markdown(
        '<p style="font-family:Space Grotesk,sans-serif;font-size:22px;font-weight:700;'
        'color:#fff;margin-bottom:4px;">📋 Csapat Elemző</p>'
        '<p style="color:#7766aa;font-size:13px;margin-bottom:20px;">'
        'Forma, statisztikák és egymás elleni mérleg részletesen.</p>',
        unsafe_allow_html=True)

    try:
        df_teams = db.execute_query("""
            SELECT DISTINCT HomeTeam AS team_name FROM matches
            UNION SELECT team_name FROM league_standings
        """)
        all_teams_t3 = sorted(df_teams["team_name"].dropna().tolist())
    except Exception:
        all_teams_t3 = []

    if not all_teams_t3:
        st.warning("⚠️ Nincs csapatadatt — frissítsd az adatbázist.")
    else:
        try:
            seasons_t3 = db.execute_query("SELECT DISTINCT Season FROM matches ORDER BY Season DESC")["Season"].tolist()
        except Exception:
            seasons_t3 = ["2025/2026", "2024/2025", "2023/2024", "2022/2023", "2021/2022", "2020/2021"]

        tc1, tc2, tc3 = st.columns([2, 2, 1.5], gap="medium")
        with tc1: t3_team1  = st.selectbox("🏠 Csapat 1", all_teams_t3, key="t3_team1")
        with tc2: t3_team2  = st.selectbox("✈️ Csapat 2 (H2H-hoz)", ["—"] + [t for t in all_teams_t3 if t != t3_team1], key="t3_team2")
        with tc3: t3_season = st.selectbox("📅 Szezon", seasons_t3, key="t3_season")
        st.markdown("<br>", unsafe_allow_html=True)

        def get_form(team, season, n=10):
            df = db.execute_query("""
                SELECT FTR, HomeTeam FROM matches
                WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?
                ORDER BY Date DESC LIMIT ?
            """, [team, team, season, int(n)])
            results = []
            for _, r in df.iterrows():
                is_home = r["HomeTeam"] == team
                if r["FTR"] == "D": results.append("D")
                elif (is_home and r["FTR"] == "H") or (not is_home and r["FTR"] == "A"): results.append("W")
                else: results.append("L")
            return results



        def get_team_stats(team, season):
            df = db.execute_query("""
                SELECT HomeTeam, AwayTeam, FTHG, FTAG, FTR
                FROM matches WHERE (HomeTeam = ? OR AwayTeam = ?) AND Season = ?
            """, [team, team, season])
            
            if df.empty: return None
            
            played = len(df)
            won  = sum(1 for _, r in df.iterrows() if (r["HomeTeam"]==team and r["FTR"]=="H") or (r["AwayTeam"]==team and r["FTR"]=="A"))
            drew = sum(1 for _, r in df.iterrows() if r["FTR"]=="D")
            lost = played - won - drew
            gf = sum(r["FTHG"] if r["HomeTeam"]==team else r["FTAG"] for _, r in df.iterrows())
            ga = sum(r["FTAG"] if r["HomeTeam"]==team else r["FTHG"] for _, r in df.iterrows())
            
            return {
                "played": played, "won": won, "drew": drew, "lost": lost,
                "gf": int(gf), "ga": int(ga), "pts": won*3+drew
            }

        form1  = get_form(t3_team1, t3_season)
        stats1 = get_team_stats(t3_team1, t3_season)
        st.markdown(f'<div class="section-title">📊 {t3_team1} — {t3_season}</div>', unsafe_allow_html=True)

        if stats1:
            for col, label, val, color in zip(
                st.columns(6),
                ["Meccs","Pont","Győz","Dönt","Veszt","Gólarány"],
                [stats1["played"], stats1["pts"], stats1["won"], stats1["drew"], stats1["lost"], f"{stats1['gf']}–{stats1['ga']}"],
                ["#c8b8ff","#f39c12","#2ecc71","#7766aa","#e74c3c","#00cec9"]
            ):
                with col:
                    st.markdown(f'<div class="stat-card"><div class="stat-label">{label}</div>'
                                f'<div class="stat-value" style="color:{color};font-size:22px;">{val}</div></div>',
                                unsafe_allow_html=True)
            render_form_box(t3_team1, form1)
        else:
            st.info(f"Nincs adat {t3_team1} csapathoz a {t3_season} szezonban.")

        if t3_team2 != "—":
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="section-title">⚔️ Egymás elleni mérleg — {t3_team1} vs {t3_team2}</div>', unsafe_allow_html=True)
            h2h_df = db.get_h2h_history(t3_team1, t3_team2, limit=10)
            if h2h_df.empty:
                st.info("Nincs egymás elleni előzmény az adatbázisban.")
            else:
                t1_w  = sum(1 for _, r in h2h_df.iterrows() if (r["HomeTeam"]==t3_team1 and r["FTR"]=="H") or (r["AwayTeam"]==t3_team1 and r["FTR"]=="A"))
                t2_w  = sum(1 for _, r in h2h_df.iterrows() if (r["HomeTeam"]==t3_team2 and r["FTR"]=="H") or (r["AwayTeam"]==t3_team2 and r["FTR"]=="A"))
                draws = sum(1 for _, r in h2h_df.iterrows() if r["FTR"]=="D")
                total = len(h2h_df)
                for col, label, val, color in zip(
                    st.columns(4),
                    [f"{t3_team1} győzelem", "Döntetlen", f"{t3_team2} győzelem", "Összesen"],
                    [t1_w, draws, t2_w, total],
                    ["#2ecc71", "#f39c12", "#e74c3c", "#c8b8ff"]
                ):
                    with col:
                        st.markdown(f'<div class="stat-card"><div class="stat-label">{label}</div>'
                                    f'<div class="stat-value" style="color:{color};font-size:26px;">{val}</div></div>',
                                    unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                for _, r in h2h_df.iterrows():
                    is_t1_home   = r["HomeTeam"] == t3_team1
                    result_color = "#2ecc71" if (is_t1_home and r["FTR"]=="H") or (not is_t1_home and r["FTR"]=="A") else ("#f39c12" if r["FTR"]=="D" else "#e74c3c")
                    result_label = "GY" if (is_t1_home and r["FTR"]=="H") or (not is_t1_home and r["FTR"]=="A") else ("D" if r["FTR"]=="D" else "V")
                    render_h2h_row(str(r["Date"])[:10], r["HomeTeam"], r["AwayTeam"], int(r["FTHG"]), int(r["FTAG"]), result_color, result_label)

# ── Tab 4: Meccsek ──
with tab4:
    st.markdown(
        '<div class="fixtures-header">📋 Lejátszandó Mérkőzések</div>'
        '<div class="fixtures-sub">Az összes közelgő mérkőzés fordulók és dátumok szerint csoportosítva.</div>',
        unsafe_allow_html=True)

    fixtures_all_t4, _ = get_fixtures()
    HU_DAYS_LOCAL = {
        "Monday":"Hétfő","Tuesday":"Kedd","Wednesday":"Szerda","Thursday":"Csütörtök",
        "Friday":"Péntek","Saturday":"Szombat","Sunday":"Vasárnap",
    }
    tipped_ids_t6 = {h.get("fixture_id") for h in prof.get("history", [])}

    upcoming_t4 = sorted(fixtures_all_t4, key=lambda f: f['date'])

    if not upcoming_t4:
        st.markdown('<div class="no-fixtures">📭 Nincs elérhető közelgő mérkőzés.<br>'
                    '<span style="font-size:13px;color:#554488;">Ellenőrizd a fixtures_2627.json fájlt.</span></div>',
                    unsafe_allow_html=True)
    else:
        all_rounds_t4 = sorted({f['round'] for f in fixtures_all_t4})
        all_teams_t4  = sorted({t for f in fixtures_all_t4 for t in (f['home'], f['away'])})

        # Soron következő forduló: legközelebbi mai vagy jövőbeli dátumú meccs fordulója
        today_str = datetime.date.today().isoformat()
        next_fx   = next((f for f in upcoming_t4 if f['date'] >= today_str), upcoming_t4[0])
        next_round = next_fx['round']

        round_options     = ["Összes"] + [f"{r}. forduló" for r in all_rounds_t4]
        next_round_label  = f"{next_round}. forduló"
        default_round_idx = round_options.index(next_round_label) if next_round_label in round_options else 0

        f1, f2, f3 = st.columns([1.5, 1.5, 3], gap="medium")
        with f1:
            render_filter_label("Forduló")
            sel_round_t4 = st.selectbox("Forduló", round_options, index=default_round_idx,
                                         label_visibility="collapsed", key="t6_round")
        with f2:
            render_filter_label("Csapat")
            sel_team_t4 = st.selectbox("Csapat", ["Összes"] + all_teams_t4,
                                        label_visibility="collapsed", key="t6_team")
        with f3:
            total_upcoming = len(upcoming_t4)
            tipped_count   = sum(1 for f in upcoming_t4
                                 if f.get('id', f"{f['date']}_{f['home']}_{f['away']}") in tipped_ids_t6)
            render_fixture_summary(total_upcoming, tipped_count)

        # Szűrés
        filtered_t4 = fixtures_all_t4
        if sel_round_t4 != "Összes":
            try:
                rnum = int(sel_round_t4.split(".")[0])
                filtered_t4 = [f for f in filtered_t4 if f['round'] == rnum]
            except (ValueError, IndexError):
                pass
        if sel_team_t4 != "Összes":
            filtered_t4 = [f for f in filtered_t4 if sel_team_t4 in (f['home'], f['away'])]

        if not filtered_t4:
            st.info("ℹ️ A szűrőknek megfelelő mérkőzés nem található.")
        else:
            def _parse_date(s):
                try: return datetime.datetime.strptime(s, "%Y-%m-%d")
                except ValueError: return datetime.datetime.min

            grouped_t4: dict[str, list] = defaultdict(list)
            for fx in filtered_t4:
                grouped_t4[fx['date']].append(fx)


            try:
                curr_season = get_current_season()
                df_results = db.execute_query(
                    "SELECT HomeTeam, AwayTeam, FTHG, FTAG FROM matches WHERE FTR IS NOT NULL AND Season = ?", 
                    [curr_season]
                )
                played_scores = {(r["HomeTeam"], r["AwayTeam"]): f"{int(r['FTHG'])}–{int(r['FTAG'])}" for _, r in df_results.iterrows()}
            except Exception:
                played_scores = {}

            # Valódi dátum alapú rendezés (nem szöveg), hogy aug ne kerüljön jan mögé
            for date_str in sorted(grouped_t4.keys(), key=_parse_date):
                day_list = grouped_t4[date_str]
                try:
                    d      = datetime.datetime.strptime(date_str, "%Y-%m-%d")
                    hu_day = HU_DAYS_LOCAL.get(d.strftime('%A'), d.strftime('%A'))
                    rnd    = day_list[0].get('round', '')
                    label  = f"{hu_day}, {d.strftime('%Y. %m. %d.')}" + (f" · {rnd}. forduló" if rnd else "")
                except Exception:
                    label = date_str

                st.markdown(f'<div class="fixture-day-label">📆 {label}</div>', unsafe_allow_html=True)
                for fx in day_list:
                    fid       = fx.get('id', f"{fx['date']}_{fx['home']}_{fx['away']}")
                    is_tipped = fid in tipped_ids_t6
                    is_past   = fx['date'] <= today_str  # Lekésve logika (meccsnap = zárt, napi pontosságú)
                    h_img     = logo_img_tag(fx['home'], 32)
                    a_img     = logo_img_tag(fx['away'], 32)
                    time_str  = fx.get('time') or '--:--'
                    tipped_badge_t6 = render_tipped_badge(is_tipped, small=True, is_past=is_past)
                    
                    # 2. Megnézzük, van-e már valós eredménye a meccsnek
                    score = played_scores.get((fx['home'], fx['away']))
                    if score:
                        # Van eredmény: az időpont helyére felirat kerül, a gólok kiemelt színnel jelennek meg
                        time_html = '<div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:2px;">Végeredmény</div>'
                        center_el = f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:22px;font-weight:800;color:#c8b8ff;line-height:1;">{score}</div>'
                    else:
                        # Ha nincs, marad a kezdési idő és a lila "VS" ikon
                        time_html = f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:13px;font-weight:700;color:#7766aa;">{time_str}</div>'
                        center_el = f'<div style="background:rgba(108,63,197,0.25);border:1px solid rgba(108,63,197,0.4);border-radius:6px;padding:2px 10px;font-weight:700;color:#9b59f5;font-size:12px;">VS</div>'

                    st.markdown(f"""
                        <div class="fixture-row">
                            <div class="fixture-team-block">{h_img}<span class="fixture-team-name">{fx['home']}</span></div>
                            <div style="display:flex;flex-direction:column;align-items:center;gap:4px;min-width:80px;">
                                {time_html}
                                {center_el}
                            </div>
                            <div class="fixture-team-block" style="justify-content:flex-end;">
                                <span class="fixture-team-name" style="text-align:right;">{fx['away']}</span>{a_img}
                            </div>
                            <div style="margin-left:16px;min-width:110px;text-align:right;">{tipped_badge_t6}</div>
                        </div>""", unsafe_allow_html=True)

# ── Tab 5: Tabella ──
with tab5:
    st.markdown('<div class="fixtures-header">📊 Premier League Rangsor</div>', unsafe_allow_html=True)
    try:
        db_seasons = db.execute_query("SELECT DISTINCT Season FROM matches ORDER BY Season DESC")["Season"].tolist()
        # Az aktuális szezon mindig legyen a listában (ha a DB még üres vagy a feed késik)
        _current_season = get_current_season()
        if _current_season not in db_seasons:
            db_seasons.insert(0, _current_season)
        seasons_t5 = db_seasons if db_seasons else [_current_season]
    except Exception:
        _cs = get_current_season()
        seasons_t5 = [_cs, "2025/2026", "2024/2025", "2023/2024", "2022/2023", "2021/2022", "2020/2021"]

    col_s1, _ = st.columns([1, 4])
    with col_s1:
        sel_season_t5 = st.selectbox("Szezon választása:", seasons_t5, index=0, key="t5_season_select")

    standings = pd.DataFrame()
    try:
        today_str = datetime.date.today().strftime("%Y-%m-%d")
        db.update_league_standings(season=sel_season_t5, up_to_date=today_str)
    except Exception as e:
        st.warning(f"⚠️ Tabella újraszámolás sikertelen ({e}), a legutóbbi mentett adatokat mutatom.")
        print(f"[Standings] update hiba: {e}")
    try:
        standings = db.execute_query(
            "SELECT * FROM league_standings WHERE season = ? ORDER BY points DESC, (gf-ga) DESC",
            [sel_season_t5]
        )
    except Exception as e:
        st.error(f"Tabella olvasási hiba: {e}")
        print(f"[Standings] olvasási hiba: {e}")

    # Ha a DB-ben még nincs adat (pl. szezon eleje, 0 meccs), üres placeholder
    if standings.empty:
        try:
            teams_in_season = db.execute_query(
                "SELECT DISTINCT HomeTeam AS t FROM matches WHERE Season = ? "
                "UNION SELECT DISTINCT AwayTeam FROM matches WHERE Season = ?",
                [sel_season_t5, sel_season_t5]
            )["t"].tolist()
        except Exception:
            teams_in_season = []
        if teams_in_season:
            standings = pd.DataFrame({
                "team_name": sorted(teams_in_season),
                "played": 0, "points": 0, "won": 0, "draw": 0, "lost": 0,
                "gf": 0, "ga": 0, "avg_goals": 0.0, "avg_5": 0.0, "avg_10": 0.0,
            })

    if standings.empty:
        st.warning(f"Nincs elérhető rangsori adat a {sel_season_t5} szezonhoz.")
    else:
        standings.index = range(1, len(standings) + 1)
        standings = standings.reset_index().rename(columns={
            "index": "Hely", "team_name": "Csapat", "points": "Pont", "played": "Meccs",
            "won": "GY", "draw": "D", "lost": "V", "gf": "RG", "ga": "KG",
        })
        
        # Logók hozzáadása 24 pixeles méretben
        standings["Logó"] = standings["Csapat"].apply(lambda t: logo_img_tag(db.team_mapping.get(t, t), size=24))
        
        gk = standings["RG"] - standings["KG"]
        standings["GK"] = gk.apply(lambda x: f"+{x}" if x > 0 else str(x))
        show_full = st.checkbox("Részletes nézet", key="standings_full")
        
        # A "Logó" oszlop beszúrása a Hely és a Csapat oszlopok közé
        cols = ["Hely", "Logó", "Csapat", "Pont", "Meccs", "GY", "D", "V", "RG", "KG", "GK"] if show_full else ["Hely", "Logó", "Csapat", "Pont", "Meccs", "GY", "D", "V", "GK"]
        render_standings_table(standings[cols])

# ── Tab 6: Profil & Napló ──
# A tippek kiértékelése (_evaluate_pending_tips) a tabek megjelenítése előtt már lefutott.
with tab6:
    col_p, col_s = st.columns([1, 2.2], gap="large")
    with col_p: render_profile_card(prof)
    with col_s: render_stat_cards(prof)

    credits_now = prof.get("credits", 0)
    render_credit_box(credits_now)

    st.markdown("<br>", unsafe_allow_html=True)
    from src.competition import _compute_summary, _render_achievements
    _s = _compute_summary(prof.get("history", []))
    _render_achievements(_s, prof.get("username", "Te"))

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="history-header">🗂️ Tippelői napló</div>'
        '<div class="history-sub">Tippjeid, a gép tippje, BTTS / pontos eredmény és a valós kimenetel.</div>',
        unsafe_allow_html=True)

    history = prof.get("history", [])
    if not history:
        st.info("ℹ️ Még nincs tipped. Menj a **🎯 Tippjáték** fülre!")
    else:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        for h in history:
            render_history_entry(h, _na_safe)