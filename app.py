"""
app.py  –  Premier League Predikciós Rendszer
"""
import os, json, datetime
import pandas as pd
import plotly.express as px
import streamlit as st

from database import DataLayer
from predictor import PredictionEngine
import update_espn
from view.ui_components import (
    inject_css, file_to_b64, logo_b64, logo_img_tag,
    render_header, render_sidebar_profile, render_profile_card,
    render_stat_cards, render_match_card,
    render_extended_markets, render_fixtures_grouped,
    render_standings_table, render_tipping_match_card
)

# ════════════════════════════════════════════════════════════
#  KONFIGURÁCIÓ
# ════════════════════════════════════════════════════════════
st.set_page_config(page_title="Premier League · Predikciós Rendszer", page_icon="⚽",
                   layout="wide", initial_sidebar_state="collapsed")
inject_css()

FIXTURES_FILE = "fixtures_2627.json"
PROFILE_FILE  = "user_profile.json"

OUTCOME_LABELS = {'H': 'Hazai győzelem', 'D': 'Döntetlen', 'A': 'Vendég győzelem'}
CHOICE_MAP     = {" 🏠  Hazai győzelem": "Hazai győzelem", " 🤝  Döntetlen": "Döntetlen", " ✈️  Vendég győzelem": "Vendég győzelem"}
BTTS_MAP       = {" ✅  Igen (mindkettő szerez)": "Igen", " 🚫  Nem": "Nem"}

# ════════════════════════════════════════════════════════════
#  DB + PREDICTOR
# ════════════════════════════════════════════════════════════
@st.cache_resource
def get_db(): return DataLayer()

@st.cache_resource
def get_predictor(): return PredictionEngine(get_db())

db        = get_db()
predictor = get_predictor()

# ════════════════════════════════════════════════════════════
#  FIXTURES – CSAK JSON FÁJLBÓL
#  FIX: a team_mapping tuple-ként érkezik, hogy a st.cache_data
#       hashelhesse, és ne függjön a db cache-rétegétől.
# ════════════════════════════════════════════════════════════
@st.cache_data(ttl=3600, show_spinner=False)
def load_fixtures(team_mapping_items: tuple) -> tuple[list, str]:
    # Visszaalakítjuk dict-té a belső használathoz
    team_mapping = dict(team_mapping_items)

    if not os.path.exists(FIXTURES_FILE):
        return [], "Fájl nem található"
    try:
        with open(FIXTURES_FILE, encoding='utf-8') as f:
            data = json.load(f)

        raw_fixtures = data if isinstance(data, list) else data.get('fixtures', [])

        clean = []
        for fx in raw_fixtures:
            raw_date = fx.get('Date', fx.get('date', ''))
            raw_date_str = str(raw_date)
            date_part = raw_date_str.split(' ')[0] if raw_date_str else ''
            time_part = raw_date_str.split(' ')[1] if ' ' in raw_date_str else fx.get('time', '')

            is_result = fx.get('is_result', False)
            home_goals = fx.get('home_goals', None)
            away_goals = fx.get('away_goals', None)
            result     = fx.get('result', None)

            round_raw = fx.get('Round Number', fx.get('round', 1))
            try:
                round_num = int(round_raw)
            except (ValueError, TypeError):
                round_num = 1

            raw_home = fx.get('Home Team', fx.get('home', ''))
            raw_away = fx.get('Away Team', fx.get('away', ''))
            # FIX: a paraméterként kapott mapping-et használjuk, nem get_db()-t
            home_mapped = team_mapping.get(raw_home, raw_home)
            away_mapped = team_mapping.get(raw_away, raw_away)

            clean.append({
                'id':         str(fx.get('Match Number', fx.get('id', ''))),
                'date':       date_part,
                'time':       time_part,
                'home':       home_mapped,
                'away':       away_mapped,
                'round':      round_num,
                'is_result':  is_result,
                'home_goals': home_goals,
                'away_goals': away_goals,
                'result':     result,
            })
        return clean, "Betöltve"
    except Exception as e:
        return [], str(e)

# Segédfüggvény: mindig így hívd, hogy a cache helyesen működjön
def get_fixtures() -> tuple[list, str]:
    return load_fixtures(tuple(db.team_mapping.items()))

def _db_has_data() -> bool:
    try:
        return db.con.execute("SELECT COUNT(*) FROM matches").fetchone()[0] > 0
    except Exception:
        return False

def _safe_predict(home, away, algorithm, date):
    try:
        return predictor.get_prediction(home, away, algorithm=algorithm,
                                        mode="avg_goals", prediction_date=date)
    except Exception:
        return None

# ════════════════════════════════════════════════════════════
#  PROFIL
# ════════════════════════════════════════════════════════════
def load_profile() -> dict:
    if os.path.exists(PROFILE_FILE):
        try:
            with open(PROFILE_FILE, encoding='utf-8') as f:
                p = json.load(f)
                p.setdefault("beat_computer", 0)
                return p
        except Exception:
            pass
    return {"username": "PL_Analyst", "user_level": 1, "user_xp": 0, "correct_tips": 0,
            "total_tips": 0, "max_streak": 0, "current_streak": 0, "beat_computer": 0, "history": []}

def save_profile(p: dict):
    with open(PROFILE_FILE, 'w', encoding='utf-8') as f:
        json.dump(p, f, indent=4, ensure_ascii=False)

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

# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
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

    st.subheader("🤖 Modell választó")
    algo = st.selectbox("Algoritmus:", ["XGBoost", "Logisztikus Regresszió", "Poisson (Matematikai)", "Hibrid (Profi)"],
                        label_visibility="collapsed")
    st.divider()

    try:
        row = db.con.execute("SELECT MIN(Date), MAX(Date) FROM matches").fetchone()
        min_date     = pd.to_datetime(row[0]).date() if row and row[0] else datetime.date(2020, 9, 1)
        default_date = pd.to_datetime(row[1]).date() if row and row[1] else datetime.date.today()
    except Exception:
        min_date = datetime.date(2020, 9, 1)
        default_date = datetime.date.today()
    formatted_date = default_date.strftime("%Y-%m-%d")

    with st.expander("🔐 Admin felület"):
        pw = st.text_input("Jelszó:", type="password")
        if "admin_msg" in st.session_state:
            kind, msg = st.session_state.pop("admin_msg")
            getattr(st, kind)(msg)
        if pw == "admin123":
            st.success("Admin belépés sikeres!")
            sel = st.date_input("Záró dátum:", value=default_date,
                                min_value=min_date, max_value=datetime.date.today())
            formatted_date = sel.strftime("%Y-%m-%d")
            st.divider()

            if st.button("🧠 XGBoost újratanítása"):
                with st.spinner("Tanítás..."):
                    try:
                        predictor.xgb.train(tune_hyperparams=True)
                        st.session_state.admin_msg = ("success", "✅ XGBoost kész!")
                    except Exception as e:
                        st.session_state.admin_msg = ("error", f"❌ {e}")
                st.rerun()

            if st.button("🧠 Logisztikus újratanítása"):
                with st.spinner("Tanítás..."):
                    try:
                        predictor.logistic.train()
                        st.session_state.admin_msg = ("success", "✅ Logisztikus kész!")
                    except Exception as e:
                        st.session_state.admin_msg = ("error", f"❌ {e}")
                st.rerun()

            if st.button("🗑️ Profil visszaállítása"):
                if os.path.exists(PROFILE_FILE):
                    os.remove(PROFILE_FILE)
                st.session_state.profile = load_profile()
                st.session_state.admin_msg = ("success", "Profil törölve!")
                st.rerun()

            if st.button("🚀 +10 Szint (Teszteléshez)"):
                st.session_state.profile["user_level"] += 10
                save_profile(st.session_state.profile)
                st.session_state.admin_msg = ("success", "10 szint hozzáadva a profilhoz!")
                st.rerun()
            
            if st.sidebar.button("Adatbázis frissítése (ESPN)"):
                with st.spinner("Frissítés folyamatban..."):
                    update_espn.update_espn_fixtures()
                    st.success("Adatbázis sikeresen frissítve!")

            if st.button("🔄 Fixtures cache törlése"):
                st.cache_data.clear()
                st.session_state.admin_msg = ("success", "Cache törölve!")
                st.rerun()
        elif pw:
            st.error("Hibás jelszó!")

try:
    db.update_league_standings(up_to_date=formatted_date)
except Exception:
    pass

# ════════════════════════════════════════════════════════════
#  HEADER + FÜLEK
# ════════════════════════════════════════════════════════════
render_header()
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🔮 Fejlesztési felület",
    "🎯 Tippjáték",
    "📊 Eredmények",
    "📅 Meccsek",
    "📋 Tabella",       
    "👤 Profil & Napló", 
])

# ════════════════════════════════════════════════════════════
#  TAB 1 – SZABAD ELEMZÉS
# ════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<p style="font-family:Space Grotesk,sans-serif;font-size:20px;font-weight:700;'
                'color:#fff;margin-bottom:2px;">🏟️ Mérkőzés elemzés</p>', unsafe_allow_html=True)
    st.markdown('<p style="color:#7766aa;font-size:13px;margin-bottom:16px;">'
                'Szabad csapat- és dátumválasztás a modell teszteléséhez.</p>',
                unsafe_allow_html=True)
    try:
        teams = sorted(db.con.execute("SELECT team_name FROM league_standings").df()["team_name"].tolist())
    except Exception:
        teams = []

    if not teams:
        st.warning("⚠️ Az adatbázis üres — frissítés folyamatban, töltsd újra az oldalt.")
    else:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;'
                        'text-transform:uppercase;margin-bottom:4px;">🏠 Hazai csapat</p>', unsafe_allow_html=True)
            home_t = st.selectbox("Hazai", teams, index=0, label_visibility="collapsed", key="t1_home")
            b = logo_b64(home_t)
            if b:
                st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin-top:8px;">'
                            f'<img src="data:image/png;base64,{b}" style="width:48px;height:48px;object-fit:contain;">'
                            f'<span style="color:#fff;font-weight:600;">{home_t}</span></div>', unsafe_allow_html=True)
        with c2:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;'
                        'text-transform:uppercase;margin-bottom:4px;">✈️ Vendég csapat</p>', unsafe_allow_html=True)
            away_t = st.selectbox("Vendég", [t for t in teams if t != home_t], index=0,
                                  label_visibility="collapsed", key="t1_away")
            b = logo_b64(away_t)
            if b:
                st.markdown(f'<div style="display:flex;align-items:center;gap:10px;margin-top:8px;">'
                            f'<img src="data:image/png;base64,{b}" style="width:48px;height:48px;object-fit:contain;">'
                            f'<span style="color:#fff;font-weight:600;">{away_t}</span></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Esélyek kiszámítása", key="t1_calc"):
            st.session_state.t1_pred = {"home": home_t, "away": away_t, "algo": algo, "date": formatted_date}

        if "t1_pred" in st.session_state:
            lp = st.session_state.t1_pred
            res = _safe_predict(lp["home"], lp["away"], algorithm=lp["algo"], date=lp["date"])
            if res:
                st.markdown("<br>", unsafe_allow_html=True)
                render_match_card(lp)
                m1, m2, m3 = st.columns(3)
                with m1: st.metric("🏠 Hazai győzelem",  f"{res['home_win_prob']:.1f}%")
                with m2: st.metric("🤝 Döntetlen",        f"{res['draw_prob']:.1f}%")
                with m3: st.metric("✈️ Vendég győzelem",  f"{res['away_win_prob']:.1f}%")
                st.markdown(f'<div class="vs-computer-box">🤖 Modell tippje: <b>{computer_pick(res)}</b></div>',
                            unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                render_extended_markets(res)

# ════════════════════════════════════════════════════════════
#  TAB 2 – TIPPELÉS FORDULÓNKÉNT (Master-Detail nézet)
# ════════════════════════════════════════════════════════════
with tab2:
    fixtures_all, _ = get_fixtures()
    upcoming_all = sorted(
        [f for f in fixtures_all if not f.get('is_result')],
        key=lambda f: (f['date'], f.get('time', ''))
    )

    if "t2_selected_id" not in st.session_state:
        st.session_state.t2_selected_id = None

    if st.session_state.t2_selected_id is None:
        st.markdown(
            '<p style="font-family:Space Grotesk,sans-serif;font-size:22px;font-weight:700;'
            'color:#fff;margin-bottom:4px;">🔮 Következő Mérkőzések</p>'
            '<p style="color:#7766aa;font-size:13px;margin-bottom:20px;">'
            'Válassz fordulót, majd kattints egy mérkőzésre a részletes elemzéshez és a fogadási lehetőségekhez.</p>',
            unsafe_allow_html=True
        )

        if not upcoming_all:
            st.info("ℹ️ Nincs betöltött jövőbeli mérkőzés. Ellenőrizd a fixtures_2627.json fájlt.")
        else:
            rounds = sorted({f['round'] for f in upcoming_all})

            if "tip_round" not in st.session_state:
                st.session_state.tip_round = rounds[0] if rounds else 1

            rc1, rc2 = st.columns([1, 3], gap="medium")
            with rc1:
                sel_round = st.selectbox(
                    "Forduló",
                    rounds,
                    index=rounds.index(st.session_state.tip_round) if st.session_state.tip_round in rounds else 0,
                    format_func=lambda r: f"{r}. forduló",
                    label_visibility="collapsed",
                    key="tip_round_select"
                )
                if sel_round != st.session_state.tip_round:
                    st.session_state.tip_round = sel_round
                    st.rerun()

            round_fx = [f for f in upcoming_all if f['round'] == sel_round]

            with rc2:
                st.markdown(
                    f'<div style="font-size:12px;color:#7766aa;letter-spacing:1px;'
                    f'text-transform:uppercase;padding-top:10px;">'
                    f'⚽ {sel_round}. forduló &nbsp;·&nbsp; {len(round_fx)} mérkőzés</div>',
                    unsafe_allow_html=True
                )

            tipped_ids = {h.get("fixture_id") for h in prof.get("history", [])}

            for i in range(0, len(round_fx), 2):
                cols = st.columns(2, gap="medium")
                for j, col in enumerate(cols):
                    if i + j >= len(round_fx):
                        break
                    fx  = round_fx[i + j]
                    fid = fx.get('id', f"{fx['date']}_{fx['home']}_{fx['away']}")
                    is_tipped = fid in tipped_ids

                    raw_date = str(fx['date']).split(' ')[0]
                    if '/' in raw_date:
                        parts = raw_date.split('/')
                        if len(parts) == 3 and len(parts[2]) == 4:
                            raw_date = f"{parts[2]}-{parts[1]}-{parts[0]}"
                    fx['date'] = raw_date

                    h_b64 = logo_b64(fx['home'])
                    a_b64 = logo_b64(fx['away'])
                    tipped_dot = (
                        '<span style="background:#2ecc71;width:8px;height:8px;'
                        'border-radius:50%;display:inline-block;margin-left:6px;" '
                        'title="Tippelve"></span>' if is_tipped else ''
                    )

                    with col:
                        date_str = fx['date']
                        time_str = fx.get('time', '') or ''

                        h_logo_html = (
                            f'<img src="data:image/png;base64,{h_b64}" '
                            f'style="width:60px;height:60px;object-fit:contain;display:block;">'
                            if h_b64 else '<span style="font-size:36px;">⚽</span>'
                        )
                        a_logo_html = (
                            f'<img src="data:image/png;base64,{a_b64}" '
                            f'style="width:60px;height:60px;object-fit:contain;display:block;">'
                            if a_b64 else '<span style="font-size:36px;">⚽</span>'
                        )

                        tipped_badge_html = (
                            '<span style="background:rgba(46,204,113,0.18);border:1px solid rgba(46,204,113,0.35);'
                            'color:#2ecc71;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;">'
                            '✅ Tippelve</span>'
                            if is_tipped else
                            '<span style="background:rgba(108,63,197,0.18);border:1px solid rgba(108,63,197,0.35);'
                            'color:#9b59f5;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;">'
                            '🎯 Tippelj!</span>'
                        )

                        st.markdown(f"""
                        <div style="
                            background: linear-gradient(160deg, #1c1240 0%, #110c28 100%);
                            border: 1px solid rgba(108,63,197,0.38);
                            border-radius: 18px;
                            padding: 18px 16px 16px;
                            margin-bottom: 4px;
                            box-shadow: 0 6px 28px rgba(0,0,0,0.45);
                        ">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
                                <span style="
                                    font-size:12px;color:#8877bb;
                                    background:rgba(108,63,197,0.12);border:1px solid rgba(108,63,197,0.22);
                                    border-radius:8px;padding:3px 10px;letter-spacing:0.5px;font-weight:600;
                                ">📅 {date_str} {time_str}</span>
                                {tipped_badge_html}
                            </div>
                            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;">
                                    <div style="
                                        width:72px;height:72px;
                                        background:rgba(255,255,255,0.04);
                                        border:1px solid rgba(108,63,197,0.2);
                                        border-radius:50%;
                                        display:flex;align-items:center;justify-content:center;
                                        padding:6px;
                                    ">{h_logo_html}</div>
                                    <span style="
                                        font-family:'Space Grotesk',sans-serif;
                                        font-weight:700;font-size:14px;color:#fff;
                                        text-align:center;line-height:1.25;
                                    ">{fx['home']}</span>
                                </div>
                                <div style="
                                    background:rgba(108,63,197,0.22);border:1px solid rgba(108,63,197,0.4);
                                    border-radius:10px;padding:6px 14px;
                                    font-weight:700;color:#9b59f5;font-size:13px;flex-shrink:0;
                                ">VS</div>
                                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;">
                                    <div style="
                                        width:72px;height:72px;
                                        background:rgba(255,255,255,0.04);
                                        border:1px solid rgba(108,63,197,0.2);
                                        border-radius:50%;
                                        display:flex;align-items:center;justify-content:center;
                                        padding:6px;
                                    ">{a_logo_html}</div>
                                    <span style="
                                        font-family:'Space Grotesk',sans-serif;
                                        font-weight:700;font-size:14px;color:#fff;
                                        text-align:center;line-height:1.25;
                                    ">{fx['away']}</span>
                                </div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        btn_label = "✅ Tippelve · Részletek" if is_tipped else "🔮 Elemzés & Tippelés"
                        if st.button(btn_label, key=f"tip_open_{fid}", use_container_width=True):
                            st.session_state.t2_selected_id = fid
                            st.rerun()

    else:
        fid = st.session_state.t2_selected_id
        fx  = next(
            (f for f in upcoming_all
             if f.get('id', f"{f['date']}_{f['home']}_{f['away']}") == fid),
            None
        )

        if st.button("⬅️ Vissza a mérkőzésekhez", type="primary"):
            st.session_state.t2_selected_id = None
            st.rerun()

        if fx:
            is_tipped = fid in {h.get("fixture_id") for h in prof.get("history", [])}
            res = _safe_predict(fx['home'], fx['away'], algorithm=algo, date=fx['date'])
            cp  = computer_pick(res) if res else None

            if res:
                proxy_notes = []
                if res.get('_home_proxy'):
                    proxy_notes.append(f"**{fx['home']}** → proxy: *{res['_home_proxy']}*")
                if res.get('_away_proxy'):
                    proxy_notes.append(f"**{fx['away']}** → proxy: *{res['_away_proxy']}*")
                if proxy_notes:
                    st.info(f"ℹ️ Újonc csapat észlelve — statisztikai helyettesítő alkalmazva: "
                            f"{', '.join(proxy_notes)}")

            def make_submit(fx=fx, fid=fid, cp=cp):
                def on_submit(outcome, score, btts):
                    prof["total_tips"] += 1
                    prof["history"].insert(0, {
                        "date":         fx["date"],
                        "match":        f"{fx['home']} vs {fx['away']}",
                        "algorithm":    algo,
                        "user_tip":     outcome,
                        "computer_tip": cp or "N/A",
                        "score_tip":    score,
                        "btts_tip":     btts,
                        "real_result":  "Még nincs lejátszva",
                        "status":       "⏳ Függőben",
                        "xp":           "+10 XP",
                        "fixture_id":   fid,
                    })
                    add_xp(prof, 10)
                    save_profile(prof)
                    st.session_state.t2_selected_id = None
                    st.rerun()
                return on_submit

            render_tipping_match_card(
                fx=fx, res=res, comp_pick=cp, is_tipped=is_tipped,
                form_key=f"tip_form_{fid}", choice_map=CHOICE_MAP, btts_map=BTTS_MAP,
                on_submit=make_submit(), algo=algo
            )

# ════════════════════════════════════════════════════════════
#  TAB 3 – CSAPAT ELEMZŐ
# ════════════════════════════════════════════════════════════
with tab3:
    st.markdown(
        '<p style="font-family:Space Grotesk,sans-serif;font-size:22px;font-weight:700;'
        'color:#fff;margin-bottom:4px;">📋 Csapat Elemző</p>'
        '<p style="color:#7766aa;font-size:13px;margin-bottom:20px;">'
        'Forma, statisztikák és egymás elleni mérleg részletesen.</p>',
        unsafe_allow_html=True
    )

    try:
        all_teams_t3 = sorted(db.con.execute("SELECT team_name FROM league_standings").df()["team_name"].tolist())
    except Exception:
        all_teams_t3 = []

    if not all_teams_t3:
        st.warning("⚠️ Nincs csapatadatt — frissítsd az adatbázist.")
    else:
        seasons_t3 = ["2025/2026", "2024/2025", "2023/2024", "2022/2023", "2021/2022", "2020/2021"]

        tc1, tc2, tc3 = st.columns([2, 2, 1.5], gap="medium")
        with tc1:
            t3_team1 = st.selectbox("🏠 Csapat 1", all_teams_t3, key="t3_team1")
        with tc2:
            t3_team2 = st.selectbox("✈️ Csapat 2 (H2H-hoz)", ["—"] + [t for t in all_teams_t3 if t != t3_team1], key="t3_team2")
        with tc3:
            t3_season = st.selectbox("📅 Szezon", seasons_t3, key="t3_season")

        st.markdown("<br>", unsafe_allow_html=True)

        def get_form(team, season, n=10):
            safe = team.replace("'", "''")
            df = db.con.execute(f"""
                SELECT FTR, HomeTeam FROM matches
                WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}') AND Season='{season}'
                ORDER BY Date DESC LIMIT {n}
            """).df()
            results = []
            for _, r in df.iterrows():
                is_home = r["HomeTeam"] == team
                if r["FTR"] == "D": results.append("D")
                elif (is_home and r["FTR"] == "H") or (not is_home and r["FTR"] == "A"): results.append("W")
                else: results.append("L")
            return results

        def form_html(results):
            colors = {"W": "#2ecc71", "D": "#f39c12", "L": "#e74c3c"}
            labels = {"W": "GY", "D": "D", "L": "V"}
            pills = "".join(
                f'<span style="background:{colors[r]};color:#fff;border-radius:6px;'
                f'padding:3px 8px;font-size:12px;font-weight:700;margin-right:4px;">{labels[r]}</span>'
                for r in reversed(results)
            )
            return f'<div style="display:flex;flex-wrap:wrap;gap:2px;margin-top:6px;">{pills}</div>'

        def get_team_stats(team, season):
            safe = team.replace("'", "''")
            df = db.con.execute(f"""
                SELECT HomeTeam, AwayTeam, FTHG, FTAG, FTR, HxG, AxG
                FROM matches WHERE (HomeTeam='{safe}' OR AwayTeam='{safe}') AND Season='{season}'
            """).df()
            if df.empty: return None
            played = len(df)
            won = sum(1 for _, r in df.iterrows() if (r["HomeTeam"]==team and r["FTR"]=="H") or (r["AwayTeam"]==team and r["FTR"]=="A"))
            drew = sum(1 for _, r in df.iterrows() if r["FTR"]=="D")
            lost = played - won - drew
            gf = sum(r["FTHG"] if r["HomeTeam"]==team else r["FTAG"] for _, r in df.iterrows())
            ga = sum(r["FTAG"] if r["HomeTeam"]==team else r["FTHG"] for _, r in df.iterrows())
            xg_for = df.apply(lambda r: (r["HxG"] if pd.notnull(r["HxG"]) else r["FTHG"]) if r["HomeTeam"]==team else (r["AxG"] if pd.notnull(r["AxG"]) else r["FTAG"]), axis=1).sum()
            xg_ag  = df.apply(lambda r: (r["AxG"] if pd.notnull(r["AxG"]) else r["FTAG"]) if r["HomeTeam"]==team else (r["HxG"] if pd.notnull(r["HxG"]) else r["FTHG"]), axis=1).sum()
            return {"played": played, "won": won, "drew": drew, "lost": lost,
                    "gf": int(gf), "ga": int(ga), "pts": won*3+drew,
                    "xg_for": round(xg_for/played,2), "xg_ag": round(xg_ag/played,2)}

        form1 = get_form(t3_team1, t3_season)
        stats1 = get_team_stats(t3_team1, t3_season)

        st.markdown(f'<div class="section-title">📊 {t3_team1} — {t3_season}</div>', unsafe_allow_html=True)

        if stats1:
            s1, s2, s3, s4, s5, s6 = st.columns(6)
            for col, label, val, color in zip(
                [s1,s2,s3,s4,s5,s6],
                ["Meccs","Pont","Győz","Dönt","Veszt","Gólarány"],
                [stats1["played"], stats1["pts"], stats1["won"], stats1["drew"], stats1["lost"], f"{stats1['gf']}–{stats1['ga']}"],
                ["#c8b8ff","#f39c12","#2ecc71","#7766aa","#e74c3c","#00cec9"]
            ):
                with col:
                    st.markdown(f"""
                        <div class="stat-card">
                            <div class="stat-label">{label}</div>
                            <div class="stat-value" style="color:{color};font-size:22px;">{val}</div>
                        </div>""", unsafe_allow_html=True)

            st.markdown(f"""
                <div style="margin-top:14px;background:rgba(22,16,45,0.7);border:1px solid rgba(108,63,197,0.2);
                            border-radius:12px;padding:14px 18px;">
                    <div style="font-size:11px;color:#7766aa;text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">
                        Utolsó {len(form1)} meccs formája &nbsp;·&nbsp;
                        xG/meccs: <b style="color:#9b59f5;">{stats1["xg_for"]}</b> &nbsp;·&nbsp;
                        xGA/meccs: <b style="color:#e74c3c;">{stats1["xg_ag"]}</b>
                    </div>
                    {form_html(form1) if form1 else "<span style='color:#554488;'>Nincs adat</span>"}
                </div>""", unsafe_allow_html=True)
        else:
            st.info(f"Nincs adat {t3_team1} csapathoz a {t3_season} szezonban.")

        if t3_team2 != "—":
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f'<div class="section-title">⚔️ Egymás elleni mérleg — {t3_team1} vs {t3_team2}</div>', unsafe_allow_html=True)

            h2h_df = db.get_h2h_history(t3_team1, t3_team2, limit=10)

            if h2h_df.empty:
                st.info("Nincs egymás elleni előzmény az adatbázisban.")
            else:
                t1_w = sum(1 for _, r in h2h_df.iterrows() if (r["HomeTeam"]==t3_team1 and r["FTR"]=="H") or (r["AwayTeam"]==t3_team1 and r["FTR"]=="A"))
                t2_w = sum(1 for _, r in h2h_df.iterrows() if (r["HomeTeam"]==t3_team2 and r["FTR"]=="H") or (r["AwayTeam"]==t3_team2 and r["FTR"]=="A"))
                draws = sum(1 for _, r in h2h_df.iterrows() if r["FTR"]=="D")
                total = len(h2h_df)

                h2h_c1, h2h_c2, h2h_c3, h2h_c4 = st.columns(4)
                for col, label, val, color in zip(
                    [h2h_c1, h2h_c2, h2h_c3, h2h_c4],
                    [f"{t3_team1} győzelem", "Döntetlen", f"{t3_team2} győzelem", "Összesen"],
                    [t1_w, draws, t2_w, total],
                    ["#2ecc71", "#f39c12", "#e74c3c", "#c8b8ff"]
                ):
                    with col:
                        st.markdown(f"""
                            <div class="stat-card">
                                <div class="stat-label">{label}</div>
                                <div class="stat-value" style="color:{color};font-size:26px;">{val}</div>
                            </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                for _, r in h2h_df.iterrows():
                    is_t1_home = r["HomeTeam"] == t3_team1
                    result_color = "#2ecc71" if (is_t1_home and r["FTR"]=="H") or (not is_t1_home and r["FTR"]=="A") else ("#f39c12" if r["FTR"]=="D" else "#e74c3c")
                    result_label = "GY" if (is_t1_home and r["FTR"]=="H") or (not is_t1_home and r["FTR"]=="A") else ("D" if r["FTR"]=="D" else "V")
                    st.markdown(f"""
                        <div style="display:flex;align-items:center;justify-content:space-between;
                                    background:rgba(22,16,45,0.6);border:1px solid rgba(108,63,197,0.15);
                                    border-radius:10px;padding:10px 16px;margin-bottom:6px;font-size:14px;">
                            <span style="color:#7766aa;min-width:100px;">{str(r["Date"])[:10]}</span>
                            <span style="color:#fff;font-weight:600;flex:1;text-align:right;">{r["HomeTeam"]}</span>
                            <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;color:#fff;
                                         margin:0 16px;font-size:16px;">{int(r["FTHG"])} – {int(r["FTAG"])}</span>
                            <span style="color:#fff;font-weight:600;flex:1;">{r["AwayTeam"]}</span>
                            <span style="background:{result_color};color:#fff;border-radius:6px;
                                         padding:2px 8px;font-size:11px;font-weight:700;min-width:28px;text-align:center;">
                                {result_label}
                            </span>
                        </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  TAB 4 – MECCSNAPTÁR
#  FIX: dátum alapú rendezés (nem szöveg alapú) → augusztus elsőként
#  FIX: alapértelmezetten a soron következő forduló nyílik meg
# ════════════════════════════════════════════════════════════
with tab4:
    st.markdown(
        '<p style="font-family:Space Grotesk,sans-serif;font-size:22px;font-weight:700;'
        'color:#fff;margin-bottom:4px;">📋 Lejátszandó Mérkőzések</p>'
        '<p style="color:#7766aa;font-size:13px;margin-bottom:20px;">'
        'Az összes közelgő mérkőzés fordulók és dátumok szerint csoportosítva.</p>',
        unsafe_allow_html=True
    )

    all_fixtures_t6, fx_status = get_fixtures()
    upcoming_t6 = sorted(
        [f for f in all_fixtures_t6 if not f.get('is_result')],
        key=lambda f: (f['date'], f.get('time', ''))
    )

    if not upcoming_t6:
        st.markdown(
            '<div class="no-fixtures">📭 Nincs elérhető közelgő mérkőzés.<br>'
            '<span style="font-size:13px;color:#554488;">Ellenőrizd a fixtures_2627.json fájlt.</span></div>',
            unsafe_allow_html=True
        )
    else:
        f1, f2, f3 = st.columns([1.5, 1.5, 3], gap="medium")

        all_rounds_t6 = sorted({f['round'] for f in upcoming_t6})
        all_teams_t6  = sorted({t for f in upcoming_t6 for t in (f['home'], f['away'])})

        with f1:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;'
                        'text-transform:uppercase;margin-bottom:4px;">Forduló</p>', unsafe_allow_html=True)

            # Soron következő forduló meghatározása: legközelebbi jövőbeli dátumú meccs fordulója
            today_str = datetime.date.today().isoformat()
            next_fx = next(
                (f for f in upcoming_t6 if f['date'] >= today_str),
                upcoming_t6[0] if upcoming_t6 else None
            )
            next_round = next_fx['round'] if next_fx else (all_rounds_t6[0] if all_rounds_t6 else None)
            round_options = ["Összes"] + [f"{r}. forduló" for r in all_rounds_t6]
            next_round_label = f"{next_round}. forduló" if next_round else "Összes"
            default_round_idx = round_options.index(next_round_label) if next_round_label in round_options else 0

            sel_round_t6 = st.selectbox(
                "Forduló",
                round_options,
                index=default_round_idx,
                label_visibility="collapsed",
                key="t6_round"
            )
        with f2:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;'
                        'text-transform:uppercase;margin-bottom:4px;">Csapat</p>', unsafe_allow_html=True)
            sel_team_t6 = st.selectbox(
                "Csapat",
                ["Összes"] + all_teams_t6,
                label_visibility="collapsed",
                key="t6_team"
            )
        with f3:
            tipped_ids_t6 = {h.get("fixture_id") for h in prof.get("history", [])}
            total_upcoming = len(upcoming_t6)
            tipped_count   = sum(1 for f in upcoming_t6
                                 if f.get('id', f"{f['date']}_{f['home']}_{f['away']}") in tipped_ids_t6)
            st.markdown(
                f'<div style="padding-top:22px;font-size:13px;color:#7766aa;">'
                f'⚽ <b style="color:#c8b8ff;">{total_upcoming}</b> mérkőzés összesen'
                f' &nbsp;·&nbsp; ✅ <b style="color:#2ecc71;">{tipped_count}</b> tippelve</div>',
                unsafe_allow_html=True
            )

        filtered_t6 = upcoming_t6
        if sel_round_t6 != "Összes":
            try:
                rnum = int(sel_round_t6.split(".")[0])
                filtered_t6 = [f for f in filtered_t6 if f['round'] == rnum]
            except (ValueError, IndexError):
                pass
        if sel_team_t6 != "Összes":
            filtered_t6 = [f for f in filtered_t6 if sel_team_t6 in (f['home'], f['away'])]

        if not filtered_t6:
            st.info("ℹ️ A szűrőknek megfelelő mérkőzés nem található.")
        else:
            from collections import defaultdict
            grouped_t6 = defaultdict(list)
            for fx in filtered_t6:
                grouped_t6[fx['date']].append(fx)

            HU_DAYS_LOCAL = {
                'Monday': 'Hétfő', 'Tuesday': 'Kedd', 'Wednesday': 'Szerda',
                'Thursday': 'Csütörtök', 'Friday': 'Péntek',
                'Saturday': 'Szombat', 'Sunday': 'Vasárnap'
            }

            def parse_date_safe(date_str):
                """
                FIX: valódi dátum alapú rendezés, nem szöveg alapú.
                Így az augusztus (08) nem kerül a január (01) mögé.
                """
                try:
                    return datetime.datetime.strptime(date_str, '%Y-%m-%d')
                except ValueError:
                    return datetime.datetime.min

            for date_str in sorted(grouped_t6.keys(), key=parse_date_safe):
                day_list = grouped_t6[date_str]
                try:
                    d = datetime.datetime.strptime(date_str, '%Y-%m-%d')
                    hu_day = HU_DAYS_LOCAL.get(d.strftime('%A'), d.strftime('%A'))
                    rnd    = day_list[0].get('round', '')
                    label  = f"{hu_day}, {d.strftime('%Y. %m. %d.')}" + (f" · {rnd}. forduló" if rnd else "")
                except Exception:
                    label = date_str

                st.markdown(f'<div class="fixture-day-label">📆 {label}</div>', unsafe_allow_html=True)

                for fx in day_list:
                    fid        = fx.get('id', f"{fx['date']}_{fx['home']}_{fx['away']}")
                    is_tipped  = fid in tipped_ids_t6
                    h_img      = logo_img_tag(fx['home'], 32)
                    a_img      = logo_img_tag(fx['away'], 32)
                    time_str   = fx.get('time') or '--:--'

                    tipped_badge_t6 = (
                        '<span style="background:rgba(46,204,113,0.15);border:1px solid '
                        'rgba(46,204,113,0.3);color:#2ecc71;border-radius:6px;padding:2px 8px;'
                        'font-size:11px;font-weight:700;">✅ Tippelve</span>'
                        if is_tipped else
                        '<span style="background:rgba(108,63,197,0.12);border:1px solid '
                        'rgba(108,63,197,0.25);color:#9b59f5;border-radius:6px;padding:2px 8px;'
                        'font-size:11px;font-weight:700;">🎯 Tippelj!</span>'
                    )

                    st.markdown(f"""
                        <div class="fixture-row">
                            <div class="fixture-team-block">
                                {h_img}
                                <span class="fixture-team-name">{fx['home']}</span>
                            </div>
                            <div style="display:flex;flex-direction:column;align-items:center;gap:4px;min-width:80px;">
                                <div style="font-family:'Space Grotesk',sans-serif;font-size:13px;
                                            font-weight:700;color:#7766aa;">{time_str}</div>
                                <div style="background:rgba(108,63,197,0.25);border:1px solid rgba(108,63,197,0.4);
                                            border-radius:6px;padding:2px 10px;font-weight:700;
                                            color:#9b59f5;font-size:12px;">VS</div>
                            </div>
                            <div class="fixture-team-block" style="justify-content:flex-end;">
                                <span class="fixture-team-name" style="text-align:right;">{fx['away']}</span>
                                {a_img}
                            </div>
                            <div style="margin-left:16px;min-width:110px;text-align:right;">
                                {tipped_badge_t6}
                            </div>
                        </div>
                    """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  TAB 5 – TABELLA
# ════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<p style="font-family:Space Grotesk,sans-serif;font-size:20px;font-weight:700;'
                'color:#fff;margin-bottom:16px;">📊 Premier League Rangsor</p>', unsafe_allow_html=True)
    try:
        standings = db.con.execute(
            "SELECT * FROM league_standings ORDER BY points DESC,(gf-ga) DESC").df()
    except Exception:
        standings = pd.DataFrame()

    if standings.empty:
        st.warning("Nincs elérhető rangsori adat.")
    else:
        standings.index = range(1, len(standings) + 1)
        standings = standings.reset_index().rename(columns={
            "index": "Hely", "team_name": "Csapat", "points": "Pont", "played": "Meccs",
            "won": "GY", "draw": "D", "lost": "V", "gf": "RG", "ga": "KG"})
        gk = standings["RG"] - standings["KG"]
        standings["GK"] = gk.apply(lambda x: f"+{x}" if x > 0 else str(x))
        show_full = st.checkbox("Részletes nézet", key="standings_full")
        cols = ["Hely", "Csapat", "Pont", "Meccs", "GY", "D", "V", "GK"]
        if show_full:
            cols = ["Hely", "Csapat", "Pont", "Meccs", "GY", "D", "V", "RG", "KG", "GK"]
        render_standings_table(standings[cols])

# ════════════════════════════════════════════════════════════
#  TAB 6 – PROFIL & NAPLÓ
# ════════════════════════════════════════════════════════════
with tab6:
    fixtures_all, _ = get_fixtures()
    done_map = {(f['home'], f['away'], f['date']): f for f in fixtures_all if f.get('is_result')}
    changed = False

    for h in prof["history"]:
        if h.get("status") != "⏳ Függőben":
            continue
        try:
            home, away = h["match"].split(" vs ", 1)
        except ValueError:
            continue
        fx = done_map.get((home, away, h["date"]))
        if not fx:
            continue

        actual     = OUTCOME_LABELS[fx['result']]
        is_correct = h["user_tip"] == actual
        comp_ok    = h.get("computer_tip") == actual
        base_xp    = 250 if is_correct else 50
        bonus      = 150 if (is_correct and not comp_ok) else 0
        xp_earned  = base_xp + bonus

        if is_correct:
            prof["correct_tips"]  += 1
            prof["current_streak"] += 1
            prof["max_streak"] = max(prof["max_streak"], prof["current_streak"])
            if bonus:
                prof["beat_computer"] = prof.get("beat_computer", 0) + 1
        else:
            prof["current_streak"] = 0
        add_xp(prof, xp_earned)

        extra, notes = 0, []
        if h.get("score_tip") and fx.get("home_goals") is not None:
            if h["score_tip"] == f"{fx['home_goals']}-{fx['away_goals']}":
                extra += 300
                notes.append("🎯 Pontos eredmény!")
        if h.get("btts_tip") and fx.get("home_goals") is not None:
            real_btts = "Igen" if fx["home_goals"] > 0 and fx["away_goals"] > 0 else "Nem"
            if h["btts_tip"] == real_btts:
                extra += 100
                notes.append("🤝 BTTS eltalálva!")
        if extra:
            add_xp(prof, extra)
            xp_earned += extra

        h["real_result"] = actual
        h["status"] = (("✅ Nyertes" if is_correct else "❌ Vesztes")
                       + (" · 🤖 Gépet vert!" if bonus else "")
                       + (" · " + " · ".join(notes) if notes else ""))
        h["xp"]    = f"+{xp_earned} XP"
        changed    = True

    if changed:
        save_profile(prof)

    col_p, col_s = st.columns([1, 2.2], gap="large")
    with col_p:
        render_profile_card(prof)
    with col_s:
        render_stat_cards(prof)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="history-header">🗂️ Tippelői napló</div>'
                '<div class="history-sub">Tippjeid, a gép tippje, BTTS / pontos eredmény és a valós kimenetel.</div>',
                unsafe_allow_html=True)

    history = prof.get("history", [])
    if not history:
        st.info("ℹ️ Még nincs tipped. Menj a **🎯 Tippelés fordulónként** fülre!")
    else:
        rows = history
        if not rows:
            st.info("Nincs a szűrőnek megfelelő tipped.")
        else:
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            def _chip(label, correct, pending):
                if pending:
                    c  = "#9988bb"
                    bg = "rgba(108,63,197,0.1)"
                    bc = "rgba(108,63,197,0.25)"
                elif correct:
                    c  = "#2ecc71"
                    bg = "rgba(46,204,113,0.12)"
                    bc = "rgba(46,204,113,0.3)"
                else:
                    c  = "#e74c3c"
                    bg = "rgba(231,76,60,0.1)"
                    bc = "rgba(231,76,60,0.25)"
                return (
                    '<span style="background:' + bg + ';border:1px solid ' + bc + ';color:' + c + ';'
                    'border-radius:8px;padding:3px 10px;font-size:12px;font-weight:700;">' + label + '</span>'
                )

            for h in rows:
                status = h.get("status", "⏳ Függőben")
                xp     = h.get("xp", "")
                match  = h.get("match", "")
                date   = h.get("date", "")
                user_t = h.get("user_tip", "")
                comp_t = h.get("computer_tip", "")
                score  = h.get("score_tip") or "—"
                btts   = h.get("btts_tip") or "—"
                real   = h.get("real_result", "Még nincs lejátszva")
                algo   = h.get("algorithm", "")

                is_win     = "✅" in status
                is_loss    = "❌" in status
                is_pending = "⏳" in status
                beat_comp  = "Gépet vert" in status

                if is_win:
                    border_color = "rgba(46,204,113,0.5)"
                    accent_color = "#2ecc71"
                    bg_grad      = "rgba(46,204,113,0.05)"
                    status_label = "✅ Nyertes"
                    status_bg    = "rgba(46,204,113,0.15)"
                    status_bc    = "rgba(46,204,113,0.35)"
                    real_color   = "#2ecc71"
                elif is_loss:
                    border_color = "rgba(231,76,60,0.45)"
                    accent_color = "#e74c3c"
                    bg_grad      = "rgba(231,76,60,0.04)"
                    status_label = "❌ Vesztes"
                    status_bg    = "rgba(231,76,60,0.12)"
                    status_bc    = "rgba(231,76,60,0.3)"
                    real_color   = "#e74c3c"
                else:
                    border_color = "rgba(108,63,197,0.35)"
                    accent_color = "#9b59f5"
                    bg_grad      = "rgba(108,63,197,0.04)"
                    status_label = "⏳ Függőben"
                    status_bg    = "rgba(108,63,197,0.15)"
                    status_bc    = "rgba(108,63,197,0.35)"
                    real_color   = "#fff"

                # ── badge HTML-ek előre kiszámolva ──
                beat_badge = (
                    '<span style="background:rgba(243,156,18,0.2);border:1px solid rgba(243,156,18,0.4);'
                    'color:#f39c12;border-radius:20px;padding:2px 8px;font-size:10px;font-weight:700;">🏆 Gépet vert!</span>'
                    if beat_comp else ""
                )
                xp_badge = (
                    '<span style="background:rgba(155,89,245,0.2);border:1px solid rgba(155,89,245,0.4);'
                    'color:#9b59f5;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;">⚡ ' + xp + '</span>'
                    if xp else ""
                )
                notes_html = ""
                for note in ["🎯 Pontos eredmény!", "🤝 BTTS eltalálva!"]:
                    if note in status:
                        notes_html += (
                            '<span style="background:rgba(0,206,201,0.15);border:1px solid rgba(0,206,201,0.35);'
                            'color:#00cec9;border-radius:20px;padding:2px 8px;font-size:10px;font-weight:700;">' + note + '</span>'
                        )

                # ── chip HTML-ek előre kiszámolva ──
                user_chip = _chip(user_t, is_win, is_pending)
                comp_chip = _chip(comp_t, (real == comp_t and not is_pending), is_pending)

                # ── status span ──
                status_span = (
                    '<span style="background:' + status_bg + ';border:1px solid ' + status_bc + ';'
                    'color:' + accent_color + ';border-radius:20px;padding:2px 10px;'
                    'font-size:11px;font-weight:700;">' + status_label + '</span>'
                )

                # ── score / btts / real spans ──
                score_span = '<span style="color:#c8b8ff;font-weight:700;">' + score + '</span>'
                btts_span  = '<span style="color:#c8b8ff;font-weight:700;">' + btts + '</span>'
                real_span  = '<span style="color:' + real_color + ';font-weight:700;">' + real + '</span>'
                algo_span  = '<span style="color:#7766aa;font-size:11px;">' + algo + '</span>'

                card = (
                    '<div style="background:linear-gradient(160deg,' + bg_grad + ',' + bg_grad + ');'
                    'border:1px solid ' + border_color + ';'
                    'border-left:4px solid ' + accent_color + ';'
                    'border-radius:14px;padding:16px 20px;margin-bottom:10px;">'

                    # fejléc sor
                    '<div style="display:flex;justify-content:space-between;align-items:flex-start;'
                    'flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
                    '<div>'
                    '<span style="font-family:\'Space Grotesk\',sans-serif;font-size:15px;'
                    'font-weight:700;color:#fff;">' + match + '</span>'
                    '<span style="font-size:11px;color:#7766aa;margin-left:10px;">📅 ' + date + '</span>'
                    '</div>'
                    '<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
                    + status_span + beat_badge + notes_html + xp_badge +
                    '</div></div>'

                    # adatok sor
                    '<div style="display:flex;flex-wrap:wrap;gap:20px;font-size:13px;">'

                    '<div><div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">Tipped</div>' + user_chip + '</div>'

                    '<div><div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">Gép tippje</div>' + comp_chip + '</div>'

                    '<div><div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">Eredmény tipp</div>' + score_span + '</div>'

                    '<div><div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">BTTS</div>' + btts_span + '</div>'

                    '<div><div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">Valós eredmény</div>' + real_span + '</div>'

                    '<div style="margin-left:auto;text-align:right;">'
                    '<div style="font-size:10px;color:#554488;text-transform:uppercase;'
                    'letter-spacing:1px;margin-bottom:4px;">Algoritmus</div>' + algo_span + '</div>'

                    '</div></div>'
                )
                st.markdown(card, unsafe_allow_html=True)

        if len(history) >= 3:
            st.markdown('<p style="font-family:Space Grotesk,sans-serif;font-weight:700;'
                        'color:#c8b8ff;font-size:15px;margin-top:20px;">📈 Teljesítmény trend</p>',
                        unsafe_allow_html=True)
            corr = tot = 0
            trend = []
            for h in reversed(history):
                tot += 1
                if "✅" in h.get("status", ""):
                    corr += 1
                trend.append({"Tipp #": tot, "Találati arány (%)": round(corr / tot * 100, 1)})
            fig = px.line(pd.DataFrame(trend), x="Tipp #", y="Találati arány (%)",
                          template="plotly_dark", markers=True)
            fig.update_traces(line_color="#9b59f5",
                              marker=dict(color="#9b59f5", size=7, line=dict(color="#fff", width=1.5)))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(14,10,32,0.6)",
                              margin=dict(t=10, b=10, l=10, r=10), height=250,
                              font=dict(family="Inter", color="#c8b8ff"),
                              xaxis=dict(gridcolor="rgba(108,63,197,0.15)"),
                              yaxis=dict(gridcolor="rgba(108,63,197,0.15)", range=[0, 105]))
            st.plotly_chart(fig, use_container_width=True)