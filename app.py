import streamlit as st
import pandas as pd
import base64
import datetime
import plotly.express as px
from database import DataLayer
from predictor import PredictionEngine

# --- 1. ALAPBEÁLLÍTÁSOK ---
st.set_page_config(page_title="Premier League Elemzés", layout="wide")

# --- 2. SEGÉDFÜGGVÉNYEK ÉS DESIGN ---
def get_base64(file_path):
    try:
        with open(file_path, "rb") as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except: return ""

def set_design(main_bg):
    bin_str = get_base64(main_bg)
    if bin_str:
        st.markdown(f"""
            <style>
            .stApp {{
                background: linear-gradient(rgba(0, 0, 0, 0.7), rgba(0, 0, 0, 0.7)), 
                            url("data:image/jpg;base64,{bin_str}");
                background-size: cover;
                background-attachment: fixed;
            }}
            div[data-testid="stMetric"] {{
                background: rgba(255, 255, 255, 0.07) !important;
                backdrop-filter: blur(15px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                padding: 20px;
                border-radius: 20px;
            }}
            </style>
            """, unsafe_allow_html=True)

set_design('kepek/gyep.jpg')

# --- 3. ADATOK INICIALIZÁLÁSA ---
@st.cache_resource
def get_database_connection():
    # Ez a háttérben CSAK a helyi .db fájlt nyitja meg, ami 0.1 másodperc
    return DataLayer()

@st.cache_resource
def get_prediction_engine():
    # Ez CSAK beolvassa a már kész .json és .pkl fájlokat a lemezről, ami szintén 0.1 másodperc
    db = get_database_connection()
    return PredictionEngine(db)

# Szigorúan a cache-ből kérjük le őket
db = get_database_connection()
predictor = get_prediction_engine()
mode = 'avg_goals'

# --- 4. OLDALSÁV (SIDEBAR) ---
with st.sidebar:
    logo_side_data = get_base64("kepek/logo2.png")
    if logo_side_data:
        st.markdown(f'<div style="text-align: center;"><img src="data:image/png;base64,{logo_side_data}" style="width: 180px;"></div>', unsafe_allow_html=True)
    
    st.title("Vezérlőpult")
    st.divider()

    # Alapértelmezett beállítások a sima felhasználóknak
    try:
        res = db.con.execute("SELECT MIN(Date), MAX(Date) FROM matches").fetchone()
        min_date = pd.to_datetime(res[0]).date() if (res and not pd.isna(res[0])) else datetime.date(2020, 9, 1)
        default_date = pd.to_datetime(res[1]).date() if (res and not pd.isna(res[1])) else datetime.date.today()
    except:
        min_date = datetime.date(2020, 9, 1)
        default_date = datetime.date.today()

    formatted_date = default_date.strftime('%Y-%m-%d')

    st.subheader("🤖 Modell")
    algo = st.selectbox("Algoritmus:", options=['XGBoost', 'Logisztikus Regresszió', 'Poisson (Matematikai)'])

    st.divider()

    # 🔐 TITKOS ADMIN ZÓNA FEJLESZTÉSHEZ
    with st.expander("🔐 Fejlesztői / Admin felület"):
        admin_password = st.text_input("Admin jelszó:", type="password")
        
        if admin_password == "admin123":
            st.success("Sikeres admin belépés!")
            
            st.subheader("⏳ Időpont módosítása")
            selected_date = st.date_input("Záró dátum:", value=default_date, min_value=min_date, max_value=datetime.date.today(), width='stretch')
            formatted_date = selected_date.strftime('%Y-%m-%d')
            
            st.divider()
            st.subheader("⚙️ Karbantartás")
            
            if st.button("🧠 XGBoost Újratanítása (Optuna)", width='stretch'):
                with st.spinner("Optuna keresés és Ensemble tanítás folyamatban..."):
                    predictor.xgb.train(tune_hyperparams=True)
                    st.success("✅ A szuper-modell sikeresen betanítva!")
                    st.balloons()
                    st.rerun()
            
            if st.button("🧠 Logisztikus Regresszió Újratanítása", width='stretch'):
                with st.spinner("Modell tanítása folyamatban..."):
                     predictor.lr.train() # lr vagy ami a neve a PredictionEngine-ben
                     st.success("✅ Logisztikus modell sikeresen betanítva!")

            if st.button("📦 Adatbázis inicializálása", width='stretch'):
                db.update_data()
                st.success("Adatbázis újratöltve!")
                st.rerun()
        
        elif admin_password != "":
            st.error("Hibás jelszó!")

# A háttérben frissítjük a tabellát az érvényes dátumra
try:
    db.update_league_standings(up_to_date=formatted_date)
except:
    pass

# --- 5. FŐ TARTALOM ---
tab1, tab2 = st.tabs(["🔮 Mérkőzés Jóslás", "📊 Aktuális Tabella"])

with tab1:
    st.subheader("🏟️ Mérkőzés Elemzés")
    
    # Biztonságos csapatnév-lekérés hiba esetére
    try:
        teams_df = db.con.execute("SELECT team_name FROM league_standings").df()
        teams = sorted(teams_df['team_name'].tolist()) if not teams_df.empty else []
    except:
        teams = []
    
    if len(teams) > 0:
        c_home, c_away = st.columns(2)
        with c_home:
            home_team = st.selectbox("Hazai csapat", options=teams, index=0)
        with c_away:
            away_team = st.selectbox("Vendég csapat", options=teams, index=1)

        if st.button("🔮 Esélyek kiszámítása", width='stretch'):
            if home_team == away_team:
                st.warning("Válassz két különböző csapatot!")
            else:
                res = predictor.get_prediction(home_team, away_team, algorithm=algo, mode=mode)
                
                if res:
                    st.markdown(f"<h2 style='text-align:center; color:white;'>{home_team} vs {away_team}</h2>", unsafe_allow_html=True)
                    
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Hazai győzelem", f"{res['home_win_prob']:.1f}%")
                    m2.metric("Döntetlen", f"{res['draw_prob']:.1f}%")
                    m3.metric("Vendég győzelem", f"{res['away_win_prob']:.1f}%")
                    
                    # Grafikon
                    st.markdown('<div class="graph-container">', unsafe_allow_html=True)
                    df_plot = pd.DataFrame({
                        'Kimenetel': [home_team, 'Döntetlen', away_team],
                        'Esély (%)': [res['home_win_prob'], res['draw_prob'], res['away_win_prob']]
                    })
                    fig = px.bar(df_plot, x='Kimenetel', y='Esély (%)', color='Kimenetel',
                                 color_discrete_sequence=['#ff2882', '#999999', '#00ff85'], template="plotly_dark")
                    st.plotly_chart(fig, width='stretch')
                    st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ Az adatbázis még nincs inicializálva. Kérlek, lépj be az oldalsávon az Admin felületre, és kattints az 'Adatbázis inicializálása' gombra!")

with tab2:
    st.subheader("📊 Premier League Rangsor")
    
    standings = pd.DataFrame()
    try:
        standings = db.con.execute("SELECT * FROM league_standings ORDER BY points DESC, (gf-ga) DESC").df()
    except:
        pass
        
    if not standings.empty:
        # 1. Adatfeldolgozás
        standings.index = range(1, len(standings) + 1)
        standings = standings.reset_index().rename(columns={'index': 'Helyezés', 'team_name': 'Csapat', 'points': 'Pont', 'played': 'Meccs', 'won': 'GY', 'draw': 'D', 'lost': 'V', 'gf': 'RG', 'ga': 'KG'})
        standings['GK'] = standings['RG'] - standings['KG']
        standings['GK_disp'] = standings['GK'].apply(lambda x: f"+{x}" if x > 0 else str(x))

        show_full = st.checkbox("Minden adat mutatása", key="pl_full_view_pro")
        cols = ['Helyezés', 'Csapat', 'Pont', 'Meccs', 'GY', 'D', 'V', 'GK_disp']
        if show_full:
            cols = ['Helyezés', 'Csapat', 'Pont', 'Meccs', 'GY', 'D', 'V', 'RG', 'KG', 'GK_disp']
        
        df_final = standings[cols].rename(columns={'GK_disp': 'GK'})
        table_html = df_final.to_html(index=False, border=0)

        # 2. A stadionos HTML kód A JELMAGYARÁZATTAL
        stadium_code = f"""
        <div style="position: relative; width: 100%; border-radius: 20px; overflow: hidden; background: #000; font-family: 'Segoe UI', sans-serif; border: 1px solid rgba(0, 212, 255, 0.3);">
            <div style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; background-image: url('https://img.freepik.com/premium-photo/football-stadium-night-lights-green-field-fog-purple-flare_485374-16350.jpg'); background-size: cover; background-position: center; filter: blur(6px) brightness(0.35); z-index: 1;"></div>
            <div style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; background: linear-gradient(135deg, rgba(30, 0, 90, 0.5), rgba(0, 10, 40, 0.7)); z-index: 2;"></div>
            <div style="position: relative; z-index: 3; padding: 20px; overflow-x: auto;">
                <style>
                    table {{ width: 100%; border-collapse: collapse; color: white; }}
                    th {{ text-align: left; padding: 15px; background: rgba(255,255,255,0.05); border-bottom: 1px solid rgba(255,255,255,0.2); text-transform: uppercase; font-size: 10px; letter-spacing: 1px; }}
                    td {{ padding: 12px; border-bottom: 1px solid rgba(255,255,255,0.05); font-size: 14px; }}
                    
                    /* Zóna jelölések */
                    tr:nth-child(-n+5) td:first-child {{ border-left: 4px solid #00d4ff; padding-left: 15px; color: #00d4ff; font-weight: bold; }}
                    tr:nth-child(6) td:first-child, tr:nth-child(7) td:first-child {{ border-left: 4px solid #ffa500; padding-left: 15px; color: #ffa500; }}
                    tr:nth-child(8) td:first-child {{ border-left: 4px solid #00ff00; padding-left: 15px; color: #00ff00; }}
                    tr:nth-last-child(-n+3) td:first-child {{ border-left: 4px solid #ff4b4b; padding-left: 15px; color: #ff4b4b; }}

                    /* Jelmagyarázat stílusa */
                    .legend {{
                        display: flex; gap: 15px; flex-wrap: wrap; margin-top: 20px;
                        padding-top: 15px; border-top: 1px solid rgba(255,255,255,0.1);
                        font-size: 12px; color: #ccc;
                    }}
                    .legend-item {{ display: flex; align-items: center; gap: 5px; }}
                    .dot {{ width: 8px; height: 8px; border-radius: 2px; }}
                </style>
                
                {table_html}

                <div class="legend">
                    <div class="legend-item"><div class="dot" style="background:#00d4ff"></div> Bajnokok Ligája (Főtábla) </div>
                    <div class="legend-item"><div class="dot" style="background:#ffa500"></div> Európa Liga (Főtábla)</div>
                    <div class="legend-item"><div class="dot" style="background:#00ff00"></div> Konferencia Liga (Selejtező)</div>
                    <div class="legend-item"><div class="dot" style="background:#ff4b4b"></div> Kieső</div>
                </div>
            </div>
        </div>
        """
        st.html(stadium_code)
    else:
        st.info("ℹ️ A tabella jelenleg nem elérhető. Az adatbázis inicializálása után a rangsor automatikusan betöltődik.")