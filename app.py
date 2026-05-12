import streamlit as st
import pandas as pd
import base64
import plotly.express as px
from database import DataLayer
from predictor import PredictionEngine

# 1. Alapbeállítások
st.set_page_config(page_title="Premier League Elemzés", layout="wide")

# --- HÁTTÉR ÉS STÍLUS BEÁLLÍTÁSA ---
def set_design(main_bg):
    try:
        with open(main_bg, "rb") as f:
            bin_str = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <style>
            /* Gyep háttér */
            .stApp {{
                background: linear-gradient(rgba(0, 0, 0, 0.6), rgba(0, 0, 0, 0.6)), 
                            url("data:image/jpg;base64,{bin_str}");
                background-size: cover;
                background-attachment: fixed;
            }}

            /* Üveg-hatású statisztikai kártyák */
            div[data-testid="stMetric"] {{
                background: rgba(255, 255, 255, 0.07) !important;
                backdrop-filter: blur(15px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                padding: 20px;
                border-radius: 20px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.5);
            }}

            /* Üveg-hatású konténer a grafikonnak */
            .graph-container {{
                background: rgba(255, 255, 255, 0.05);
                backdrop-filter: blur(15px);
                border: 1px solid rgba(255, 255, 255, 0.1);
                padding: 20px;
                border-radius: 20px;
                margin-top: 20px;
            }}

            /* Tabok stílusa */
            .stTabs [data-baseweb="tab-list"] {{
                gap: 10px;
            }}
            .stTabs [data-baseweb="tab"] {{
                background-color: rgba(255, 255, 255, 0.05);
                border-radius: 10px 10px 0px 0px;
                padding: 10px 20px;
                color: white;
            }}
            </style>
            """,
            unsafe_allow_html=True
        )
    except FileNotFoundError:
        st.warning("A gyep.jpg nem található a mappában!")

set_design('kepek/gyep.jpg')

# --- FEJLÉC ---

def get_base64_of_bin_file(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

img_base_64 = get_base64_of_bin_file("kepek/logo.png") 
logo_html_src = f"data:image/png;base64,{img_base_64}"

st.markdown(
    f"""
    <div style="
        display: flex; 
        align-items: center; 
        background-color: #37003c; /* Ez a hivatalos PL sötétlila */
        padding: 20px; 
        border-radius: 15px; 
        margin-bottom: 30px; 
        border-bottom: 4px solid #00ff85;
    ">
        <img src="{logo_html_src}" style="
            width: 250px; 
            margin-right: 25px;
            /* Nincs szűrő, hogy látszódjon az eredeti kép */
        ">
        <div style="display: flex; flex-direction: column;">
            <h1 style="margin: 0; color: white; font-family: 'Segoe UI', sans-serif; letter-spacing: 2px; text-transform: uppercase; font-size: 2.2rem; font-weight: 800;">
                Premier League
            </h1>
            <span style="color: #00ff85; font-weight: 600; letter-spacing: 1px; font-size: 1rem;">
                Adatvezérelt Predikciós Rendszer
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# 2. Adatrétegek betöltése
@st.cache_resource
def init_layers():
    db = DataLayer()
    pred = PredictionEngine(db)
    return db, pred

db, predictor = init_layers()

# --- OLDALSÁV (SIDEBAR) ---
def get_base64(file_path):
    with open(file_path, "rb") as f:
        data = f.read()
    return base64.b64encode(data).decode()

# Beolvassuk a logót (ügyelj az útvonalra!)
logo_base64 = get_base64("kepek/logo2.png")
logo_url = f"data:image/png;base64,{logo_base64}"

with st.sidebar:
    # Negatív margókkal feltoljuk a bal felső sarokba
    st.markdown(f"""
        <div style="text-align: left; margin-top: -70px; margin-left: -25px;">
            <img src="{logo_url}" style="width: 300px;">
        </div>
    """, unsafe_allow_html=True)
    
    # A cím jöhet kicsit lejjebb, vagy szintén HTML-lel, hogy passzoljon
    st.markdown('<h2 style="margin-top: 10px; color: white;"> Vezérlőpult</h2>', unsafe_allow_html=True)
    
    
    st.divider()

    # 1. Időpontválasztó (Backtesting)
    st.subheader("⏳ Dátum választó")
    st.info("Állítsd be a dátumot a visszamenőleges elemzéshez!")
    
    # Dátumhatárok lekérése az adatbázisból
    min_date_val = db.con.execute("SELECT MIN(Date) FROM matches").fetchone()[0]
    max_date_val = db.con.execute("SELECT MAX(Date) FROM matches").fetchone()[0]
    
    min_date = pd.to_datetime(min_date_val) if min_date_val else pd.to_datetime("2025-08-01")
    max_date = pd.to_datetime(max_date_val) if max_date_val else pd.to_datetime("2026-05-31")
    
    selected_date = st.date_input(
        "Elemzés záró dátuma:",
        value=max_date,
        min_value=min_date,
        max_value=max_date
    )

    # FONTOS: A háttérben frissítjük a tabellát a kiválasztott dátumig, 
    # hogy a Poisson modell már csak ezeket az adatokat lássa!
    db.update_league_standings(up_to_date=selected_date.strftime('%Y-%m-%d'))

    st.divider()

    # 2. MODELL BEÁLLÍTÁSAI
    st.subheader("🤖 Modell Paraméterek")
    mode = st.selectbox(
        "Elemzési mód:",
        options=['avg_goals', 'avg_5', 'avg_10'],
        format_func=lambda x: {
            'avg_goals': "Szezon átlag",
            'avg_5': "Utolsó 5 meccs (Forma)",
            'avg_10': "Utolsó 10 meccs"
        }[x]
    )
    
    algo = st.selectbox(
        "Algoritmus:",
        options=['Poisson (Matematikai)', 'Logisztikus Regresszió (Fejlesztés alatt)', 'XGBoost (Fejlesztés alatt)']
    )

    st.divider()

    # 3. ADATOK FRISSÍTÉSE
    if st.button("🔄 Adatok frissítése a netről", use_container_width=True):
        with st.spinner("Frissítés..."):
            db.update_data()
            db.update_league_standings()
            st.success("Adatbázis frissítve!")
            st.rerun()

# --- FÜLEKRE BONTOTT ELRENDEZÉS ---
tab1, tab2 = st.tabs(["🔮 Mérkőzés Jóslás", "📊 Aktuális Tabella"])

with tab1:
    st.subheader("🏟️ Válassz mérkőzést")
    col1, col2 = st.columns(2)

    teams = db.con.execute("SELECT team_name FROM league_standings ORDER BY team_name").df()['team_name'].tolist()

    with col1:
        home_team = st.selectbox("Hazai csapat", options=teams, index=0)
    with col2:
        away_team = st.selectbox("Vendég csapat", options=teams, index=1)

    if st.button("🔮 Esélyek kiszámítása", use_container_width=True):
        if home_team == away_team:
            st.warning("Válassz két különböző csapatot!")
        else:
            res = predictor.get_prediction(home_team, away_team, mode=mode)
            if res:
                # Modern Eredményjelző (xG)
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: center; align-items: center; gap: 40px; margin: 40px 0; background: rgba(0,0,0,0.3); padding: 20px; border-radius: 15px; border: 1px solid rgba(255,255,255,0.1);">
                        <div style="text-align: center;">
                            <h3 style="margin:0; color: white;">{home_team}</h3>
                            <h1 style="font-size: 50px; color: #ff2882; margin:0;">{res['home_exp']}</h1>
                            <small style="color: #ccc;">várható gól (xG)</small>
                        </div>
                        <div style="font-size: 30px; font-weight: bold; color: #00ff85;">VS</div>
                        <div style="text-align: center;">
                            <h3 style="margin:0; color: white;">{away_team}</h3>
                            <h1 style="font-size: 50px; color: #00ff85; margin:0;">{res['away_exp']}</h1>
                            <small style="color: #ccc;">várható gól (xG)</small>
                        </div>
                    </div>
                    """, 
                    unsafe_allow_html=True
                )

                # Üveg-kártyák az esélyekhez
                m1, m2, m3 = st.columns(3)
                m1.metric("Hazai győzelem", f"{res['home_win_prob']}%")
                m2.metric("Döntetlen esélye", f"{res['draw_prob']}%")
                m3.metric("Vendég győzelem", f"{res['away_win_prob']}%")
                
                # --- ÜVEG-HATÁSÚ GRAFIKON ---
                st.markdown('<div class="graph-container">', unsafe_allow_html=True)
                
                df_plot = pd.DataFrame({
                    'Kimenetel': [home_team, 'Döntetlen', away_team],
                    'Esély (%)': [res['home_win_prob'], res['draw_prob'], res['away_win_prob']]
                })
                
                fig = px.bar(df_plot, x='Kimenetel', y='Esély (%)', color='Kimenetel', 
                             color_discrete_sequence=['#ff2882', '#999999', '#00ff85'],
                             template="plotly_dark",
                             title="Győzelmi esélyek eloszlása")
                
                # Grafikon hátterének átlátszóvá tétele
                fig.update_layout(
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    margin=dict(t=50, b=20, l=20, r=20),
                    font=dict(color="white")
                )
                
                st.plotly_chart(fig, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

with tab2:
    st.subheader("📊 Premier League Rangsor")
    
    standings = db.con.execute("SELECT * FROM league_standings ORDER BY points DESC, (gf-ga) DESC").df()
    standings.index = range(1, len(standings) + 1)
    standings.index.name = "Helyezés"

    standings = standings.rename(columns={
        'team_name': 'Csapat',
        'points': 'Pont',
        'played': 'Mérkőzés',
        'won': 'GYőzelem',
        'draw': 'Döntetlen',
        'lost': 'Vereség',
        'gf': 'Rúgott gól',
        'ga': 'Kapott gól',
    })

    basic_columns = ['Csapat', 'Pont', 'Mérkőzés', 'GYőzelem', 'Döntetlen', 'Vereség']

    show_full = st.checkbox("Minden adat mutatása (Gólok, Átlagok)")
    
    if show_full:
        st.dataframe(standings, use_container_width=True)
    else:
        display_cols = [col for col in basic_columns if col in standings.columns]
        st.dataframe(standings[display_cols], use_container_width=True)