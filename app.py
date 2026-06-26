import streamlit as st
import pandas as pd
import base64
import datetime
import plotly.express as px
import plotly.graph_objects as go
import json
import os
from database import DataLayer
from predictor import PredictionEngine

# ════════════════════════════════════════════════════════════
#  ALAPBEÁLLÍTÁSOK
# ════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Premier League · Predikciós Rendszer",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ════════════════════════════════════════════════════════════
#  CSAPATLOGÓ LEKÉPZÉS
#  (kepek/csapatkepek/ mappából)
# ════════════════════════════════════════════════════════════
TEAM_LOGO_FILES = {
    'Arsenal':          'arsenal.football-logos.cc.png',
    'Aston Villa':      'aston-villa.football-logos.cc.png',
    'Bournemouth':      'bournemouth.football-logos.cc.png',
    'Brentford':        'brentford.football-logos.cc.png',
    'Brighton':         'brighton.football-logos.cc.png',
    'Chelsea':          'chelsea.football-logos.cc.png',
    'Crystal Palace':   'crystal-palace.football-logos.cc.png',
    'Everton':          'everton.football-logos.cc.png',
    'Fulham':           'fulham.football-logos.cc.png',
    'Ipswich':          'ipswich-town.football-logos.cc.png',
    'Leicester':        'leicester-city.football-logos.cc.png',
    'Liverpool':        'liverpool.football-logos.cc.png',
    'Luton':            'luton-town.football-logos.cc.png',
    'Man City':         'manchester-city.football-logos.cc.png',
    'Man United':       'manchester-united.football-logos.cc.png',
    'Newcastle':        'newcastle-united.football-logos.cc.png',
    "Nott'm Forest":    'nottingham-forest.football-logos.cc.png',
    'Southampton':      'southampton.football-logos.cc.png',
    'Sunderland':       'sunderland.football-logos.cc.png',
    'Tottenham':        'tottenham-hotspur.football-logos.cc.png',
    'West Ham':         'west-ham-united.football-logos.cc.png',
    'Wolves':           'wolverhampton-wanderers.football-logos.cc.png',
    'Burnley':          'burnley.football-logos.cc.png',
    'Leeds':            'leeds-united.football-logos.cc.png',
    'Norwich':          'norwich-city.football-logos.cc.png',
    'Sheffield United': 'sheffield-united.football-logos.cc.png',
    'Watford':          'watford.football-logos.cc.png',
    'West Brom':        'west-bromwich-albion.png',
}

LOGO_FOLDER = "kepek/csapatkepek/64x64"

def get_team_logo_b64(team_name):
    filename = TEAM_LOGO_FILES.get(team_name, '')
    if not filename:
        return ''
    path = os.path.join(LOGO_FOLDER, filename)
    return get_base64(path)

def team_logo_html(team_name, size=40):
    b64 = get_team_logo_b64(team_name)
    if b64:
        return (f'<img src="data:image/png;base64,{b64}" '
                f'style="width:{size}px;height:{size}px;object-fit:contain;'
                f'vertical-align:middle;margin-right:8px;">')
    return f'<span style="font-size:{size//2}px;margin-right:6px;">⚽</span>'

# ════════════════════════════════════════════════════════════
#  DESIGN – CSS injektálás
# ════════════════════════════════════════════════════════════
def get_base64(file_path):
    try:
        with open(file_path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except:
        return ""

def inject_css(bg_path="kepek/gyep.jpg"):
    bg = get_base64(bg_path)
    bg_style = f"""
        background: linear-gradient(rgba(8,6,18,0.88), rgba(8,6,18,0.95)),
                    url("data:image/jpg;base64,{bg}");
        background-size: cover;
        background-attachment: fixed;
    """ if bg else "background: #08060f;"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

    /* ── ROOT ── */
    .stApp {{
        {bg_style}
        color: #e8e4f0;
        font-family: 'Inter', sans-serif;
    }}
    * {{ box-sizing: border-box; }}

    /* ── SIDEBAR FIX – soha ne tűnjön el ── */
    [data-testid="stSidebar"] {{
        background: rgba(12, 9, 28, 0.97) !important;
        border-right: 1px solid rgba(120,80,220,0.18) !important;
        min-width: 260px !important;
        transform: none !important;
        visibility: visible !important;
        display: block !important;
    }}
    /* Sidebar collapse gomb elrejtése */
    [data-testid="collapsedControl"] {{
        display: none !important;
    }}
    button[kind="header"] {{
        display: none !important;
    }}
    [data-testid="stSidebarNav"] {{
        display: block !important;
    }}
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {{ color: #c8bfe8 !important; }}

    /* ── TABS ── */
    .stTabs [data-baseweb="tab-list"] {{
        background: rgba(22,16,45,0.7);
        border-radius: 14px;
        padding: 4px;
        border: 1px solid rgba(120,80,220,0.2);
        gap: 4px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent;
        border-radius: 10px;
        color: #9988bb;
        font-weight: 600;
        font-size: 14px;
        padding: 8px 20px;
        border: none;
    }}
    .stTabs [aria-selected="true"] {{
        background: linear-gradient(135deg, #6c3fc5, #4a2a9e) !important;
        color: #ffffff !important;
        box-shadow: 0 2px 12px rgba(108,63,197,0.4);
    }}

    /* ── BUTTONS ── */
    .stButton > button {{
        background: linear-gradient(135deg, #6c3fc5 0%, #9b59f5 100%);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        font-size: 15px;
        padding: 12px 28px;
        transition: all 0.2s ease;
        width: 100%;
        letter-spacing: 0.3px;
    }}
    .stButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(108,63,197,0.55);
        background: linear-gradient(135deg, #7c4fd5 0%, #ab69ff 100%);
    }}
    .stButton > button:active {{
        transform: translateY(0px);
    }}

    /* ── FORM SUBMIT BUTTON ── */
    .stFormSubmitButton > button {{
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 12px 28px !important;
        width: 100% !important;
        font-size: 15px !important;
    }}
    .stFormSubmitButton > button:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(0,184,148,0.45) !important;
    }}

    /* ── SELECTBOX / INPUT ── */
    .stSelectbox [data-baseweb="select"] > div,
    .stTextInput > div > div > input {{
        background: rgba(22,16,45,0.8) !important;
        border: 1px solid rgba(120,80,220,0.3) !important;
        border-radius: 10px !important;
        color: #e8e4f0 !important;
    }}

    /* ── METRICS ── */
    div[data-testid="stMetric"] {{
        background: rgba(22,16,45,0.75) !important;
        backdrop-filter: blur(20px);
        border: 1px solid rgba(108,63,197,0.3);
        padding: 20px 24px;
        border-radius: 16px;
        transition: border-color 0.2s;
    }}
    div[data-testid="stMetric"]:hover {{
        border-color: rgba(108,63,197,0.6);
    }}
    div[data-testid="stMetricLabel"] {{ color: #9988bb !important; font-size: 12px !important; text-transform: uppercase; letter-spacing: 1px; }}
    div[data-testid="stMetricValue"] {{ color: #ffffff !important; font-family: 'Space Grotesk', sans-serif; font-size: 28px !important; }}

    /* ── DATAFRAME ── */
    .stDataFrame {{ border-radius: 14px; overflow: hidden; }}
    [data-testid="stDataFrameResizable"] {{
        background: rgba(14,10,32,0.85) !important;
        border: 1px solid rgba(108,63,197,0.25) !important;
        border-radius: 14px !important;
    }}

    /* ── DIVIDER ── */
    hr {{ border-color: rgba(108,63,197,0.2) !important; margin: 16px 0; }}

    /* ── EXPANDER ── */
    details {{
        background: rgba(14,10,32,0.7) !important;
        border: 1px solid rgba(120,80,220,0.2) !important;
        border-radius: 12px !important;
    }}

    /* ── TOAST / ALERTS ── */
    .stAlert {{
        border-radius: 12px !important;
        border: none !important;
    }}

    /* ═══════════════════════════════
       CUSTOM COMPONENT CLASSES
    ═══════════════════════════════ */

    /* Header banner */
    .pl-header {{
        background: linear-gradient(135deg, #1a0f3a 0%, #0d0920 50%, #120830 100%);
        border: 1px solid rgba(108,63,197,0.35);
        border-radius: 20px;
        padding: 28px 36px;
        display: flex;
        align-items: center;
        gap: 24px;
        margin-bottom: 8px;
        position: relative;
        overflow: hidden;
    }}
    .pl-header::before {{
        content: '';
        position: absolute;
        top: -40px; right: -40px;
        width: 200px; height: 200px;
        background: radial-gradient(circle, rgba(108,63,197,0.25) 0%, transparent 70%);
        pointer-events: none;
    }}
    .pl-header-text h1 {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 4px 0;
        line-height: 1.1;
    }}
    .pl-header-text p {{
        color: #9b59f5;
        font-size: 13px;
        font-weight: 600;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin: 0;
    }}

    /* Profile card */
    .profile-card {{
        background: linear-gradient(160deg, #1f1540 0%, #130d2a 100%);
        border: 1px solid rgba(108,63,197,0.4);
        border-radius: 20px;
        padding: 28px 24px;
        text-align: center;
        position: relative;
        overflow: hidden;
    }}
    .profile-card::after {{
        content: '';
        position: absolute;
        bottom: -20px; right: -20px;
        width: 100px; height: 100px;
        background: radial-gradient(circle, rgba(155,89,245,0.15) 0%, transparent 70%);
    }}
    .profile-avatar {{
        width: 72px; height: 72px;
        border-radius: 50%;
        background: linear-gradient(135deg, #6c3fc5, #9b59f5);
        display: flex; align-items: center; justify-content: center;
        font-size: 30px;
        margin: 0 auto 14px;
        border: 3px solid rgba(155,89,245,0.5);
        box-shadow: 0 0 20px rgba(108,63,197,0.4);
    }}
    .profile-name {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 700;
        color: #fff;
        margin: 0 0 4px;
    }}
    .badge-analyst {{
        display: inline-block;
        background: linear-gradient(135deg, #f39c12, #e67e22);
        color: #000;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.5px;
        margin-bottom: 16px;
        text-transform: uppercase;
    }}
    .level-label {{
        font-size: 12px;
        color: #9988bb;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }}
    .level-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #fff;
        margin-bottom: 8px;
    }}
    .xp-bar-bg {{
        background: rgba(108,63,197,0.2);
        border-radius: 6px;
        height: 8px;
        width: 100%;
        margin-bottom: 6px;
    }}
    .xp-bar-fill {{
        background: linear-gradient(90deg, #6c3fc5, #9b59f5);
        border-radius: 6px;
        height: 8px;
        transition: width 0.5s ease;
    }}
    .xp-text {{
        font-size: 12px;
        color: #9b59f5;
        font-weight: 600;
    }}

    /* Stat mini cards */
    .stat-card {{
        background: rgba(22,16,45,0.8);
        border: 1px solid rgba(108,63,197,0.25);
        border-radius: 16px;
        padding: 18px 14px;
        text-align: center;
        transition: all 0.2s;
        height: 100%;
    }}
    .stat-card:hover {{
        border-color: rgba(108,63,197,0.55);
        transform: translateY(-2px);
    }}
    .stat-label {{
        font-size: 11px;
        color: #7766aa;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 6px;
    }}
    .stat-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 26px;
        font-weight: 700;
        margin-bottom: 4px;
    }}
    .stat-sub {{
        font-size: 11px;
        color: #665599;
    }}

    /* Match card */
    .match-card {{
        background: linear-gradient(160deg, #1a1035 0%, #110c28 100%);
        border: 1px solid rgba(108,63,197,0.3);
        border-radius: 20px;
        padding: 28px;
        margin-bottom: 20px;
    }}

    /* Team vs display */
    .match-vs-row {{
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 20px;
        margin: 20px 0;
    }}
    .team-name-big {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #fff;
        text-align: center;
        flex: 1;
    }}
    .vs-badge {{
        background: rgba(108,63,197,0.3);
        border: 1px solid rgba(108,63,197,0.4);
        border-radius: 10px;
        padding: 6px 14px;
        font-size: 14px;
        font-weight: 700;
        color: #9b59f5;
    }}

    /* Probability bars */
    .prob-container {{
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 12px;
        margin: 20px 0;
    }}
    .prob-item {{
        background: rgba(14,10,32,0.6);
        border-radius: 14px;
        padding: 16px 12px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.07);
    }}
    .prob-label {{
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #7766aa;
        margin-bottom: 8px;
    }}
    .prob-value {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 28px;
        font-weight: 700;
    }}
    .prob-bar-bg {{
        height: 6px;
        background: rgba(255,255,255,0.08);
        border-radius: 3px;
        margin-top: 10px;
    }}

    /* Tipping form section */
    .tip-section {{
        background: rgba(14,10,32,0.55);
        border: 1px solid rgba(108,63,197,0.25);
        border-radius: 16px;
        padding: 22px 24px;
        margin-top: 16px;
    }}
    .section-title {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 16px;
        font-weight: 700;
        color: #c8b8ff;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}

    /* History table wrapper */
    .history-header {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #fff;
        margin-bottom: 6px;
    }}
    .history-sub {{
        color: #7766aa;
        font-size: 14px;
        margin-bottom: 20px;
    }}

    /* Standings table */
    .standings-wrap {{
        position: relative;
        border-radius: 20px;
        overflow: hidden;
        border: 1px solid rgba(108,63,197,0.3);
    }}
    .standings-bg {{
        position: absolute; inset: 0;
        background-image: url('https://img.freepik.com/premium-photo/football-stadium-night-lights-green-field-fog-purple-flare_485374-16350.jpg');
        background-size: cover;
        background-position: center;
        filter: blur(6px) brightness(0.25);
        z-index: 1;
    }}
    .standings-overlay {{
        position: absolute; inset: 0;
        background: linear-gradient(135deg, rgba(30,0,90,0.55), rgba(0,10,40,0.75));
        z-index: 2;
    }}
    .standings-content {{
        position: relative;
        z-index: 3;
        padding: 24px;
        overflow-x: auto;
    }}

    /* ── FIXTURES FÜL ── */
    .fixtures-header {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 22px;
        font-weight: 700;
        color: #fff;
        margin-bottom: 4px;
    }}
    .fixtures-sub {{
        color: #7766aa;
        font-size: 13px;
        margin-bottom: 20px;
    }}
    .fixture-day-label {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 13px;
        font-weight: 700;
        color: #9b59f5;
        text-transform: uppercase;
        letter-spacing: 2px;
        padding: 6px 0 8px;
        border-bottom: 1px solid rgba(108,63,197,0.2);
        margin-bottom: 10px;
        margin-top: 18px;
    }}
    .fixture-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: rgba(22,16,45,0.7);
        border: 1px solid rgba(108,63,197,0.18);
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 8px;
        transition: border-color 0.2s, transform 0.15s;
        cursor: pointer;
    }}
    .fixture-row:hover {{
        border-color: rgba(108,63,197,0.5);
        transform: translateY(-1px);
    }}
    .fixture-team-block {{
        display: flex;
        align-items: center;
        gap: 10px;
        flex: 1;
    }}
    .fixture-team-name {{
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 15px;
        color: #fff;
    }}
    .fixture-score {{
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 700;
        color: #fff;
        min-width: 70px;
        text-align: center;
    }}
    .fixture-score-dash {{
        font-size: 14px;
        color: #7766aa;
        font-weight: 400;
    }}
    .fixture-time {{
        font-size: 13px;
        color: #9988bb;
        font-weight: 600;
        min-width: 50px;
        text-align: center;
    }}
    .fixture-tip-btn {{
        background: linear-gradient(135deg, #6c3fc5, #9b59f5);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 5px 14px;
        font-size: 12px;
        font-weight: 700;
        cursor: pointer;
        margin-left: 12px;
        letter-spacing: 0.3px;
    }}
    .fixture-badge-played {{
        background: rgba(46,204,113,0.15);
        border: 1px solid rgba(46,204,113,0.3);
        color: #2ecc71;
        border-radius: 8px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    .fixture-badge-upcoming {{
        background: rgba(108,63,197,0.15);
        border: 1px solid rgba(108,63,197,0.3);
        color: #9b59f5;
        border-radius: 8px;
        padding: 3px 10px;
        font-size: 11px;
        font-weight: 700;
    }}
    .refresh-info {{
        font-size: 12px;
        color: #554488;
        margin-top: 6px;
        margin-bottom: 14px;
    }}
    .no-fixtures {{
        text-align: center;
        padding: 48px 0;
        color: #7766aa;
        font-size: 15px;
    }}

    /* Radio button overrides */
    .stRadio > div {{ gap: 8px !important; }}
    .stRadio [data-testid="stMarkdownContainer"] p {{ color: #c8b8ff !important; }}

    /* Scrollbar */
    ::-webkit-scrollbar {{ width: 6px; height: 6px; }}
    ::-webkit-scrollbar-track {{ background: rgba(14,10,32,0.4); }}
    ::-webkit-scrollbar-thumb {{ background: rgba(108,63,197,0.5); border-radius: 3px; }}

    /* Hide Streamlit branding */
    #MainMenu, footer, header {{ visibility: hidden; }}
    </style>
    """, unsafe_allow_html=True)

inject_css()

# ════════════════════════════════════════════════════════════
#  FIXTURES BETÖLTÉS / FRISSÍTÉS
# ════════════════════════════════════════════════════════════
FIXTURES_FILE = "fixtures_2526.json"

def load_fixtures():
    """Betölti a cache-elt fixtures JSON-t, vagy üres listát ad vissza."""
    if not os.path.exists(FIXTURES_FILE):
        return [], None
    try:
        with open(FIXTURES_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('fixtures', []), data.get('fetched_at', '')
    except Exception:
        return [], None

def refresh_fixtures():
    """Letölti az Understat API-ról a friss meccsnaptárat és elmenti."""
    try:
        from understatapi import UnderstatClient
        import datetime as dt

        TEAM_MAP = {
            'Manchester City': 'Man City', 'Manchester United': 'Man United',
            'Newcastle United': 'Newcastle', 'Nottingham Forest': "Nott'm Forest",
            'Wolverhampton Wanderers': 'Wolves', 'Sheffield United': 'Sheffield United',
            'West Bromwich Albion': 'West Brom', 'Leicester City': 'Leicester',
            'Leeds United': 'Leeds', 'Burnley': 'Burnley', 'Norwich City': 'Norwich',
            'Watford': 'Watford', 'Luton Town': 'Luton', 'Tottenham Hotspur': 'Tottenham',
            'Brighton': 'Brighton', 'Bournemouth': 'Bournemouth', 'Brentford': 'Brentford',
            'Fulham': 'Fulham', 'Aston Villa': 'Aston Villa', 'Crystal Palace': 'Crystal Palace',
            'Everton': 'Everton', 'Southampton': 'Southampton', 'Arsenal': 'Arsenal',
            'Chelsea': 'Chelsea', 'Liverpool': 'Liverpool', 'West Ham': 'West Ham',
            'Ipswich': 'Ipswich', 'Ipswich Town': 'Ipswich', 'Sunderland': 'Sunderland',
        }

        client = UnderstatClient()
        raw = client.league(league="EPL").get_match_data(season="2025")

        fixtures = []
        for m in raw:
            try:
                home_raw = m['h']['title']
                away_raw = m['a']['title']
                home = TEAM_MAP.get(home_raw, home_raw)
                away = TEAM_MAP.get(away_raw, away_raw)
                dt_str = m.get('datetime', '')
                try:
                    d = dt.datetime.fromisoformat(dt_str)
                    date_str = d.strftime('%Y-%m-%d')
                    time_str = d.strftime('%H:%M')
                except Exception:
                    date_str = dt_str[:10] if len(dt_str) >= 10 else dt_str
                    time_str = ''

                is_result = m.get('isResult', False)
                entry = {
                    'id': m.get('id', ''), 'date': date_str, 'time': time_str,
                    'home': home, 'away': away, 'is_result': is_result,
                }
                if is_result:
                    h_g = int(m.get('goals', {}).get('h', 0) or 0)
                    a_g = int(m.get('goals', {}).get('a', 0) or 0)
                    entry['home_goals'] = h_g
                    entry['away_goals'] = a_g
                    entry['result'] = 'H' if h_g > a_g else ('D' if h_g == a_g else 'A')
                else:
                    entry['home_goals'] = None
                    entry['away_goals'] = None
                    entry['result'] = None
                fixtures.append(entry)
            except Exception:
                continue

        fixtures.sort(key=lambda x: x['date'])
        with open(FIXTURES_FILE, 'w', encoding='utf-8') as f:
            json.dump({
                'fetched_at': dt.datetime.now().isoformat(),
                'season': '2025/2026',
                'fixtures': fixtures
            }, f, ensure_ascii=False, indent=2)

        return fixtures, dt.datetime.now().isoformat()
    except Exception as e:
        return None, str(e)

# ════════════════════════════════════════════════════════════
#  BACKEND – cache-elt példányok
# ════════════════════════════════════════════════════════════
@st.cache_resource
def get_db():
    return DataLayer()

@st.cache_resource
def get_predictor():
    return PredictionEngine(get_db())

db        = get_db()
predictor = get_predictor()

# ════════════════════════════════════════════════════════════
#  PROFIL – fájlalapú perzisztencia
# ════════════════════════════════════════════════════════════
PROFILE_FILE = "user_profile.json"

def load_profile():
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "username": "Gergő",
        "user_level": 1,
        "user_xp": 0,
        "correct_tips": 0,
        "total_tips": 0,
        "max_streak": 0,
        "current_streak": 0,
        "history": []
    }

def save_profile(data):
    with open(PROFILE_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

if "profile" not in st.session_state:
    st.session_state.profile = load_profile()

prof = st.session_state.profile

# ════════════════════════════════════════════════════════════
#  SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    logo_b64 = get_base64("kepek/logo2.png")
    if logo_b64:
        st.markdown(
            f'<div style="text-align:center;margin-bottom:8px;">'
            f'<img src="data:image/png;base64,{logo_b64}" style="width:160px;"></div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div style="text-align:center;font-size:40px;margin-bottom:8px;">⚽</div>',
            unsafe_allow_html=True
        )

    st.markdown(
        '<p style="text-align:center;color:#6c3fc5;font-weight:700;font-size:12px;'
        'letter-spacing:2px;text-transform:uppercase;margin-bottom:20px;">'
        'Predikciós Rendszer</p>',
        unsafe_allow_html=True
    )
    st.divider()

    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    st.markdown(f"""
        <div style="background:rgba(22,16,45,0.8);border:1px solid rgba(108,63,197,0.3);
                    border-radius:14px;padding:14px 16px;margin-bottom:16px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                <div style="width:38px;height:38px;border-radius:50%;
                            background:linear-gradient(135deg,#6c3fc5,#9b59f5);
                            display:flex;align-items:center;justify-content:center;font-size:18px;">👤</div>
                <div>
                    <div style="font-weight:700;color:#fff;font-size:14px;">{prof['username']}</div>
                    <div style="font-size:11px;color:#9b59f5;">Szint {prof['user_level']} · Analyst Pro</div>
                </div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#9988bb;margin-bottom:6px;">
                <span>XP: {prof['user_xp']} / 1000</span>
                <span>Találati arány: {win_rate}%</span>
            </div>
            <div style="background:rgba(108,63,197,0.2);border-radius:4px;height:6px;">
                <div style="background:linear-gradient(90deg,#6c3fc5,#9b59f5);border-radius:4px;
                            height:6px;width:{min(100,int(prof['user_xp']/1000*100))}%;"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.subheader("🤖 Modell választó")
    algo = st.selectbox(
        "Algoritmus:",
        options=["XGBoost", "Logisztikus Regresszió", "Poisson (Matematikai)"],
        label_visibility="collapsed"
    )

    st.divider()

    try:
        res = db.con.execute("SELECT MIN(Date), MAX(Date) FROM matches").fetchone()
        min_date     = pd.to_datetime(res[0]).date() if res and not pd.isna(res[0]) else datetime.date(2020, 9, 1)
        default_date = pd.to_datetime(res[1]).date() if res and not pd.isna(res[1]) else datetime.date.today()
    except:
        min_date     = datetime.date(2020, 9, 1)
        default_date = datetime.date.today()

    formatted_date = default_date.strftime("%Y-%m-%d")

    with st.expander("🔐 Admin felület"):
        pw = st.text_input("Jelszó:", type="password")
        if pw == "admin123":
            st.success("Admin belépés sikeres!")
            sel_date = st.date_input("Vizsgált záró dátum:", value=default_date,
                                     min_value=min_date, max_value=datetime.date.today())
            formatted_date = sel_date.strftime("%Y-%m-%d")
            st.divider()
            if st.button("🧠 XGBoost újratanítása"):
                with st.spinner("Tanítás folyamatban..."):
                    predictor.xgb.train(tune_hyperparams=True)
                    st.success("✅ Kész!")
                    st.balloons()
                    st.rerun()
            if st.button("🧠 Logisztikus újratanítása"):
                with st.spinner("Tanítás..."):
                    predictor.logistic.train()
                    st.success("✅ Kész!")
            if st.button("📦 Adatbázis inicializálása"):
                db.update_data()
                st.success("Adatbázis frissítve!")
                st.rerun()
            if st.button("🔄 Meccsnaptár frissítése"):
                with st.spinner("Understat API lekérdezés..."):
                    fx, info = refresh_fixtures()
                    if fx is not None:
                        st.success(f"✅ {len(fx)} meccs frissítve!")
                    else:
                        st.error(f"❌ Hiba: {info}")
                    st.rerun()
            if st.button("🗑️ Profil visszaállítása"):
                if os.path.exists(PROFILE_FILE):
                    os.remove(PROFILE_FILE)
                st.session_state.profile = load_profile()
                st.success("Profil törölve!")
                st.rerun()
        elif pw:
            st.error("Hibás jelszó!")

try:
    db.update_league_standings(up_to_date=formatted_date)
except:
    pass

# ════════════════════════════════════════════════════════════
#  HEADER BANNER – nagyobb logó
# ════════════════════════════════════════════════════════════
logo_b64_main = get_base64("kepek/logo2.png")
logo_html = (
    f'<img src="data:image/png;base64,{logo_b64_main}" style="width:96px;height:96px;object-fit:contain;">'
    if logo_b64_main else '<span style="font-size:72px;">⚽</span>'
)
st.markdown(f"""
    <div class="pl-header">
        {logo_html}
        <div class="pl-header-text">
            <h1>Premier League</h1>
            <p>Adatvezérelt Predikciós Rendszer</p>
        </div>
    </div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
#  FŐ FÜLEK
# ════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Mérkőzés Jóslás",
    "📅 Meccsnaptár & Tippek",
    "📊 Aktuális Tabella",
    "🗂️ Tippelői Napló"
])

# ───────────────────────────────────────────────────────────
#  TAB 1 – JÓSLÁS + TIPPJÁTÉK
# ───────────────────────────────────────────────────────────
with tab1:
    col_prof, col_stats = st.columns([1, 2.2], gap="large")

    with col_prof:
        xp_pct = min(100, int(prof["user_xp"] / 1000 * 100))
        st.markdown(f"""
            <div class="profile-card">
                <div class="profile-avatar">👤</div>
                <div class="profile-name">{prof['username']}</div>
                <div><span class="badge-analyst">Analyst Pro</span></div>
                <div class="level-label">Jelenlegi szint</div>
                <div class="level-value">{prof['user_level']}</div>
                <div class="xp-bar-bg">
                    <div class="xp-bar-fill" style="width:{xp_pct}%;"></div>
                </div>
                <div class="xp-text">📈 {prof['user_xp']} / 1000 XP</div>
            </div>
        """, unsafe_allow_html=True)

    with col_stats:
        win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Találati arány</div>
                    <div class="stat-value" style="color:#00cec9;">{win_rate}%</div>
                    <div class="stat-sub">Összes tipp: {prof['total_tips']}</div>
                </div>
            """, unsafe_allow_html=True)
        with s2:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Helyes tippek</div>
                    <div class="stat-value" style="color:#2ecc71;">{prof['correct_tips']}</div>
                    <div class="stat-sub">sikeres predikció</div>
                </div>
            """, unsafe_allow_html=True)
        with s3:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Rekord széria</div>
                    <div class="stat-value" style="color:#e17055;">{prof['max_streak']} 🔥</div>
                    <div class="stat-sub">Aktuális: {prof['current_streak']}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<p style="font-family:Space Grotesk,sans-serif;font-size:20px;font-weight:700;'
        'color:#fff;margin-bottom:4px;">🏟️ Mérkőzés elemzés</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<p style="color:#7766aa;font-size:13px;margin-bottom:16px;">'
        'Válassz két csapatot, kérj le elemzést, majd add le a tippedet!</p>',
        unsafe_allow_html=True
    )

    try:
        teams_df = db.con.execute("SELECT team_name FROM league_standings").df()
        teams = sorted(teams_df["team_name"].tolist()) if not teams_df.empty else []
    except:
        teams = []

    if not teams:
        st.warning("⚠️ Az adatbázis üres. Kattints az Admin felületen az 'Adatbázis inicializálása' gombra.")
    else:
        c_home, c_away = st.columns(2, gap="medium")
        with c_home:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px;">🏠 Hazai csapat</p>', unsafe_allow_html=True)
            home_team = st.selectbox("Hazai", options=teams, index=0, label_visibility="collapsed")
            # Logó megjelenítése
            home_logo = get_team_logo_b64(home_team)
            if home_logo:
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:10px;margin-top:8px;">'
                    f'<img src="data:image/png;base64,{home_logo}" style="width:48px;height:48px;object-fit:contain;">'
                    f'<span style="color:#fff;font-weight:600;font-size:15px;">{home_team}</span></div>',
                    unsafe_allow_html=True
                )

        with c_away:
            st.markdown('<p style="color:#9988bb;font-size:12px;font-weight:600;letter-spacing:1px;text-transform:uppercase;margin-bottom:4px;">✈️ Vendég csapat</p>', unsafe_allow_html=True)
            away_options = [t for t in teams if t != home_team]
            away_team = st.selectbox("Vendég", options=away_options, index=0, label_visibility="collapsed")
            # Logó megjelenítése
            away_logo = get_team_logo_b64(away_team)
            if away_logo:
                st.markdown(
                    f'<div style="display:flex;align-items:center;gap:10px;margin-top:8px;">'
                    f'<img src="data:image/png;base64,{away_logo}" style="width:48px;height:48px;object-fit:contain;">'
                    f'<span style="color:#fff;font-weight:600;font-size:15px;">{away_team}</span></div>',
                    unsafe_allow_html=True
                )

        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔮 Esélyek kiszámítása"):
            st.session_state.last_prediction = {
                "home": home_team,
                "away": away_team,
                "algo": algo,
                "date": formatted_date
            }

        if "last_prediction" in st.session_state:
            lp  = st.session_state.last_prediction
            res = predictor.get_prediction(
                lp["home"], lp["away"],
                algorithm=lp["algo"],
                mode="avg_goals",
                prediction_date=lp["date"]
            )

            if res:
                st.markdown("<br>", unsafe_allow_html=True)

                # VS header csapatlogókkal
                home_logo_b64 = get_team_logo_b64(lp['home'])
                away_logo_b64 = get_team_logo_b64(lp['away'])
                home_img = (f'<img src="data:image/png;base64,{home_logo_b64}" '
                            f'style="width:56px;height:56px;object-fit:contain;margin-bottom:8px;">'
                            if home_logo_b64 else '')
                away_img = (f'<img src="data:image/png;base64,{away_logo_b64}" '
                            f'style="width:56px;height:56px;object-fit:contain;margin-bottom:8px;">'
                            if away_logo_b64 else '')

                st.markdown(f"""
                    <div class="match-card">
                        <div style="text-align:center;font-size:11px;color:#7766aa;
                                    text-transform:uppercase;letter-spacing:2px;margin-bottom:12px;">
                            {lp['algo']} · {lp['date']}
                        </div>
                        <div class="match-vs-row">
                            <div class="team-name-big" style="display:flex;flex-direction:column;align-items:center;">
                                {home_img}{lp['home']}
                            </div>
                            <div class="vs-badge">VS</div>
                            <div class="team-name-big" style="display:flex;flex-direction:column;align-items:center;">
                                {away_img}{lp['away']}
                            </div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

                hw = res["home_win_prob"]
                dw = res["draw_prob"]
                aw = res["away_win_prob"]

                m1, m2, m3 = st.columns(3, gap="small")
                with m1:
                    st.metric("🏠 Hazai győzelem", f"{hw:.1f}%")
                with m2:
                    st.metric("🤝 Döntetlen", f"{dw:.1f}%")
                with m3:
                    st.metric("✈️ Vendég győzelem", f"{aw:.1f}%")

                df_plot = pd.DataFrame({
                    "Kimenetel": [lp["home"], "Döntetlen", lp["away"]],
                    "Esély (%)": [hw, dw, aw]
                })
                fig = px.bar(
                    df_plot, x="Kimenetel", y="Esély (%)", color="Kimenetel",
                    color_discrete_sequence=["#e84393", "#888888", "#00e676"],
                    template="plotly_dark",
                    text_auto=".1f"
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(14,10,32,0.6)",
                    showlegend=False,
                    margin=dict(t=20, b=10, l=10, r=10),
                    font=dict(family="Inter", color="#c8b8ff"),
                    xaxis=dict(gridcolor="rgba(108,63,197,0.15)", title=""),
                    yaxis=dict(gridcolor="rgba(108,63,197,0.15)", title="Esély (%)"),
                    bargap=0.35,
                )
                fig.update_traces(
                    marker_line_width=0,
                    textfont_size=13,
                    textfont_color="white",
                    textposition="outside"
                )
                st.plotly_chart(fig, use_container_width=True)

                st.markdown("""
                    <div class="section-title">🎯 Add le a tippedet!</div>
                """, unsafe_allow_html=True)

                with st.form("tipping_form", border=False):
                    st.markdown(
                        '<p style="color:#9988bb;font-size:13px;margin-bottom:10px;">'
                        'Szerinted mi lesz / lett a mérkőzés kimenetele?</p>',
                        unsafe_allow_html=True
                    )
                    user_choice = st.radio(
                        "Kimenetel:",
                        options=["🏠 Hazai győzelem", "🤝 Döntetlen", "✈️ Vendég győzelem"],
                        horizontal=True,
                        label_visibility="collapsed"
                    )
                    submitted = st.form_submit_button("✅ Tipp véglegesítése")

                if submitted:
                    choice_map = {
                        "🏠 Hazai győzelem": "Hazai győzelem",
                        "🤝 Döntetlen":      "Döntetlen",
                        "✈️ Vendég győzelem": "Vendég győzelem"
                    }
                    clean_choice = choice_map[user_choice]

                    try:
                        real = db.con.execute(f"""
                            SELECT FTR FROM matches
                            WHERE HomeTeam = '{lp['home']}' AND AwayTeam = '{lp['away']}'
                              AND Date <= '{lp['date']}'
                            ORDER BY Date DESC LIMIT 1
                        """).fetchone()
                        if real:
                            ftr = real[0]
                            actual = ("Hazai győzelem" if ftr == "H"
                                      else ("Döntetlen" if ftr == "D"
                                            else "Vendég győzelem"))
                            status = "Lejátszott"
                        else:
                            actual = "Még nincs lejátszva"
                            status = "Függőben"
                    except:
                        actual = "Hiba az ellenőrzésnél"
                        status = "Függőben"

                    is_correct = (clean_choice == actual) and (status == "Lejátszott")
                    xp_earned  = 250 if is_correct else (50 if status == "Lejátszott" else 10)

                    prof["total_tips"] += 1
                    if is_correct:
                        prof["correct_tips"]  += 1
                        prof["current_streak"] += 1
                        if prof["current_streak"] > prof["max_streak"]:
                            prof["max_streak"] = prof["current_streak"]
                    elif status == "Lejátszott":
                        prof["current_streak"] = 0

                    prof["user_xp"] += xp_earned
                    while prof["user_xp"] >= 1000:
                        prof["user_level"] += 1
                        prof["user_xp"]    -= 1000
                        st.balloons()

                    prof["history"].insert(0, {
                        "date":        lp["date"],
                        "match":       f"{lp['home']} vs {lp['away']}",
                        "algorithm":   lp["algo"],
                        "user_tip":    clean_choice,
                        "real_result": actual,
                        "status": ("✅ Nyertes" if is_correct
                                   else ("❌ Vesztes" if status == "Lejátszott"
                                         else "⏳ Függőben")),
                        "xp": f"+{xp_earned} XP"
                    })
                    save_profile(prof)

                    if is_correct:
                        st.success(f"🎉 Bravó! Eltaláltad! +{xp_earned} XP szerzve!")
                    elif status == "Lejátszott":
                        st.error(
                            f"❌ Sajnos nem ez lett a vége. Valós eredmény: **{actual}** · +{xp_earned} XP az elemzésért!"
                        )
                    else:
                        st.info(f"⏳ Tipp elmentve! Ezen a dátumon még nem játszódott le a mérkőzés. +{xp_earned} XP")

                    st.rerun()

# ───────────────────────────────────────────────────────────
#  TAB 2 – MECCSNAPTÁR & TIPPEK (ÚJ FÜL)
# ───────────────────────────────────────────────────────────
with tab2:
    st.markdown(
        '<div class="fixtures-header">📅 2025/26 Meccsnaptár</div>'
        '<div class="fixtures-sub">Kattints egy meccsre, hogy tippedet leadhasd vagy megnézd az esélyek elemzését!</div>',
        unsafe_allow_html=True
    )

    # Betöltés
    fixtures_all, fetched_at = load_fixtures()

    if fetched_at:
        try:
            ft = datetime.datetime.fromisoformat(fetched_at)
            ft_str = ft.strftime('%Y. %m. %d. %H:%M')
        except Exception:
            ft_str = fetched_at
        st.markdown(
            f'<div class="refresh-info">🕐 Utolsó frissítés: {ft_str} · '
            f'Frissítéshez használd az Admin felületet a sidebaron.</div>',
            unsafe_allow_html=True
        )
    else:
        st.warning("⚠️ Még nincs letöltve a meccsnaptár. Kattints az Admin felületen a '🔄 Meccsnaptár frissítése' gombra!")

    if not fixtures_all:
        st.markdown('<div class="no-fixtures">📭 Nincs megjeleníthető meccs.</div>', unsafe_allow_html=True)
    else:
        # Szűrők
        filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 2])
        with filter_col1:
            show_filter = st.selectbox(
                "Megjelenítés:",
                ["Összes meccs", "Csak jövőbeli", "Csak lejátszott"],
                label_visibility="collapsed"
            )
        with filter_col2:
            # Hónap szűrő
            months_in_data = sorted(set(f['date'][:7] for f in fixtures_all))
            month_labels = {"2025-08": "Aug 2025", "2025-09": "Szep 2025",
                           "2025-10": "Okt 2025", "2025-11": "Nov 2025",
                           "2025-12": "Dec 2025", "2026-01": "Jan 2026",
                           "2026-02": "Feb 2026", "2026-03": "Már 2026",
                           "2026-04": "Ápr 2026", "2026-05": "Máj 2026",
                           "2026-06": "Jún 2026"}
            month_options = ["Minden hónap"] + [month_labels.get(m, m) for m in months_in_data]
            month_reverse = {v: k for k, v in month_labels.items()}
            selected_month_label = st.selectbox("Hónap:", month_options, label_visibility="collapsed")
            selected_month = month_reverse.get(selected_month_label, None)

        # Szűrés alkalmazása
        filtered_fx = fixtures_all
        if show_filter == "Csak jövőbeli":
            filtered_fx = [f for f in filtered_fx if not f['is_result']]
        elif show_filter == "Csak lejátszott":
            filtered_fx = [f for f in filtered_fx if f['is_result']]
        if selected_month:
            filtered_fx = [f for f in filtered_fx if f['date'].startswith(selected_month)]

        if not filtered_fx:
            st.markdown('<div class="no-fixtures">🔍 Nincs a szűrőnek megfelelő meccs.</div>', unsafe_allow_html=True)
        else:
            # Csoportosítás dátum szerint
            from itertools import groupby
            day_names = {
                'Monday': 'Hétfő', 'Tuesday': 'Kedd', 'Wednesday': 'Szerda',
                'Thursday': 'Csütörtök', 'Friday': 'Péntek',
                'Saturday': 'Szombat', 'Sunday': 'Vasárnap'
            }

            grouped = {}
            for fx in filtered_fx:
                grouped.setdefault(fx['date'], []).append(fx)

            for date_str in sorted(grouped.keys()):
                day_fixtures = grouped[date_str]
                try:
                    d = datetime.datetime.strptime(date_str, '%Y-%m-%d')
                    hu_day = day_names.get(d.strftime('%A'), d.strftime('%A'))
                    date_label = f"{hu_day}, {d.strftime('%Y. %m. %d.')}"
                except Exception:
                    date_label = date_str

                st.markdown(f'<div class="fixture-day-label">📆 {date_label}</div>', unsafe_allow_html=True)

                for fx in day_fixtures:
                    home = fx['home']
                    away = fx['away']
                    home_logo_b64 = get_team_logo_b64(home)
                    away_logo_b64 = get_team_logo_b64(away)

                    home_img = (
                        f'<img src="data:image/png;base64,{home_logo_b64}" '
                        f'style="width:32px;height:32px;object-fit:contain;">'
                        if home_logo_b64 else '⚽'
                    )
                    away_img = (
                        f'<img src="data:image/png;base64,{away_logo_b64}" '
                        f'style="width:32px;height:32px;object-fit:contain;">'
                        if away_logo_b64 else '⚽'
                    )

                    if fx['is_result']:
                        score_html = (
                            f'<div class="fixture-score">'
                            f'{fx["home_goals"]} – {fx["away_goals"]}'
                            f'</div>'
                        )
                        badge_html = '<span class="fixture-badge-played">✓ Lejátszott</span>'
                    else:
                        time_disp = fx.get('time', '') or '--:--'
                        score_html = f'<div class="fixture-score fixture-score-dash">{time_disp}</div>'
                        badge_html = '<span class="fixture-badge-upcoming">Közelgő</span>'

                    row_html = f"""
                    <div class="fixture-row">
                        <div class="fixture-team-block">
                            {home_img}
                            <span class="fixture-team-name">{home}</span>
                        </div>
                        {score_html}
                        <div class="fixture-team-block" style="justify-content:flex-end;">
                            <span class="fixture-team-name" style="text-align:right;">{away}</span>
                            {away_img}
                        </div>
                        <div style="margin-left:16px;min-width:100px;text-align:right;">
                            {badge_html}
                        </div>
                    </div>
                    """
                    st.markdown(row_html, unsafe_allow_html=True)

                    # Tipp gomb jövőbeli meccsekhez
                    if not fx['is_result']:
                        tip_key = f"tip_fixture_{fx.get('id', date_str + home + away)}"
                        if st.button(f"🎯 Tipp: {home} vs {away}", key=tip_key):
                            st.session_state.last_prediction = {
                                "home": home,
                                "away": away,
                                "algo": algo,
                                "date": formatted_date
                            }
                            st.session_state.fixture_tip_pending = {
                                "home": home, "away": away
                            }
                            st.info(f"✅ Átirányítás a **Mérkőzés Jóslás** fülre: **{home} vs {away}** elemzéséhez!")

# ───────────────────────────────────────────────────────────
#  TAB 3 – TABELLA
# ───────────────────────────────────────────────────────────
with tab3:
    st.markdown(
        '<p style="font-family:Space Grotesk,sans-serif;font-size:20px;font-weight:700;'
        'color:#fff;margin-bottom:16px;">📊 Premier League Rangsor</p>',
        unsafe_allow_html=True
    )

    standings = pd.DataFrame()
    try:
        standings = db.con.execute(
            "SELECT * FROM league_standings ORDER BY points DESC, (gf-ga) DESC"
        ).df()
    except:
        pass

    if standings.empty:
        st.warning("Nincs elérhető rangsori adat.")
    else:
        standings.index = range(1, len(standings) + 1)
        standings = standings.reset_index().rename(columns={
            "index": "Hely", "team_name": "Csapat", "points": "Pont",
            "played": "Meccs", "won": "GY", "draw": "D", "lost": "V",
            "gf": "RG", "ga": "KG"
        })
        standings["GK"] = standings["RG"] - standings["KG"]
        standings["GK_disp"] = standings["GK"].apply(lambda x: f"+{x}" if x > 0 else str(x))

        show_full = st.checkbox("Részletes nézet (összes statisztika)", key="standings_full")
        cols = ["Hely", "Csapat", "Pont", "Meccs", "GY", "D", "V", "GK_disp"]
        if show_full:
            cols = ["Hely", "Csapat", "Pont", "Meccs", "GY", "D", "V", "RG", "KG", "GK_disp"]

        df_final = standings[cols].rename(columns={"GK_disp": "GK"})
        table_html = df_final.to_html(index=False, border=0)

        stadium_html = f"""
        <div class="standings-wrap">
            <div class="standings-bg"></div>
            <div class="standings-overlay"></div>
            <div class="standings-content">
                <style>
                    .standings-content table {{ width:100%;border-collapse:collapse;color:white; }}
                    .standings-content th {{
                        text-align:left;padding:12px 16px;
                        background:rgba(255,255,255,0.04);
                        border-bottom:1px solid rgba(255,255,255,0.12);
                        text-transform:uppercase;font-size:10px;letter-spacing:1.5px;color:#9988bb;
                    }}
                    .standings-content td {{
                        padding:11px 16px;border-bottom:1px solid rgba(255,255,255,0.04);font-size:14px;
                    }}
                    .standings-content tr:hover td {{ background:rgba(108,63,197,0.12); }}
                    .standings-content tr:nth-child(-n+5) td:nth-child(2) {{
                        border-left:3px solid #00bcd4;padding-left:13px;
                    }}
                    .standings-content tr:nth-child(6) td:nth-child(2),
                    .standings-content tr:nth-child(7) td:nth-child(2) {{
                        border-left:3px solid #ff9800;padding-left:13px;
                    }}
                    .standings-content tr:nth-child(8) td:nth-child(2) {{
                        border-left:3px solid #4caf50;padding-left:13px;
                    }}
                    .standings-content tr:nth-last-child(-n+3) td:nth-child(2) {{
                        border-left:3px solid #f44336;padding-left:13px;
                    }}
                    .legend {{
                        display:flex;gap:16px;flex-wrap:wrap;margin-top:16px;
                        padding-top:14px;border-top:1px solid rgba(255,255,255,0.08);
                        font-size:12px;color:#9988bb;
                    }}
                    .legend-item {{ display:flex;align-items:center;gap:6px; }}
                    .ldot {{ width:10px;height:10px;border-radius:2px;flex-shrink:0; }}
                </style>
                {table_html}
                <div class="legend">
                    <div class="legend-item"><div class="ldot" style="background:#00bcd4;"></div>Bajnokok Ligája</div>
                    <div class="legend-item"><div class="ldot" style="background:#ff9800;"></div>Európa Liga</div>
                    <div class="legend-item"><div class="ldot" style="background:#4caf50;"></div>Konferencia Liga</div>
                    <div class="legend-item"><div class="ldot" style="background:#f44336;"></div>Kiesőzóna</div>
                </div>
            </div>
        </div>
        """
        st.html(stadium_html)

# ───────────────────────────────────────────────────────────
#  TAB 4 – TIPPELŐI NAPLÓ
# ───────────────────────────────────────────────────────────
with tab4:
    st.markdown(
        '<div class="history-header">🗂️ Tippelői napló</div>'
        '<div class="history-sub">Az összes rögzített tipped és azok valós kimenetele.</div>',
        unsafe_allow_html=True
    )

    history = prof.get("history", [])

    if not history:
        st.info("ℹ️ Még egyetlen tipped sincs elmentve. Menj a **Mérkőzés Jóslás** fülre, és add le az első tippedet!")
    else:
        total   = prof["total_tips"]
        correct = prof["correct_tips"]
        pending = sum(1 for h in history if "⏳" in h.get("status", ""))
        lost    = total - correct - pending

        m1, m2, m3, m4 = st.columns(4, gap="small")
        m1.metric("Összes tipp", total)
        m2.metric("✅ Helyes", correct)
        m3.metric("❌ Vesztes", lost)
        m4.metric("⏳ Függőben", pending)

        st.markdown("<br>", unsafe_allow_html=True)

        filter_col, _ = st.columns([1, 3])
        with filter_col:
            filter_status = st.selectbox(
                "Szűrés státuszra:",
                ["Összes", "✅ Nyertes", "❌ Vesztes", "⏳ Függőben"],
                label_visibility="collapsed"
            )

        filtered = history if filter_status == "Összes" else [
            h for h in history if filter_status in h.get("status", "")
        ]

        if not filtered:
            st.info("Nincs a szűrőnek megfelelő tipped.")
        else:
            df_hist = pd.DataFrame(filtered)
            col_map = {
                "date":        "Dátum",
                "match":       "Mérkőzés",
                "algorithm":   "Algoritmus",
                "user_tip":    "Leadott tipped",
                "real_result": "Valós eredmény",
                "status":      "Státusz",
                "xp":          "Szerzett XP"
            }
            existing_cols = [c for c in col_map if c in df_hist.columns]
            df_show = df_hist[existing_cols].rename(columns=col_map)

            st.dataframe(
                df_show,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Státusz": st.column_config.TextColumn(width="small"),
                    "Szerzett XP": st.column_config.TextColumn(width="small"),
                }
            )

        if len(history) >= 3:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<p style="font-family:Space Grotesk,sans-serif;font-weight:700;'
                'color:#c8b8ff;font-size:15px;">📈 Teljesítmény trend</p>',
                unsafe_allow_html=True
            )
            running_correct = 0
            running_total   = 0
            trend_data      = []
            for i, h in enumerate(reversed(history)):
                running_total += 1
                if "✅" in h.get("status", ""):
                    running_correct += 1
                rate = round(running_correct / running_total * 100, 1)
                trend_data.append({"Tipp #": running_total, "Találati arány (%)": rate})

            df_trend = pd.DataFrame(trend_data)
            fig2 = px.line(
                df_trend, x="Tipp #", y="Találati arány (%)",
                template="plotly_dark",
                markers=True
            )
            fig2.update_traces(
                line_color="#9b59f5",
                marker=dict(color="#9b59f5", size=7, line=dict(color="#fff", width=1.5))
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(14,10,32,0.6)",
                margin=dict(t=10, b=10, l=10, r=10),
                font=dict(family="Inter", color="#c8b8ff"),
                xaxis=dict(gridcolor="rgba(108,63,197,0.15)"),
                yaxis=dict(gridcolor="rgba(108,63,197,0.15)", range=[0, 105]),
                height=250
            )
            st.plotly_chart(fig2, use_container_width=True)