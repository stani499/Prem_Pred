"""
ui_components.py
================
Újrafelhasználható UI elemek a Premier League predikciós alkalmazáshoz.

Tartalmazza:
  - Csapatlogó kezelés (base64 enkódolás, img tag generálás)
  - Rang/szint rendszer
  - CSS injektálás és header render
  - Profil kártyák és statisztikák
  - Meccs- és fixture kártyák
  - Tabella megjelenítés
  - Valószínűségi progress bar-ok
  - Modell kártyák (feloldott / zárolt)
  - Tippelési form
"""

import os
import base64
import datetime
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ══════════════════════════════════════════════════════════════
#  Csapatlogók
# ══════════════════════════════════════════════════════════════

LOGO_FOLDER = "kepek/csapatkepek/64x64"

TEAM_LOGO_FILES: dict[str, str] = {
    "Arsenal":          "arsenal.football-logos.cc.png",
    "Aston Villa":      "aston-villa.football-logos.cc.png",
    "Bournemouth":      "bournemouth.football-logos.cc.png",
    "Brentford":        "brentford.football-logos.cc.png",
    "Brighton":         "brighton.football-logos.cc.png",
    "Burnley":          "burnley.football-logos.cc.png",
    "Chelsea":          "chelsea.football-logos.cc.png",
    "Crystal Palace":   "crystal-palace.football-logos.cc.png",
    "Everton":          "everton.football-logos.cc.png",
    "Fulham":           "fulham.football-logos.cc.png",
    "Ipswich":          "ipswich.football-logos.cc.png",
    "Leeds":            "leeds-united.football-logos.cc.png",
    "Leicester":        "leicester-city.football-logos.cc.png",
    "Liverpool":        "liverpool.football-logos.cc.png",
    "Luton":            "luton-town.football-logos.cc.png",
    "Man City":         "manchester-city.football-logos.cc.png",
    "Man Utd":          "manchester-united.football-logos.cc.png",
    "Man United":       "manchester-united.football-logos.cc.png",
    "Newcastle":        "newcastle.football-logos.cc.png",
    "Norwich":          "norwich-city.football-logos.cc.png",
    "Nott'm Forest":    "nottingham-forest.football-logos.cc.png",
    "Sheffield United": "sheffield-united.football-logos.cc.png",
    "Southampton":      "southampton.football-logos.cc.png",
    "Sunderland":       "sunderland.football-logos.cc.png",
    "Spurs":            "tottenham.football-logos.cc.png",
    "Tottenham":        "tottenham.football-logos.cc.png",
    "Watford":          "watford.football-logos.cc.png",
    "West Brom":        "west-bromwich-albion.football-logos.cc.png",
    "West Ham":         "west-ham.football-logos.cc.png",
    "Wolves":           "wolves.football-logos.cc.png",
    "Blackburn":        "blackburn-rovers.football-logos.cc.png",
    "Coventry":         "coventry-city.football-logos.cc.png",
    "Middlesbrough":    "middlesbrough.football-logos.cc.png",
    "Hull":             "hull-city.football-logos.cc.png",
}

HU_DAYS: dict[str, str] = {
    "Monday":    "Hétfő",
    "Tuesday":   "Kedd",
    "Wednesday": "Szerda",
    "Thursday":  "Csütörtök",
    "Friday":    "Péntek",
    "Saturday":  "Szombat",
    "Sunday":    "Vasárnap",
}


# ──────────────────────────────────────────────────────────────
#  Logó segédfüggvények
# ──────────────────────────────────────────────────────────────

def file_to_b64(path: str) -> str:
    """Fájlt base64 stringgé alakít; üres stringet ad vissza hiba esetén."""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""


def logo_b64(team: str) -> str:
    """Visszaadja a csapat logójának base64 reprezentációját."""
    fname = TEAM_LOGO_FILES.get(team, "")
    return file_to_b64(os.path.join(LOGO_FOLDER, fname)) if fname else ""


def logo_img_tag(team: str, size: int = 40) -> str:
    """
    HTML <img> taget generál a csapat logójához.
    Ha nincs logó, ⚽ emojit ad vissza.
    """
    b64 = logo_b64(team)
    if not b64:
        return "⚽"
    return (
        f'<img src="data:image/png;base64,{b64}" '
        f'style="width:{size}px;height:{size}px;object-fit:contain;vertical-align:middle;">'
    )


# ══════════════════════════════════════════════════════════════
#  Rang / szint rendszer
# ══════════════════════════════════════════════════════════════

_RANK_TABLE: dict[int, tuple[str, str, str]] = {
    0: ("Újonc",             "🌱", "#2ecc71"),
    1: ("Amatőr Tippelő",   "🎟️", "#2ecc71"),
    2: ("Videóelemző",       "📼", "#3498db"),
    3: ("xG Vadász",         "🎯", "#9b59f5"),
    4: ("Adatbúvár",         "📊", "#f1c40f"),
    5: ("Elemző Tanonc",     "📈", "#e67e22"),
    6: ("Taktikai Elemző",   "🧠", "#e74c3c"),
    7: ("Bukméker Rémülete", "💸", "#fd79a8"),
    8: ("Prediktív Látnok",  "🤖", "#00cec9"),
    9: ("Predikciós Mester", "🔮", "linear-gradient(135deg, #f1c40f, #e67e22)"),
}

_RANK_LEGEND    = ("A Futball Istene",  "👑", "linear-gradient(135deg, #ff9f43, #ff6b6b)")
_RANK_FALLBACK  = ("Fotelkommentátor", "🛋️", "#95a5a6")


def get_rank_info(level: int) -> tuple[str, str, str]:
    """
    Visszaadja a szinthez tartozó (rang_neve, emoji, szín/gradient) tuple-t.
    Rangok 10 szintenként váltanak; 100+ szint felett egyedi rang jár.
    """
    tier = level // 10
    if tier >= 10:
        return _RANK_LEGEND
    return _RANK_TABLE.get(tier, _RANK_FALLBACK)


def _xp_threshold(level: int) -> int:
    """Az adott szinthez szükséges XP mennyisége."""
    return 1000 + ((level - 1) // 10) * 200


# ══════════════════════════════════════════════════════════════
#  CSS és layout
# ══════════════════════════════════════════════════════════════

def inject_css(bg_path: str = "kepek/gyep.jpg") -> None:
    """
    Betölti a style.css fájlt és beinjektálja a Streamlit oldalra,
    opcionálisan háttérképpel kombinálva.
    """
    bg  = file_to_b64(bg_path)
    bg_style = (
        f'background: linear-gradient(rgba(8,6,18,0.88), rgba(8,6,18,0.95)),'
        f' url("data:image/jpg;base64,{bg}"); background-size:cover; background-attachment:fixed;'
        if bg else "background: #08060f;"
    )

    css_b64 = file_to_b64("view/style.css")
    raw_css = base64.b64decode(css_b64).decode() if css_b64 else ""

    st.markdown(
        f'<style>'
        f'.stApp {{{bg_style} color:#e8e4f0; font-family:"Inter",sans-serif;}}'
        f'{raw_css}'
        f'</style>',
        unsafe_allow_html=True,
    )


def render_header(logo_path: str = "kepek/logo2.png") -> None:
    """Megjeleníti az alkalmazás fejlécét logóval és felirattal."""
    b64 = file_to_b64(logo_path)
    img = (
        f'<img src="data:image/png;base64,{b64}" style="width:196px;height:96px;object-fit:contain;">'
        if b64 else '<span style="font-size:72px;">⚽</span>'
    )
    st.markdown(f"""
        <div class="pl-header">
            {img}
            <div class="pl-header-text">
                <h1>Premier League</h1>
                <p>Adatvezérelt Predikciós Rendszer</p>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  Profil megjelenítők
# ══════════════════════════════════════════════════════════════

def render_sidebar_profile(prof: dict) -> None:
    """Kompakt profilkártya a sidebar tetejéhez (szint, XP-bar, találati arány)."""
    win_rate  = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    req_xp    = _xp_threshold(prof["user_level"])
    xp_pct    = min(100, int(prof["user_xp"] / req_xp * 100))
    rank_name, rank_icon, _ = get_rank_info(prof["user_level"])

    st.markdown(f"""
        <div style="background:rgba(22,16,45,0.8);border:1px solid rgba(108,63,197,0.3);
                    border-radius:14px;padding:14px 16px;margin-bottom:16px;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
                <div style="width:38px;height:38px;border-radius:50%;
                            background:linear-gradient(135deg,#6c3fc5,#9b59f5);
                            display:flex;align-items:center;justify-content:center;font-size:18px;">👤</div>
                <div>
                    <div style="font-weight:700;color:#fff;font-size:14px;">{prof['username']}</div>
                    <div style="font-size:11px;color:#9b59f5;">
                        Szint {prof['user_level']} · {rank_icon} {rank_name}
                    </div>
                </div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;
                        color:#9988bb;margin-bottom:6px;">
                <span>XP: {prof['user_xp']} / {req_xp}</span>
                <span>Találati arány: {win_rate}%</span>
            </div>
            <div style="background:rgba(108,63,197,0.2);border-radius:4px;height:6px;">
                <div style="background:linear-gradient(90deg,#6c3fc5,#9b59f5);border-radius:4px;
                            height:6px;width:{xp_pct}%;"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def render_profile_card(prof: dict) -> None:
    """Teljes profilkártya a Profil fülhöz (rang, szint, XP-bar)."""
    req_xp    = _xp_threshold(prof["user_level"])
    xp_pct    = min(100, int(prof["user_xp"] / req_xp * 100))
    rank_name, rank_icon, rank_color = get_rank_info(prof["user_level"])

    badge_style = f"background: {rank_color};"

    st.markdown(f"""
        <div class="profile-card">
            <div class="profile-avatar">👤</div>
            <div class="profile-name">{prof['username']}</div>
            <div>
                <span class="badge-analyst"
                      style="{badge_style} color:#fff; border:1px solid rgba(255,255,255,0.2);">
                    {rank_icon} {rank_name}
                </span>
            </div>
            <div class="level-label">Jelenlegi szint</div>
            <div class="level-value">{prof['user_level']}</div>
            <div class="xp-bar-bg">
                <div class="xp-bar-fill" style="width:{xp_pct}%;"></div>
            </div>
            <div class="xp-text">📈 {prof['user_xp']} / {req_xp} XP</div>
        </div>
    """, unsafe_allow_html=True)


def render_stat_cards(prof: dict) -> None:
    """4 statisztika kártya egy sorban: találati arány, helyes tippek, széria, gép legyőzve."""
    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    cards = [
        ("Találati arány",  f"{win_rate}%",                     "#00cec9", f"Összes tipp: {prof['total_tips']}"),
        ("Helyes tippek",   prof["correct_tips"],               "#2ecc71", "sikeres predikció"),
        ("Rekord széria",   f"{prof['max_streak']} 🔥",          "#e17055", f"Aktuális: {prof['current_streak']}"),
        ("Gép legyőzve",    f"{prof.get('beat_computer', 0)} 🤖","#9b59f5", "olyankor, ha a gép tévedett"),
    ]
    for col, (label, value, color, sub) in zip(st.columns(4), cards):
        with col:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">{label}</div>
                    <div class="stat-value" style="color:{color};">{value}</div>
                    <div class="stat-sub">{sub}</div>
                </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  Meccs kártyák
# ══════════════════════════════════════════════════════════════

def render_match_card(lp: dict) -> None:
    """
    Nagy meccs kártya (algoritmus neve, dátum, logók, csapatnevek).

    Args:
        lp : { 'home', 'away', 'algo', 'date' }
    """
    h_img = logo_img_tag(lp["home"], 64)
    a_img = logo_img_tag(lp["away"], 64)
    st.markdown(f"""
        <div class="match-card">
            <div style="text-align:center;font-size:11px;color:#7766aa;
                        text-transform:uppercase;letter-spacing:2px;margin-bottom:20px;">
                {lp['algo']} · {lp['date']}
            </div>
            <div class="match-vs-row" style="gap:16px;">
                <div style="flex:1;display:flex;flex-direction:column;
                            align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;
                                justify-content:center;background:rgba(255,255,255,0.04);
                                border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {h_img}
                    </div>
                    <span class="team-name-big">{lp['home']}</span>
                </div>
                <div class="vs-badge" style="flex:0;align-self:center;">VS</div>
                <div style="flex:1;display:flex;flex-direction:column;
                            align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;
                                justify-content:center;background:rgba(255,255,255,0.04);
                                border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {a_img}
                    </div>
                    <span class="team-name-big">{lp['away']}</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
def render_prediction_header(
    fid: str, 
    date_str: str, 
    time_str: str, 
    tipped_badge_html: str, 
    h_logo_html: str, 
    home_team: str, 
    a_logo_html: str, 
    away_team: str, 
    btn_label: str
):
    """Rendereli a predikciós oldal egyedi mérkőzés fejlécét."""
    
    html_content = f"""
    <style>
    div[data-testid="stButton"] button[kind="secondary"]#btn_{fid},
    div[data-testid="column"] div[data-testid="stButton"]:has(button:contains("{btn_label}")) button {{
        margin-top: 0 !important;
        border-radius: 0 0 16px 16px !important;
    }}
    div[data-testid="stButton"]:has(button[data-testid="tip_open_{fid}"]) button,
    button[data-testid="tip_open_{fid}"] {{
        border-radius: 0 0 16px 16px !important;
        margin-top: 0 !important;
        border-top: 1px solid rgba(108,63,197,0.5) !important;
    }}
    </style>
    
    <div style="
        background: linear-gradient(160deg, #1c1240 0%, #110c28 100%);
        border: 1px solid rgba(108,63,197,0.38);
        border-bottom: none;
        border-radius: 18px 18px 0 0;
        padding: 18px 16px 16px;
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
                ">{home_team}</span>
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
                ">{away_team}</span>
            </div>
        </div>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)


def render_extended_markets(res: dict) -> None:
    """
    Kiterjesztett piacok megjelenítése 3 oszlopban:
    legvalószínűbb eredmények / BTTS / Over-Under.
    """
    ext = res.get("extended")
    if not ext:
        return

    st.markdown('<div class="section-title">📐 Kiterjesztett piacok</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        pills = "".join(
            f'<span class="score-pill">{s["score"]}<span>{s["prob"]}%</span></span>'
            for s in ext["top_scores"]
        )
        st.markdown(
            f'<div class="market-card">'
            f'<div class="market-title">🎯 Legvalószínűbb eredmények</div>{pills}'
            f'</div>',
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(f"""
            <div class="market-card">
                <div class="market-title">🤝 BTTS (mindkettő szerez)</div>
                <div class="market-row"><span>Igen</span><b>{ext['btts_yes']}%</b></div>
                <div class="market-row"><span>Nem</span><b>{ext['btts_no']}%</b></div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        rows = "".join(
            f'<div class="market-row">'
            f'<span>{line} gól felett / alatt</span>'
            f'<b>{v["over"]}% / {v["under"]}%</b>'
            f'</div>'
            for line, v in ext["over_under"].items()
        )
        st.markdown(
            f'<div class="market-card">'
            f'<div class="market-title">⚽ Over / Under</div>{rows}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════
#  Fixtures
# ══════════════════════════════════════════════════════════════

def render_fixture_row(fx: dict) -> None:
    """
    Egy fixture sor (csapatok, eredmény/időpont, státusz badge).

    Args:
        fx : { 'home', 'away', 'is_result', 'home_goals', 'away_goals', 'time' }
    """
    home, away = fx["home"], fx["away"]
    h_img = logo_img_tag(home, 32)
    a_img = logo_img_tag(away, 32)

    if fx["is_result"]:
        score_html = f'<div class="fixture-score">{fx["home_goals"]} – {fx["away_goals"]}</div>'
        badge      = '<span class="fixture-badge-played">✓ Lejátszott</span>'
    else:
        t          = fx.get("time") or "--:--"
        score_html = f'<div class="fixture-score fixture-score-dash">{t}</div>'
        badge      = '<span class="fixture-badge-upcoming">Közelgő</span>'

    st.markdown(f"""
        <div class="fixture-row">
            <div class="fixture-team-block">{h_img}<span class="fixture-team-name">{home}</span></div>
            {score_html}
            <div class="fixture-team-block" style="justify-content:flex-end;">
                <span class="fixture-team-name" style="text-align:right;">{away}</span>{a_img}
            </div>
            <div style="margin-left:16px;min-width:100px;text-align:right;">{badge}</div>
        </div>
    """, unsafe_allow_html=True)


def render_fixtures_grouped(fixtures: list) -> None:
    """
    Fixture listát napok szerint csoportosítva jelenít meg (magyar nap-nevekkel).

    Args:
        fixtures : list[dict], minden elem: { 'date', 'round', ...render_fixture_row args... }
    """
    grouped: dict[str, list] = {}
    for fx in fixtures:
        grouped.setdefault(fx["date"], []).append(fx)

    for date_str in sorted(grouped):
        day_fx = grouped[date_str]
        try:
            d      = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            hu_day = HU_DAYS.get(d.strftime("%A"), d.strftime("%A"))
            rnd    = day_fx[0].get("round", "")
            label  = f"{hu_day}, {d.strftime('%Y. %m. %d.')}" + (f" · {rnd}. forduló" if rnd else "")
        except Exception:
            label  = date_str

        st.markdown(f'<div class="fixture-day-label">📆 {label}</div>', unsafe_allow_html=True)
        for fx in day_fx:
            render_fixture_row(fx)


# ══════════════════════════════════════════════════════════════
#  Tabella
# ══════════════════════════════════════════════════════════════

def render_standings_table(df) -> None:
    """Tabellát jelenít meg stadion háttérképpel és európai helyezési jelmagyarázattal."""
    table_html  = df.to_html(index=False, border=0)
    stadium_b64 = file_to_b64("kepek/stadium.jpg")
    bg_style    = (
        f"background-image: url('data:image/jpg;base64,{stadium_b64}');"
        if stadium_b64 else "background: #110c28;"
    )

    st.markdown(f"""
    <div class="standings-wrap">
        <div class="standings-bg" style="{bg_style}"></div>
        <div class="standings-overlay"></div>
        <div class="standings-content">
            <style>
                .standings-content table  {{width:100%;border-collapse:collapse;color:white;}}
                .standings-content th     {{text-align:left;padding:10px 12px;
                    background:rgba(255,255,255,0.04);
                    border-bottom:1px solid rgba(255,255,255,0.12);
                    text-transform:uppercase;font-size:10px;letter-spacing:1.5px;color:#9988bb;}}
                .standings-content th:first-child,
                .standings-content td:first-child {{width:42px;text-align:center;
                    padding-left:8px;padding-right:4px;}}
                .standings-content td     {{padding:10px 12px;
                    border-bottom:1px solid rgba(255,255,255,0.04);font-size:14px;}}
                .standings-content tr:hover td {{background:rgba(108,63,197,0.12);}}
                .standings-content tr td:first-child {{border-left:4px solid transparent;}}
                /* Bajnokok Ligája */
                .standings-content tr:nth-child(-n+5) td:first-child  {{border-left-color:#00bcd4;}}
                /* Európa Liga */
                .standings-content tr:nth-child(6) td:first-child,
                .standings-content tr:nth-child(7) td:first-child     {{border-left-color:#ff9800;}}
                /* Konferencia Liga */
                .standings-content tr:nth-child(8) td:first-child     {{border-left-color:#4caf50;}}
                /* Kiesőzóna */
                .standings-content tr:nth-last-child(-n+3) td:first-child {{border-left-color:#f44336;}}
                .legend      {{display:flex;gap:16px;flex-wrap:wrap;margin-top:16px;padding-top:14px;
                    border-top:1px solid rgba(255,255,255,0.08);font-size:12px;color:#9988bb;}}
                .legend-item {{display:flex;align-items:center;gap:6px;}}
                .ldot        {{width:10px;height:10px;border-radius:2px;flex-shrink:0;}}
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
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  Valószínűségi progress bar-ok
# ══════════════════════════════════════════════════════════════

def _prob_bar_html(home: str, away: str, hw: float, dw: float, aw: float) -> str:
    """
    Háromrészű vízszintes valószínűségi bar HTML stringként.
    Hazai (rózsaszín) / Döntetlen (szürke) / Vendég (zöld).
    """
    return f"""
    <div style="margin:14px 0 6px;">
        <div style="display:flex;border-radius:8px;overflow:hidden;height:32px;
                    font-size:12px;font-weight:700;">
            <div style="background:linear-gradient(135deg,#e84393,#c0306e);width:{hw}%;
                        display:flex;align-items:center;justify-content:center;
                        color:#fff;white-space:nowrap;padding:0 6px;min-width:36px;">
                {hw:.0f}%
            </div>
            <div style="background:linear-gradient(135deg,#555,#333);width:{dw}%;
                        display:flex;align-items:center;justify-content:center;
                        color:#ccc;white-space:nowrap;padding:0 6px;min-width:32px;">
                {dw:.0f}%
            </div>
            <div style="background:linear-gradient(135deg,#00b35a,#007a3e);width:{aw}%;
                        display:flex;align-items:center;justify-content:center;
                        color:#fff;white-space:nowrap;padding:0 6px;min-width:36px;">
                {aw:.0f}%
            </div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:10px;
                    color:#7766aa;margin-top:4px;letter-spacing:0.5px;">
            <span>🏠 {home}</span><span>🤝 Döntetlen</span><span>✈️ {away}</span>
        </div>
    </div>
    """


# ══════════════════════════════════════════════════════════════
#  Modell kártyák – segédfüggvények
# ══════════════════════════════════════════════════════════════

def _mini_prob_bar(label: str, pct: float, color: str) -> str:
    """Egyetlen valószínűség sor vékony progress bar-ral (modell kártyán belül)."""
    pct = max(0.0, min(100.0, float(pct)))
    return (
        f'<div style="margin-bottom:7px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;'
        f'font-size:11px;color:#9988bb;margin-bottom:3px;">'
        f'<span>{label}</span>'
        f'<span style="color:#fff;font-weight:700;">{pct:.1f}%</span>'
        f'</div>'
        f'<div style="background:rgba(255,255,255,0.07);border-radius:4px;height:5px;">'
        f'<div style="background:{color};border-radius:4px;height:5px;'
        f'width:{pct}%;transition:width 0.4s ease;"></div>'
        f'</div>'
        f'</div>'
    )


def _model_probs_content(
    hw: float,
    dw: float,
    aw: float,
    top_score: str = "",
    btts_yes: float = 0,
    ou_over: float = 0,
    show_extended: bool = True,
) -> str:
    """
    Modell kártya belső tartalma: három mini progress bar +
    opcionálisan pontoseredmény és BTTS pill-ek.
    """
    h_bar = _mini_prob_bar("🏠 Hazai",     hw, "#e84393")
    d_bar = _mini_prob_bar("🤝 Döntetlen", dw, "#f39c12")
    a_bar = _mini_prob_bar("✈️ Vendég",    aw, "#00b35a")

    ext_html = ""
    if show_extended and (top_score or btts_yes):
        score_val = top_score if top_score else "–"
        btts_str  = f"{btts_yes:.0f}%"
        ext_html  = (
            '<div style="margin-top:10px;padding-top:10px;'
            'border-top:1px solid rgba(255,255,255,0.07);">'
            '<div style="display:flex;flex-wrap:wrap;gap:5px;justify-content:center;">'
            # Pontoseredmény pill
            '<div style="display:flex;flex-direction:column;align-items:center;'
            'background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.10);'
            'border-radius:8px;padding:5px 10px;min-width:52px;">'
            '<span style="font-size:9px;color:#7766aa;letter-spacing:0.5px;'
            'text-transform:uppercase;margin-bottom:2px;">Eredmény</span>'
            '<span style="font-size:13px;font-weight:700;color:#fff;'
            f'font-family:\'Space Grotesk\',sans-serif;">{score_val}</span>'
            '</div>'
            # BTTS pill
            '<div style="display:flex;flex-direction:column;align-items:center;'
            'background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.10);'
            'border-radius:8px;padding:5px 10px;min-width:52px;">'
            '<span style="font-size:9px;color:#7766aa;letter-spacing:0.5px;'
            'text-transform:uppercase;margin-bottom:2px;">BTTS</span>'
            '<span style="font-size:13px;font-weight:700;color:#00cec9;'
            f'font-family:\'Space Grotesk\',sans-serif;">{btts_str}</span>'
            '</div>'
            '</div>'
            '</div>'
        )

    return h_bar + d_bar + a_bar + ext_html


def _render_model_card_unlocked(
    model_name: str,
    icon: str,
    color: str,
    badge_text: str,
    hw: float,
    dw: float,
    aw: float,
    top_score: str = "",
    btts_yes: float = 0,
    ou_over: float = 0,
) -> None:
    """Feloldott modell kártya – ragyogó szegéllyel, radial gradient háttérrel."""
    content = _model_probs_content(hw, dw, aw, top_score, btts_yes, ou_over)
    st.markdown(
        f'<div style="background:linear-gradient(160deg,#1a1035 0%,#110c28 100%);'
        f'border:1px solid {color}44;border-top:3px solid {color};border-radius:16px;'
        f'padding:18px 16px 16px;height:100%;box-shadow:0 6px 24px {color}18;'
        f'position:relative;overflow:hidden;">'
        f'<div style="position:absolute;top:-40px;right:-40px;width:120px;height:120px;'
        f'background:radial-gradient(circle,{color}28 0%,transparent 70%);pointer-events:none;"></div>'
        f'<div style="text-align:center;margin-bottom:12px;position:relative;">'
        f'<div style="font-size:26px;margin-bottom:5px;">{icon}</div>'
        f'<div style="color:{color};font-size:9px;font-weight:800;letter-spacing:1.5px;'
        f'text-transform:uppercase;margin-bottom:3px;">{badge_text}</div>'
        f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:14px;'
        f'font-weight:700;color:#fff;">{model_name}</div>'
        f'</div>'
        f'<div style="border-top:1px solid {color}22;padding-top:12px;">'
        + content +
        f'</div></div>',
        unsafe_allow_html=True,
    )


def _render_model_card_locked(
    fid: str,
    model_name: str,
    icon: str,
    color: str,
    badge_text: str,
    credit_cost: int,
    unlock_key: str,
    prof: dict,
    save_profile_func,
) -> None:
    """
    Zárolt modell kártya lock-screen stílusban.
    Gomb megnyomásával feloldható, ha elegendő kredit áll rendelkezésre.
    """
    st.markdown(
        f'<div style="background:rgba(14,10,32,0.65);border:1px dashed {color}44;'
        f'border-radius:16px;padding:18px 16px 10px;height:100%;text-align:center;'
        f'position:relative;overflow:hidden;">'
        f'<div style="position:absolute;top:-30px;right:-30px;width:90px;height:90px;'
        f'background:radial-gradient(circle,{color}14 0%,transparent 70%);"></div>'
        f'<div style="font-size:28px;margin-bottom:6px;filter:grayscale(0.3);">🔒</div>'
        f'<div style="color:{color};font-size:9px;font-weight:800;letter-spacing:1.5px;'
        f'text-transform:uppercase;margin-bottom:3px;">{badge_text}</div>'
        f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:14px;'
        f'font-weight:700;color:#888;margin-bottom:4px;">{model_name}</div>'
        f'<div style="font-size:12px;color:#554488;margin-bottom:14px;">'
        f'{credit_cost} Kredit szükséges</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    btn_key = f"btn_{model_name.replace(' ', '_')}_{fid}"
    if st.button(f"🔓 Feloldás – {credit_cost} kr", key=btn_key, use_container_width=True):
        if prof.get("credits", 0) >= credit_cost:
            prof["credits"] -= credit_cost
            st.session_state[unlock_key] = True
            save_profile_func(prof)
            st.rerun()
        else:
            st.error(f"Nincs elég kredited! ({prof.get('credits', 0)}/{credit_cost})")


# ══════════════════════════════════════════════════════════════
#  Tippelési meccs kártya (fő)
# ══════════════════════════════════════════════════════════════

def render_tipping_match_card(
    fx: dict,
    res: dict | None,
    comp_pick: str | None,
    is_tipped: bool,
    form_key: str,
    on_submit,
    prof: dict,
    save_profile_func,
    predictor=None,
    algo: str = "Poisson (Matematikai)",
) -> None:
    """
    Teljes tippelési egység egy meccshez:
      - Meccs fejléc (logók, VS, dátum, tippelve badge)
      - Modell kártyák 4 oszlopban (Poisson ingyenes; Logisztikus/XGBoost/Hibrid kreditért)
      - Tippelési form (pontos végeredmény beírása)

    Args:
        fx               : fixture dict { 'id', 'home', 'away', 'date', 'time' }
        res              : alap Poisson-predikció dict (vagy None)
        comp_pick        : a gép tippje (kimenetel string vagy None)
        is_tipped        : True ha már tippelt erre a meccsre
        form_key         : egyedi kulcs a Streamlit form azonosításához
        choice_map       : { 'Hazai győzelem': ..., ... } tipp-leképzés
        btts_map         : BTTS opcióleképzés
        on_submit        : callback(kimenetel, pontoseredmény, btts) – tipp mentésekor hívódik
        prof             : felhasználói profil dict
        save_profile_func: profil mentő függvény
        predictor        : Predictor objektum (opcionális, modell kártyákhoz)
    """
    home, away = fx["home"], fx["away"]
    h_b64 = logo_b64(home)
    a_b64 = logo_b64(away)

    h_img_big = (
        f'<img src="data:image/png;base64,{h_b64}" style="width:64px;height:64px;object-fit:contain;">'
        if h_b64 else "⚽"
    )
    a_img_big = (
        f'<img src="data:image/png;base64,{a_b64}" style="width:64px;height:64px;object-fit:contain;">'
        if a_b64 else "⚽"
    )

    match_dt     = f"{fx['date']} {fx.get('time', '') or '--:--'}"
    tipped_badge = (
        '<span style="background:rgba(46,204,113,0.2);border:1px solid rgba(46,204,113,0.4);'
        'color:#2ecc71;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;'
        'letter-spacing:0.5px;"> ✅  Tippelve</span>'
        if is_tipped else
        '<span style="background:rgba(108,63,197,0.2);border:1px solid rgba(108,63,197,0.4);'
        'color:#9b59f5;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;'
        '"> 🎯  Tippelj!</span>'
    )

    # ── Fejléc kártya ──
    st.markdown(f"""
    <div style="background:linear-gradient(160deg,#1a1035 0%,#110c28 100%);
                border:1px solid rgba(108,63,197,0.35);border-radius:20px;
                padding:22px 24px 20px;margin-bottom:20px;
                box-shadow:0 4px 24px rgba(0,0,0,0.4);">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <span style="font-size:12px;color:#7766aa;letter-spacing:1px;
                         background:rgba(108,63,197,0.12);border:1px solid rgba(108,63,197,0.25);
                         border-radius:8px;padding:4px 10px;"> 📅  {match_dt}</span>
            {tipped_badge}
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;">
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;
                             justify-content:center;background:rgba(255,255,255,0.04);
                             border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {h_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                              font-size:16px;color:#fff;line-height:1.2;">{home}</span>
            </div>
            <div style="display:flex;flex-direction:column;align-items:center;gap:6px;flex-shrink:0;">
                <div style="background:rgba(108,63,197,0.25);border:1px solid rgba(108,63,197,0.4);
                            border-radius:10px;padding:6px 16px;font-weight:700;
                            color:#9b59f5;font-size:14px;">VS</div>
            </div>
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;
                             justify-content:center;background:rgba(255,255,255,0.04);
                             border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {a_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;
                              font-size:16px;color:#fff;line-height:1.2;">{away}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    fid = fx.get("id", f"{fx['date']}_{home}_{away}")

    # ── Modell kártyák ──
    if not is_tipped and res:
        st.markdown('<div class="section-title">🧠 Prediktív Modellek (Súgó)</div>', unsafe_allow_html=True)

        # Kredit egyenleg
        st.markdown(
            f"<div style='text-align:right;font-size:12px;color:#9988bb;margin-bottom:12px;'>"
            f"Jelenlegi egyenleged: <b style='color:#00b894;'>{prof.get('credits', 0)} Kredit</b></div>",
            unsafe_allow_html=True,
        )

        # Session kulcsok a feloldott állapot tárolásához
        log_key = f"unlocked_log_{fid}"
        xgb_key = f"unlocked_xgb_{fid}"
        hyb_key = f"unlocked_hyb_{fid}"

        def _get_pred(algo_name: str, fallback=None) -> dict | None:
            """Predikciót kér le a predictor-tól; fallback-re tér vissza hiba esetén."""
            if predictor:
                try:
                    return predictor.get_prediction(
                        home, away,
                        algorithm=algo_name,
                        prediction_date=fx["date"],
                        mode="avg_goals",
                    )
                except Exception:
                    pass
            return fallback or res

        def _extract(p: dict | None) -> tuple:
            """Kiszedi a valószínűségeket és kiterjesztett adatokat egy predikció dict-ből."""
            if not p:
                return 0.0, 0.0, 0.0, "", 0.0, 0.0
            hw       = p.get("home_win_prob", 0)
            dw       = p.get("draw_prob", 0)
            aw       = p.get("away_win_prob", 0)
            ext      = p.get("extended", {})
            scores   = ext.get("top_scores", [])
            top_sc   = scores[0]["score"] if scores else ""
            btts_yes = ext.get("btts_yes", 0)  # build_extended_markets() "btts_yes" kulcsot ad vissza
            ou_over  = ext.get("over_under", {}).get("2.5", {}).get("over", 0)  # over_under["2.5"]["over"]
            return hw, dw, aw, top_sc, float(btts_yes), float(ou_over)

        c1, c2, c3, c4 = st.columns(4, gap="small")

        # 1. Poisson – mindig ingyenes (nincs pontos végeredmény / BTTS pill)
        with c1:
            p_poi = _get_pred("Poisson (Matematikai)", res)
            hw, dw, aw, top, btts, ou = _extract(p_poi)
            _render_model_card_unlocked("Poisson", "📐", "#00b894", "✓ Ingyenes",
                                        hw, dw, aw, "", 0, 0)

        # 2. Logisztikus – 5 Kredit (nincs pontos végeredmény / BTTS pill)
        with c2:
            if st.session_state.get(log_key):
                p_log = _get_pred("Logisztikus Regresszió")
                hw, dw, aw, top, btts, ou = _extract(p_log)
                _render_model_card_unlocked("Logisztikus", "📊", "#74b9ff", "✓ Feloldva",
                                            hw, dw, aw, "", 0, 0)
            else:
                _render_model_card_locked(fid, "Logisztikus", "📊", "#74b9ff",
                                          "5 Kredit", 5, log_key, prof, save_profile_func)

        # 3. XGBoost – 10 Kredit (nincs pontos végeredmény / BTTS pill)
        with c3:
            if st.session_state.get(xgb_key):
                p_xgb = _get_pred("XGBoost")
                hw, dw, aw, top, btts, ou = _extract(p_xgb)
                _render_model_card_unlocked("XGBoost", "🌲", "#fdcb6e", "✓ Feloldva",
                                            hw, dw, aw, "", 0, 0)
            else:
                _render_model_card_locked(fid, "XGBoost", "🌲", "#fdcb6e",
                                          "10 Kredit", 10, xgb_key, prof, save_profile_func)

        # 4. Hibrid AI – 15 Kredit
        with c4:
            if st.session_state.get(hyb_key):
                p_hyb = _get_pred("Hibrid (Profi)")
                hw, dw, aw, top, btts, ou = _extract(p_hyb)
                _render_model_card_unlocked("Hibrid AI", "🤖", "#a29bfe", "✓ Feloldva",
                                            hw, dw, aw, top, btts, ou)
            else:
                _render_model_card_locked(fid, "Hibrid AI", "🤖", "#a29bfe",
                                          "15 Kredit", 15, hyb_key, prof, save_profile_func)

        st.markdown("<br>", unsafe_allow_html=True)

    # ── Ha már tippelt: badge és visszatérés ──
    if is_tipped:
        st.markdown("""
        <div style="background:linear-gradient(160deg,rgba(46,204,113,0.08) 0%,rgba(39,174,96,0.04) 100%);
                    border:1px solid rgba(46,204,113,0.35);border-left:4px solid #2ecc71;
                    border-radius:16px;padding:18px 22px;display:flex;align-items:center;
                    gap:14px;margin-bottom:16px;">
            <div style="font-size:28px;">✅</div>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:15px;font-weight:700;
                             color:#2ecc71;margin-bottom:2px;">Tipp rögzítve!</div>
                <div style="font-size:12px;color:#7dcea0;">
                    Erre a meccsre már leadtál tippet.
                    A részleteket a <b>Profil & Napló</b> fülön találod.
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Tippelési form ──
    home_short = home[:14] + "…" if len(home) > 14 else home
    away_short = away[:14] + "…" if len(away) > 14 else away

    stadium_b64 = file_to_b64("kepek/stadium.jpg")
    form_bg = (
        f"linear-gradient(135deg,rgba(14,10,32,0.85),rgba(8,6,18,0.95)),"
        f" url('data:image/jpg;base64,{stadium_b64}') center/cover"
        if stadium_b64 else "linear-gradient(160deg,#16102e 0%,#0e0922 100%)"
    )

    # Form stílus injektálás
    st.markdown(f"""
    <style>
    [data-testid="stForm"] {{
        background: {form_bg} !important;
        border: 1px solid rgba(108,63,197,0.45) !important;
        border-radius: 20px !important;
        padding: 0 !important;
        box-shadow: 0 8px 40px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.04) !important;
        overflow: hidden !important;
    }}
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button {{
        background: linear-gradient(135deg,#6c3fc5 0%,#9b59f5 60%,#b07cff 100%) !important;
        border: none !important; border-radius: 12px !important;
        font-size: 16px !important; font-weight: 800 !important;
        letter-spacing: 0.5px !important; padding: 14px 0 !important;
        box-shadow: 0 4px 20px rgba(108,63,197,0.5) !important;
    }}
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 30px rgba(108,63,197,0.7) !important;
    }}
    [data-testid="stForm"] input[type="number"] {{
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(108,63,197,0.4) !important;
        border-radius: 10px !important; color: #fff !important;
        font-family: 'Space Grotesk', sans-serif !important;
        font-size: 22px !important; font-weight: 700 !important;
        text-align: center !important;
    }}
    </style>
    """, unsafe_allow_html=True)

    with st.form(form_key, border=False):
        st.markdown('<div style="padding:24px 24px 12px;">', unsafe_allow_html=True)

        # Cím
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:center;'
            'gap:8px;margin-bottom:20px;">'
            '<div style="width:4px;height:18px;background:linear-gradient(180deg,#00cec9,#6c3fc5);'
            'border-radius:2px;"></div>'
            '<span style="font-size:14px;color:#c8b8ff;text-transform:uppercase;'
            'letter-spacing:1.5px;font-weight:800;">Mi lesz a pontos végeredmény?</span>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Gól input mezők – középre igazítva
        _, col_score, _ = st.columns([1, 1.5, 1])
        with col_score:
            s1, s_sep, s2 = st.columns([4, 1, 4])
            with s1:
                st.markdown(
                    f'<div style="font-size:13px;color:#9988bb;text-align:center;margin-bottom:8px;'
                    f'font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
                    f'{home_short}</div>',
                    unsafe_allow_html=True,
                )
                home_goals = st.number_input(
                    "Hazai", min_value=0, max_value=20, value=0, step=1,
                    key=f"hg_{form_key}", label_visibility="collapsed",
                )
            with s_sep:
                st.markdown(
                    '<div style="text-align:center;color:#6c3fc5;font-size:26px;'
                    'font-weight:800;margin-top:22px;">:</div>',
                    unsafe_allow_html=True,
                )
            with s2:
                st.markdown(
                    f'<div style="font-size:13px;color:#9988bb;text-align:center;margin-bottom:8px;'
                    f'font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">'
                    f'{away_short}</div>',
                    unsafe_allow_html=True,
                )
                away_goals = st.number_input(
                    "Vendég", min_value=0, max_value=20, value=0, step=1,
                    key=f"ag_{form_key}", label_visibility="collapsed",
                )

        st.markdown('</div>', unsafe_allow_html=True)

        # Submit gomb
        st.markdown('<div style="padding:0 24px 24px;margin-top:16px;">', unsafe_allow_html=True)
        submitted = st.form_submit_button("🎯  Tipp rögzítése", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if submitted:
            hg, ag     = int(home_goals), int(away_goals)
            score_str  = f"{hg}-{ag}"

            # Kimenetel és BTTS automatikus meghatározása a gólokból
            auto_outcome = "Hazai győzelem" if hg > ag else ("Vendég győzelem" if ag > hg else "Döntetlen")
            auto_btts    = "Igen" if (hg > 0 and ag > 0) else "Nem"

            on_submit(auto_outcome, score_str, auto_btts)