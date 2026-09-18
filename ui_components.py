"""ui_komponensek.py – Újrafelhasználható UI elemek a Premier League predikciós apphoz."""
import os, base64, datetime
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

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
    "Nottingham Forest":"nottingham-forest.football-logos.cc.png",
    "Nottingham":       "nottingham-forest.football-logos.cc.png",
    "Nott'm":           "nottingham-forest.football-logos.cc.png",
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
    "Monday":"Hétfő", "Tuesday":"Kedd", "Wednesday":"Szerda",
    "Thursday":"Csütörtök", "Friday":"Péntek", "Saturday":"Szombat", "Sunday":"Vasárnap",
}

# ── Rang/szint tábla ──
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
_RANK_LEGEND   = ("A Futball Istene",  "👑", "linear-gradient(135deg, #ff9f43, #ff6b6b)")
_RANK_FALLBACK = ("Fotelkommentátor", "🛋️", "#95a5a6")


# ── Segédfüggvények ──
@st.cache_data(show_spinner=False)
def file_to_b64(path: str) -> str:
    """Fájlt base64 stringgé alakít; üres stringet ad vissza hiba esetén."""
    try:
        with open(path, "rb") as f: return base64.b64encode(f.read()).decode()
    except Exception: return ""

@st.cache_data(show_spinner=False)
def logo_b64(team: str) -> str:
    fname = TEAM_LOGO_FILES.get(team, "")
    return file_to_b64(os.path.join(LOGO_FOLDER, fname)) if fname else ""

def logo_img_tag(team: str, size: int = 40) -> str:
    """HTML img taget generál a csapat logójához, vagy ⚽ emojit ad vissza."""
    b64 = logo_b64(team)
    return (f'<img src="data:image/png;base64,{b64}" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;vertical-align:middle;">'
            if b64 else "⚽")

def get_rank_info(level: int) -> tuple[str, str, str]:
    """Visszaadja a szinthez tartozó (rang_neve, emoji, szín) tuple-t."""
    tier = level // 10
    if tier >= 10: return _RANK_LEGEND
    return _RANK_TABLE.get(tier, _RANK_FALLBACK)

def _xp_threshold(level: int) -> int:
    return 1000 + ((level - 1) // 10) * 200


# ── CSS és layout ──

def inject_css(bg_path: str = "kepek/gyep.jpg") -> None:
    """Betölti a style.css-t és injektálja az oldalra, opcionálisan háttérképpel."""
    bg = file_to_b64(bg_path)
    bg_style = (
        f'background: linear-gradient(rgba(8,6,18,0.88), rgba(8,6,18,0.95)),'
        f' url("data:image/jpg;base64,{bg}"); background-size:cover; background-attachment:fixed;'
        if bg else "background: #08060f;"
    )
    css_b64 = file_to_b64("view/style.css")
    raw_css = base64.b64decode(css_b64).decode() if css_b64 else ""

    # Stadium háttér a tippelési formhoz – egyszer generálva itt, session state-be mentve
    stadium_b64 = file_to_b64("kepek/stadium.jpg")
    form_bg = (
        f"linear-gradient(135deg,rgba(14,10,32,0.85),rgba(8,6,18,0.95)), url('data:image/jpg;base64,{stadium_b64}') center/cover"
        if stadium_b64 else "linear-gradient(160deg,#16102e 0%,#0e0922 100%)"
    )
    import streamlit as _st
    _st.session_state["_form_bg_css"] = form_bg

    # Hozzáadunk egy parancsot, ami eltünteti a láthatatlan felső sávot és engedi a kattintásokat
    hide_header_css = """
        [data-testid="stHeader"] {
            background: transparent !important;
            pointer-events: none !important;
        }
        /* De a benne lévő gombokra/menüre engedélyezzük a kattintást, hogy működjenek */
        [data-testid="stHeader"] button, [data-testid="stHeader"] a {
            pointer-events: auto !important;
        }
        .block-container {
            padding-top: 2rem !important;
        }
    """

    st.markdown(
        f'<style>{hide_header_css} .stApp {{{bg_style} color:#e8e4f0; font-family:"Inter",sans-serif;}}{raw_css}</style>',
        unsafe_allow_html=True)

def render_header(logo_path: str = "kepek/logo2.png") -> None:
    """Megjeleníti az alkalmazás fejlécét."""
    b64 = file_to_b64(logo_path)
    img = (f'<img src="data:image/png;base64,{b64}" style="width:196px;height:96px;object-fit:contain;">'
           if b64 else '<span style="font-size:72px;">⚽</span>')
    st.markdown(f"""
        <div class="pl-header">
            {img}
            <div class="pl-header-text">
                <h1>Premier League</h1>
                <p>Adatvezérelt Predikciós Rendszer</p>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ── Profil megjelenítők ──

def render_sidebar_profile(prof: dict) -> None:
    """Kompakt profilkártya a sidebarhoz (szint, XP-bar, találati arány)."""
    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    req_xp   = _xp_threshold(prof["user_level"])
    xp_pct   = min(100, int(prof["user_xp"] / req_xp * 100))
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
                    <div style="font-size:11px;color:#9b59f5;">Szint {prof['user_level']} · {rank_icon} {rank_name}</div>
                </div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:12px;color:#9988bb;margin-bottom:6px;">
                <span>XP: {prof['user_xp']} / {req_xp}</span>
                <span>Találati arány: {win_rate}%</span>
            </div>
            <div style="background:rgba(108,63,197,0.2);border-radius:4px;height:6px;">
                <div style="background:linear-gradient(90deg,#6c3fc5,#9b59f5);border-radius:4px;height:6px;width:{xp_pct}%;"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_profile_card(prof: dict) -> None:
    """Teljes profilkártya a Profil fülhöz."""
    req_xp = _xp_threshold(prof["user_level"])
    xp_pct = min(100, int(prof["user_xp"] / req_xp * 100))
    rank_name, rank_icon, rank_color = get_rank_info(prof["user_level"])
    st.markdown(f"""
        <div class="profile-card">
            <div class="profile-avatar">👤</div>
            <div class="profile-name">{prof['username']}</div>
            <div>
                <span class="badge-analyst" style="background:{rank_color};color:#fff;border:1px solid rgba(255,255,255,0.2);">
                    {rank_icon} {rank_name}
                </span>
            </div>
            <div class="level-label">Jelenlegi szint</div>
            <div class="level-value">{prof['user_level']}</div>
            <div class="xp-bar-bg"><div class="xp-bar-fill" style="width:{xp_pct}%;"></div></div>
            <div class="xp-text">📈 {prof['user_xp']} / {req_xp} XP</div>
        </div>
    """, unsafe_allow_html=True)

def render_stat_cards(prof: dict) -> None:
    """4 statisztika kártya: találati arány, helyes tippek, széria, gép legyőzve."""
    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    cards = [
        ("Találati arány",  f"{win_rate}%",                      "#00cec9", f"Összes tipp: {prof['total_tips']}"),
        ("Helyes tippek",   prof["correct_tips"],                "#2ecc71", "sikeres predikció"),
        ("Rekord széria",   f"{prof['max_streak']} 🔥",           "#e17055", f"Aktuális: {prof['current_streak']}"),
        ("Gép legyőzve",    f"{prof.get('beat_computer', 0)} 🤖", "#9b59f5", "olyankor, ha a gép tévedett"),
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


# ── Meccs kártyák ──

def render_match_card(lp: dict) -> None:
    """Nagy meccs kártya (algoritmus neve, dátum, logók, csapatnevek)."""
    h_img = logo_img_tag(lp["home"], 64)
    a_img = logo_img_tag(lp["away"], 64)
    st.markdown(f"""
        <div class="match-card">
            <div style="text-align:center;font-size:11px;color:#7766aa;text-transform:uppercase;letter-spacing:2px;margin-bottom:20px;">
                {lp['date']}
            </div>
            <div class="match-vs-row" style="gap:16px;">
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;justify-content:center;
                                background:rgba(255,255,255,0.04);border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {h_img}
                    </div>
                    <span class="team-name-big">{lp['home']}</span>
                </div>
                <div class="vs-badge" style="flex:0;align-self:center;">VS</div>
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;justify-content:center;
                                background:rgba(255,255,255,0.04);border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {a_img}
                    </div>
                    <span class="team-name-big">{lp['away']}</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_prediction_header(fid, date_str, time_str, tipped_badge_html,
                              h_logo_html, home_team, a_logo_html, away_team, btn_label):
    """Rendereli a predikciós oldal egyedi mérkőzés fejlécét."""
    st.markdown(f"""
    <style>
    div[data-testid="stButton"]:has(button[data-testid="tip_open_{fid}"]) button,
    button[data-testid="tip_open_{fid}"] {{
        border-radius:0 0 16px 16px !important; margin-top:0 !important;
        border-top:1px solid rgba(108,63,197,0.5) !important;
    }}
    </style>
    <div style="background:linear-gradient(160deg,#1c1240 0%,#110c28 100%);
                border:1px solid rgba(108,63,197,0.38);border-bottom:none;
                border-radius:18px 18px 0 0;padding:18px 16px 16px;box-shadow:0 6px 28px rgba(0,0,0,0.45);">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
            <span style="font-size:12px;color:#8877bb;background:rgba(108,63,197,0.12);
                         border:1px solid rgba(108,63,197,0.22);border-radius:8px;
                         padding:3px 10px;letter-spacing:0.5px;font-weight:600;">📅 {date_str} {time_str}</span>
            {tipped_badge_html}
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;">
                <div style="width:72px;height:72px;background:rgba(255,255,255,0.04);
                             border:1px solid rgba(108,63,197,0.2);border-radius:50%;
                             display:flex;align-items:center;justify-content:center;padding:6px;">{h_logo_html}</div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:14px;
                              color:#fff;text-align:center;line-height:1.25;">{home_team}</span>
            </div>
            <div style="background:rgba(108,63,197,0.22);border:1px solid rgba(108,63,197,0.4);
                        border-radius:10px;padding:6px 14px;font-weight:700;color:#9b59f5;font-size:13px;flex-shrink:0;">VS</div>
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;">
                <div style="width:72px;height:72px;background:rgba(255,255,255,0.04);
                             border:1px solid rgba(108,63,197,0.2);border-radius:50%;
                             display:flex;align-items:center;justify-content:center;padding:6px;">{a_logo_html}</div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:14px;
                              color:#fff;text-align:center;line-height:1.25;">{away_team}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── Fixtures ──

def render_fixture_row(fx: dict) -> None:
    """Egy fixture sor (csapatok, eredmény/időpont, státusz badge)."""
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
    """Fixture listát napok szerint csoportosítva jelenít meg (magyar nap-nevekkel)."""
    grouped: dict[str, list] = {}
    for fx in fixtures: grouped.setdefault(fx["date"], []).append(fx)
    for date_str in sorted(grouped):
        day_fx = grouped[date_str]
        try:
            d      = datetime.datetime.strptime(date_str, "%Y-%m-%d")
            hu_day = HU_DAYS.get(d.strftime("%A"), d.strftime("%A"))
            rnd    = day_fx[0].get("round", "")
            label  = f"{hu_day}, {d.strftime('%Y. %m. %d.')}" + (f" · {rnd}. forduló" if rnd else "")
        except Exception:
            label = date_str
        st.markdown(f'<div class="fixture-day-label">📆 {label}</div>', unsafe_allow_html=True)
        for fx in day_fx: render_fixture_row(fx)


# ── Tabella ──

def render_standings_table(df) -> None:
    """Tabellát jelenít meg stadion háttérképpel és európai helyezési jelmagyarázattal."""
    table_html  = df.to_html(index=False, border=0, escape=False)
    stadium_b64 = file_to_b64("kepek/stadium.jpg")
    bg_style    = (f"background-image: url('data:image/jpg;base64,{stadium_b64}');"
                   if stadium_b64 else "background: #110c28;")
    st.markdown(f"""
    <div class="standings-wrap">
        <div class="standings-bg" style="{bg_style}"></div>
        <div class="standings-overlay"></div>
        <div class="standings-content">
            <style>
                .standings-content table  {{width:100%;border-collapse:collapse;color:white;}}
                .standings-content th     {{text-align:left;padding:10px 12px;background:rgba(255,255,255,0.04);
                    border-bottom:1px solid rgba(255,255,255,0.12);text-transform:uppercase;font-size:10px;letter-spacing:1.5px;color:#9988bb;}}
                .standings-content th:first-child, .standings-content td:first-child
                    {{width:42px;text-align:center;padding-left:8px;padding-right:4px;}}
                .standings-content td     {{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,0.04);font-size:14px;}}
                .standings-content tr:hover td {{background:rgba(108,63,197,0.12);}}
                .standings-content tr td:first-child {{border-left:4px solid transparent;}}
                .standings-content tr:nth-child(-n+5) td:first-child   {{border-left-color:#00bcd4;}}
                .standings-content tr:nth-child(6) td:first-child,
                .standings-content tr:nth-child(7) td:first-child       {{border-left-color:#ff9800;}}
                .standings-content tr:nth-child(8) td:first-child       {{border-left-color:#4caf50;}}
                .standings-content tr:nth-last-child(-n+3) td:first-child {{border-left-color:#f44336;}}
                .legend {{display:flex;gap:16px;flex-wrap:wrap;margin-top:16px;padding-top:14px;
                    border-top:1px solid rgba(255,255,255,0.08);font-size:12px;color:#9988bb;}}
                .legend-item {{display:flex;align-items:center;gap:6px;}}
                .ldot {{width:10px;height:10px;border-radius:2px;flex-shrink:0;}}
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


# ── Valószínűségi progress bar-ok ──

def _prob_bar_html(home: str, away: str, hw: float, dw: float, aw: float) -> str:
    """Háromrészű vízszintes valószínűségi bar HTML stringként."""
    return f"""
    <div style="margin:14px 0 6px;">
        <div style="display:flex;border-radius:8px;overflow:hidden;height:32px;font-size:12px;font-weight:700;">
            <div style="background:linear-gradient(135deg,#e84393,#c0306e);width:{hw}%;
                        display:flex;align-items:center;justify-content:center;color:#fff;padding:0 6px;min-width:36px;">{hw:.0f}%</div>
            <div style="background:linear-gradient(135deg,#555,#333);width:{dw}%;
                        display:flex;align-items:center;justify-content:center;color:#ccc;padding:0 6px;min-width:32px;">{dw:.0f}%</div>
            <div style="background:linear-gradient(135deg,#00b35a,#007a3e);width:{aw}%;
                        display:flex;align-items:center;justify-content:center;color:#fff;padding:0 6px;min-width:36px;">{aw:.0f}%</div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:10px;color:#7766aa;margin-top:4px;letter-spacing:0.5px;">
            <span>🏠 {home}</span><span>🤝 Döntetlen</span><span>✈️ {away}</span>
        </div>
    </div>
    """


# ── Modell kártyák ──

def _mini_prob_bar(label: str, pct: float, color: str) -> str:
    """Egyetlen valószínűség sor vékony progress bar-ral."""
    pct = max(0.0, min(100.0, float(pct)))
    return (
        f'<div style="margin-bottom:7px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;font-size:11px;color:#9988bb;margin-bottom:3px;">'
        f'<span>{label}</span><span style="color:#fff;font-weight:700;">{pct:.1f}%</span></div>'
        f'<div style="background:rgba(255,255,255,0.07);border-radius:4px;height:5px;">'
        f'<div style="background:{color};border-radius:4px;height:5px;width:{pct}%;transition:width 0.4s ease;"></div>'
        f'</div></div>'
    )

def _model_probs_content(hw, dw, aw, top_score="", btts_yes=0, show_extended=True) -> str:
    """Modell kártya belső tartalma: három mini bar + opcionálisan pontoseredmény és BTTS pill."""
    bars = _mini_prob_bar("🏠 Hazai", hw, "#e84393") + _mini_prob_bar("🤝 Döntetlen", dw, "#f39c12") + _mini_prob_bar("✈️ Vendég", aw, "#00b35a")
    ext_html = ""
    if show_extended and (top_score or btts_yes):
        ext_html = (
            '<div style="margin-top:10px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.07);">'
            '<div style="display:flex;flex-wrap:wrap;gap:5px;justify-content:center;">'
            '<div style="display:flex;flex-direction:column;align-items:center;background:rgba(255,255,255,0.05);'
            'border:1px solid rgba(255,255,255,0.10);border-radius:8px;padding:5px 10px;min-width:52px;">'
            '<span style="font-size:9px;color:#7766aa;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:2px;">Eredmény</span>'
            f'<span style="font-size:13px;font-weight:700;color:#fff;font-family:\'Space Grotesk\',sans-serif;">{top_score if top_score else "–"}</span></div>'
            '<div style="display:flex;flex-direction:column;align-items:center;background:rgba(255,255,255,0.05);'
            'border:1px solid rgba(255,255,255,0.10);border-radius:8px;padding:5px 10px;min-width:52px;">'
            '<span style="font-size:9px;color:#7766aa;letter-spacing:0.5px;text-transform:uppercase;margin-bottom:2px;">BTTS</span>'
            f'<span style="font-size:13px;font-weight:700;color:#00cec9;font-family:\'Space Grotesk\',sans-serif;">{btts_yes:.0f}%</span></div>'
            '</div></div>'
        )
    return bars + ext_html

def _render_model_card_unlocked(model_name, icon, color, badge_text, hw, dw, aw, top_score="", btts_yes=0) -> None:
    """Feloldott modell kártya – ragyogó szegéllyel, radial gradient háttérrel."""
    content = _model_probs_content(hw, dw, aw, top_score, btts_yes)
    st.markdown(
        f'<div style="background:linear-gradient(160deg,#1a1035 0%,#110c28 100%);border:1px solid {color}44;'
        f'border-top:3px solid {color};border-radius:16px;padding:18px 16px 16px;height:100%;'
        f'box-shadow:0 6px 24px {color}18;position:relative;overflow:hidden;">'
        f'<div style="position:absolute;top:-40px;right:-40px;width:120px;height:120px;'
        f'background:radial-gradient(circle,{color}28 0%,transparent 70%);pointer-events:none;"></div>'
        f'<div style="text-align:center;margin-bottom:12px;position:relative;">'
        f'<div style="font-size:26px;margin-bottom:5px;">{icon}</div>'
        f'<div style="color:{color};font-size:9px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:3px;">{badge_text}</div>'
        f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:14px;font-weight:700;color:#fff;">{model_name}</div></div>'
        f'<div style="border-top:1px solid {color}22;padding-top:12px;">' + content + '</div></div>',
        unsafe_allow_html=True)

def _render_model_card_locked(fid, model_name, icon, color, badge_text, credit_cost, unlock_key, prof, save_profile_func) -> None:
    """Zárolt modell kártya – gomb megnyomásával feloldható, ha elegendő kredit áll rendelkezésre."""
    st.markdown(
        f'<div style="background:rgba(14,10,32,0.65);border:1px dashed {color}44;border-radius:16px;'
        f'padding:18px 16px 10px;height:100%;text-align:center;position:relative;overflow:hidden;">'
        f'<div style="position:absolute;top:-30px;right:-30px;width:90px;height:90px;'
        f'background:radial-gradient(circle,{color}14 0%,transparent 70%);"></div>'
        f'<div style="font-size:28px;margin-bottom:6px;filter:grayscale(0.3);">🔒</div>'
        f'<div style="color:{color};font-size:9px;font-weight:800;letter-spacing:1.5px;text-transform:uppercase;margin-bottom:3px;">{badge_text}</div>'
        f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:14px;font-weight:700;color:#888;margin-bottom:4px;">{model_name}</div>'
        f'<div style="font-size:12px;color:#554488;margin-bottom:14px;">{credit_cost} Kredit szükséges</div></div>',
        unsafe_allow_html=True)
    
    btn_key = f"btn_{model_name.replace(' ','_')}_{fid}"
    err_key = f"err_{unlock_key}"

    # A callback függvény, ami a kattintás pillanatában lefut (rerun nélkül!)
    def unlock_action():
        if prof.get("credits", 0) >= credit_cost:
            prof["credits"] -= credit_cost
            st.session_state[unlock_key] = True
            save_profile_func(prof)
        else:
            st.session_state[err_key] = True

    # Gomb a callbackkel
    st.button(f"🔓 Feloldás – {credit_cost} kr", key=btn_key, use_container_width=True, on_click=unlock_action)

    # Hibaüzenet megjelenítése, ha nincs elég kredit
    if st.session_state.get(err_key):
        st.error(f"Nincs elég kredited! ({prof.get('credits', 0)}/{credit_cost})")
        st.session_state[err_key] = False  # Reseteljük a hibát, hogy ne maradjon ott örökre


# ── Tippelési meccs kártya (fő) ──

def render_tipping_match_card(fx, res, comp_pick, is_tipped, form_key, on_submit,
                               prof, save_profile_func, predictor=None, algo="Poisson (Matematikai)") -> None:
    """
    Teljes tippelési egység egy meccshez:
    fejléc (logók, VS, dátum) → modell kártyák 4 oszlopban → tippelési form.
    Poisson ingyenes; Logisztikus/XGBoost/Hibrid kreditért oldható fel.
    """
    home, away = fx["home"], fx["away"]
    h_b64 = logo_b64(home)
    a_b64 = logo_b64(away)
    h_img_big = (f'<img src="data:image/png;base64,{h_b64}" style="width:64px;height:64px;object-fit:contain;">'
                 if h_b64 else "⚽")
    a_img_big = (f'<img src="data:image/png;base64,{a_b64}" style="width:64px;height:64px;object-fit:contain;">'
                 if a_b64 else "⚽")
    match_dt     = f"{fx['date']} {fx.get('time','') or '--:--'}"
    tipped_badge = (
        '<span style="background:rgba(46,204,113,0.2);border:1px solid rgba(46,204,113,0.4);'
        'color:#2ecc71;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;letter-spacing:0.5px;"> ✅  Tippelve</span>'
        if is_tipped else
        '<span style="background:rgba(108,63,197,0.2);border:1px solid rgba(108,63,197,0.4);'
        'color:#9b59f5;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;"> 🎯  Tippelj!</span>'
    )

    # ── Fejléc kártya ──
    st.markdown(f"""
    <div style="background:linear-gradient(160deg,#1a1035 0%,#110c28 100%);
                border:1px solid rgba(108,63,197,0.35);border-radius:20px;
                padding:22px 24px 20px;margin-bottom:20px;box-shadow:0 4px 24px rgba(0,0,0,0.4);">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;">
            <span style="font-size:12px;color:#7766aa;letter-spacing:1px;background:rgba(108,63,197,0.12);
                         border:1px solid rgba(108,63,197,0.25);border-radius:8px;padding:4px 10px;"> 📅  {match_dt}</span>
            {tipped_badge}
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;gap:16px;">
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;justify-content:center;
                             background:rgba(255,255,255,0.04);border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {h_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:16px;color:#fff;line-height:1.2;">{home}</span>
            </div>
            <div style="display:flex;flex-direction:column;align-items:center;gap:6px;flex-shrink:0;">
                <div style="background:rgba(108,63,197,0.25);border:1px solid rgba(108,63,197,0.4);
                            border-radius:10px;padding:6px 16px;font-weight:700;color:#9b59f5;font-size:14px;">VS</div>
            </div>
            <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;justify-content:center;
                             background:rgba(255,255,255,0.04);border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {a_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:16px;color:#fff;line-height:1.2;">{away}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    fid = fx.get("id", f"{fx['date']}_{home}_{away}")

    # ── Modell kártyák ──
    if not is_tipped and res:
        st.markdown('<div class="section-title">🧠 Prediktív Modellek (Súgó)</div>', unsafe_allow_html=True)
        st.markdown(
            f"<div style='text-align:right;font-size:12px;color:#9988bb;margin-bottom:12px;'>"
            f"Jelenlegi egyenleged: <b style='color:#00b894;'>{prof.get('credits',0)} Kredit</b></div>",
            unsafe_allow_html=True)

        log_key = f"unlocked_log_{fid}"
        xgb_key = f"unlocked_xgb_{fid}"
        hyb_key = f"unlocked_hyb_{fid}"

        def _get_pred(algo_name: str, fallback=None) -> dict | None:
            if predictor:
                try:
                    return predictor.get_prediction(home, away, algorithm=algo_name,
                                                    prediction_date=fx["date"], mode="avg_goals")
                except Exception: pass
            return fallback or res

        def _extract(p):
            if not p: return 0.0, 0.0, 0.0, "", 0.0
            ext = p.get("extended", {})
            scores = ext.get("top_scores", [])
            return (p.get("home_win_prob",0), p.get("draw_prob",0), p.get("away_win_prob",0),
                    scores[0]["score"] if scores else "", float(ext.get("btts_yes",0)))

        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            hw, dw, aw, top, btts = _extract(_get_pred("Poisson (Matematikai)", res))
            _render_model_card_unlocked("Poisson", "📐", "#00b894", "✓ Ingyenes", hw, dw, aw, "", 0)
        with c2:
            if st.session_state.get(log_key):
                hw, dw, aw, top, btts = _extract(_get_pred("Logisztikus Regresszió"))
                _render_model_card_unlocked("Logisztikus", "📊", "#74b9ff", "✓ Feloldva", hw, dw, aw, "", 0)
            else:
                _render_model_card_locked(fid, "Logisztikus", "📊", "#74b9ff", "5 Kredit", 5, log_key, prof, save_profile_func)
        with c3:
            if st.session_state.get(xgb_key):
                hw, dw, aw, top, btts = _extract(_get_pred("XGBoost"))
                _render_model_card_unlocked("XGBoost", "🌲", "#fdcb6e", "✓ Feloldva", hw, dw, aw, "", 0)
            else:
                _render_model_card_locked(fid, "XGBoost", "🌲", "#fdcb6e", "10 Kredit", 10, xgb_key, prof, save_profile_func)
        with c4:
            if st.session_state.get(hyb_key):
                hw, dw, aw, top, btts = _extract(_get_pred("Hibrid (Profi)"))
                _render_model_card_unlocked("Hibrid AI", "🤖", "#a29bfe", "✓ Feloldva", hw, dw, aw, top, btts)
            else:
                _render_model_card_locked(fid, "Hibrid AI", "🤖", "#a29bfe", "15 Kredit", 15, hyb_key, prof, save_profile_func)
        st.markdown("<br>", unsafe_allow_html=True)

    # ── Ha már tippelt ──
    if is_tipped:
        st.markdown("""
        <div style="background:linear-gradient(160deg,rgba(46,204,113,0.08),rgba(39,174,96,0.04));
                    border:1px solid rgba(46,204,113,0.35);border-left:4px solid #2ecc71;
                    border-radius:16px;padding:18px 22px;display:flex;align-items:center;gap:14px;margin-bottom:16px;">
            <div style="font-size:28px;">✅</div>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:15px;font-weight:700;color:#2ecc71;margin-bottom:2px;">Tipp rögzítve!</div>
                <div style="font-size:12px;color:#7dcea0;">Erre a meccsre már leadtál tippet. A részleteket a <b>Profil & Napló</b> fülön találod.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Tippelési form ──
    home_short = home[:14] + "…" if len(home) > 14 else home
    away_short = away[:14] + "…" if len(away) > 14 else away
    # inject_css() már előre kiszámolta és session state-be mentette
    form_bg = st.session_state.get(
        "_form_bg_css",
        "linear-gradient(160deg,#16102e 0%,#0e0922 100%)"
    )
    st.markdown(f"""
    <style>
    [data-testid="stForm"] {{
        background: {form_bg} !important; border: 1px solid rgba(108,63,197,0.45) !important;
        border-radius: 20px !important; padding: 0 !important;
        box-shadow: 0 8px 40px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.04) !important; overflow: hidden !important;
    }}
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button {{
        background: linear-gradient(135deg,#6c3fc5 0%,#9b59f5 60%,#b07cff 100%) !important;
        border: none !important; border-radius: 12px !important;
        font-size: 16px !important; font-weight: 800 !important;
        letter-spacing: 0.5px !important; padding: 14px 0 !important;
        box-shadow: 0 4px 20px rgba(108,63,197,0.5) !important;
    }}
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button:hover {{
        transform: translateY(-2px) !important; box-shadow: 0 8px 30px rgba(108,63,197,0.7) !important;
    }}
    [data-testid="stForm"] input[type="number"] {{
        background: rgba(255,255,255,0.08) !important; border: 1px solid rgba(108,63,197,0.4) !important;
        border-radius: 10px !important; color: #fff !important;
        font-family: 'Space Grotesk', sans-serif !important; font-size: 22px !important;
        font-weight: 700 !important; text-align: center !important;
    }}
    </style>
    """, unsafe_allow_html=True)

    with st.form(form_key, border=False):
        st.markdown('<div style="padding:24px 24px 12px;">', unsafe_allow_html=True)
        st.markdown(
            '<div style="display:flex;align-items:center;justify-content:center;gap:8px;margin-bottom:20px;">'
            '<div style="width:4px;height:18px;background:linear-gradient(180deg,#00cec9,#6c3fc5);border-radius:2px;"></div>'
            '<span style="font-size:14px;color:#c8b8ff;text-transform:uppercase;letter-spacing:1.5px;font-weight:800;">Mi lesz a pontos végeredmény?</span>'
            '</div>', unsafe_allow_html=True)

        _, col_score, _ = st.columns([1, 1.5, 1])
        with col_score:
            s1, s_sep, s2 = st.columns([4, 1, 4])
            with s1:
                st.markdown(f'<div style="font-size:13px;color:#9988bb;text-align:center;margin-bottom:8px;'
                            f'font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{home_short}</div>',
                            unsafe_allow_html=True)
                home_goals = st.number_input("Hazai", min_value=0, max_value=20, value=0, step=1,
                                             key=f"hg_{form_key}", label_visibility="collapsed")
            with s_sep:
                st.markdown('<div style="text-align:center;color:#6c3fc5;font-size:26px;font-weight:800;margin-top:22px;">:</div>',
                            unsafe_allow_html=True)
            with s2:
                st.markdown(f'<div style="font-size:13px;color:#9988bb;text-align:center;margin-bottom:8px;'
                            f'font-weight:700;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{away_short}</div>',
                            unsafe_allow_html=True)
                away_goals = st.number_input("Vendég", min_value=0, max_value=20, value=0, step=1,
                                             key=f"ag_{form_key}", label_visibility="collapsed")

        st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('<div style="padding:0 24px 24px;margin-top:16px;">', unsafe_allow_html=True)

        # Ez a callback függvény fut le a gombnyomás pillanatában (újratöltés előtt!)
        def handle_submit():
            hg = int(st.session_state[f"hg_{form_key}"])
            ag = int(st.session_state[f"ag_{form_key}"])
            auto_outcome = "Hazai győzelem" if hg > ag else ("Vendég győzelem" if ag > hg else "Döntetlen")
            auto_btts    = "Igen" if (hg > 0 and ag > 0) else "Nem"
            on_submit(auto_outcome, f"{hg}-{ag}", auto_btts)

        # Rárakjuk az on_click-et a gombra, az if submitted: blokk pedig teljesen eltűnik
        st.form_submit_button("🎯  Tipp rögzítése", use_container_width=True, on_click=handle_submit)
        st.markdown('</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# Kiszervezett UI segédfüggvények (app.py-ból áthelyezve)
# ══════════════════════════════════════════════════════════════════════════════

def render_tipped_badge(is_tipped: bool, small: bool = False) -> str:
    """Tippelt / Tippelj! badge HTML. small=True → kisebb, szögletes (Tab 4 stílus)."""
    if small:
        cls_yes = "badge-tipped-sm"
        cls_no  = "badge-tip-prompt-sm"
    else:
        cls_yes = "badge-tipped"
        cls_no  = "badge-tip-prompt"
    if is_tipped:
        return f'<span class="{cls_yes}">✅ Tippelve</span>'
    return f'<span class="{cls_no}">🎯 Tippelj!</span>'


def render_round_info(round_num: int, match_count: int) -> None:
    """Forduló és meccsszám info sor (Tab 2 fejléc)."""
    st.markdown(
        f'<div class="round-info">⚽ {round_num}. forduló · {match_count} mérkőzés</div>',
        unsafe_allow_html=True)


def render_filter_label(text: str) -> None:
    """Szűrő felirat a Tab 4 filterek fölé."""
    st.markdown(f'<p class="filter-label">{text}</p>', unsafe_allow_html=True)


def render_fixture_summary(total: int, tipped: int) -> None:
    """Összesítő sor a Tab 4 szűrők mellé (meccsszám + tippelt darabszám)."""
    st.markdown(
        f'<div class="fixture-summary">'
        f'⚽ <b style="color:#c8b8ff;">{total}</b> mérkőzés összesen'
        f' &nbsp;·&nbsp; ✅ <b style="color:#2ecc71;">{tipped}</b> tippelve</div>',
        unsafe_allow_html=True)


def render_credit_box(credits: int) -> None:
    """Kredit egyenleg panel (Tab 6 tetején)."""
    st.markdown(
        f'<div class="credit-box">'
        f'<span style="font-size:22px;">💰</span>'
        f'<div>'
        f'<div class="credit-box-label">Kredit egyenleg</div>'
        f'<div class="credit-box-value">{credits} Kredit</div>'
        f'</div>'
        f'<div class="credit-box-rules">'
        f'Helyes kimenetel: <b style="color:#c8b8ff;">+3</b> &nbsp;·&nbsp; '
        f'BTTS bónusz: <b style="color:#c8b8ff;">+1</b> &nbsp;·&nbsp; '
        f'Pontos végeredmény: <b style="color:#c8b8ff;">+5 (kimenetel+2)</b>'
        f'</div></div>',
        unsafe_allow_html=True)


def render_form_pills(results: list[str]) -> str:
    """GY/D/V forma pirulák HTML stringje. results: ['W','D','L',...] lista."""
    colors = {"W": "#2ecc71", "D": "#f39c12", "L": "#e74c3c"}
    labels = {"W": "GY",      "D": "D",       "L": "V"}
    pills  = "".join(
        f'<span style="background:{colors[r]};color:#fff;border-radius:6px;'
        f'padding:3px 8px;font-size:12px;font-weight:700;margin-right:4px;">{labels[r]}</span>'
        for r in reversed(results)
    )
    return f'<div style="display:flex;flex-wrap:wrap;gap:2px;margin-top:6px;">{pills}</div>'


def render_form_box(team: str, form_results: list[str], xg_for: float, xg_ag: float) -> None:
    """Forma doboz: utolsó meccsek forma-pilulái + xG statisztika (Tab 3)."""
    pills_html = render_form_pills(form_results) if form_results else "<span style='color:#554488;'>Nincs adat</span>"
    st.markdown(
        f'<div class="form-box">'
        f'<div class="form-box-label">'
        f'Utolsó {len(form_results)} meccs formája &nbsp;·&nbsp;'
        f' xG/meccs: <b style="color:#9b59f5;">{xg_for}</b> &nbsp;·&nbsp;'
        f' xGA/meccs: <b style="color:#e74c3c;">{xg_ag}</b>'
        f'</div>'
        f'{pills_html}'
        f'</div>',
        unsafe_allow_html=True)


def render_h2h_row(date: str, home_team: str, away_team: str,
                   home_goals: int, away_goals: int, result_color: str, result_label: str) -> None:
    """Egymás elleni előzmény sor (Tab 3)."""
    st.markdown(
        f'<div class="h2h-row">'
        f'<span style="color:#7766aa;min-width:100px;">{date}</span>'
        f'<span style="color:#fff;font-weight:600;flex:1;text-align:right;">{home_team}</span>'
        f'<span style="font-family:\'Space Grotesk\',sans-serif;font-weight:700;color:#fff;'
        f'margin:0 16px;font-size:16px;">{home_goals} – {away_goals}</span>'
        f'<span style="color:#fff;font-weight:600;flex:1;">{away_team}</span>'
        f'</div>',
        unsafe_allow_html=True)


def _history_chip(label: str, correct: bool, pending: bool) -> str:
    """Tipp eredmény chip (zöld/piros/lila)."""
    if pending:   c, bg, bc = "#9988bb", "rgba(108,63,197,0.1)",  "rgba(108,63,197,0.25)"
    elif correct: c, bg, bc = "#2ecc71", "rgba(46,204,113,0.12)", "rgba(46,204,113,0.3)"
    else:         c, bg, bc = "#e74c3c", "rgba(231,76,60,0.1)",   "rgba(231,76,60,0.25)"
    return (f'<span class="history-chip" style="background:{bg};border:1px solid {bc};color:{c};">'
            f'{label}</span>')


def render_history_entry(h: dict, na_safe_fn) -> None:
    """
    Egyetlen tippelői napló kártya renderelése (Tab 6).
    na_safe_fn: az app.py _na_safe() függvénye (importált helper).
    """
    status   = na_safe_fn(h.get("status"),      "⏳ Függőben")
    xp       = na_safe_fn(h.get("xp"),          "")
    match    = na_safe_fn(h.get("match"),        "")
    date     = na_safe_fn(h.get("date"),         "")
    user_t   = na_safe_fn(h.get("user_tip"),     "")
    comp_t   = na_safe_fn(h.get("computer_tip"), "")
    score    = na_safe_fn(h.get("score_tip"),    "") or "—"
    btts     = na_safe_fn(h.get("btts_tip"),     "") or "—"
    real     = na_safe_fn(h.get("real_result"),  "Még nincs lejátszva")
    try:    cr_earned = int(h.get("credits_earned") or 0)
    except (TypeError, ValueError): cr_earned = 0

    is_win    = "✅" in status
    is_loss   = "❌" in status
    is_pend   = "⏳" in status
    beat_comp = "Gépet vert" in status

    if is_win:
        bc, ac, bg = "rgba(46,204,113,0.5)",  "#2ecc71", "rgba(46,204,113,0.05)"
        sl, sbg, sbc, rc = "✅ Nyertes", "rgba(46,204,113,0.15)", "rgba(46,204,113,0.35)", "#2ecc71"
    elif is_loss:
        bc, ac, bg = "rgba(231,76,60,0.45)", "#e74c3c", "rgba(231,76,60,0.04)"
        sl, sbg, sbc, rc = "❌ Vesztes", "rgba(231,76,60,0.12)", "rgba(231,76,60,0.3)", "#e74c3c"
    else:
        bc, ac, bg = "rgba(108,63,197,0.35)", "#9b59f5", "rgba(108,63,197,0.04)"
        sl, sbg, sbc, rc = "⏳ Függőben", "rgba(108,63,197,0.15)", "rgba(108,63,197,0.35)", "#fff"

    beat_badge   = (f'<span class="history-badge" style="background:rgba(243,156,18,0.2);'
                    f'border:1px solid rgba(243,156,18,0.4);color:#f39c12;">🏆 Gépet vert!</span>'
                    if beat_comp else "")
    xp_badge     = (f'<span class="history-badge" style="background:rgba(155,89,245,0.2);'
                    f'border:1px solid rgba(155,89,245,0.4);color:#9b59f5;">⚡ {xp}</span>'
                    if xp else "")
    credit_badge = (f'<span class="history-badge" style="background:rgba(0,184,148,0.18);'
                    f'border:1px solid rgba(0,184,148,0.4);color:#00b894;">💰 +{cr_earned} kr</span>'
                    if cr_earned else "")

    notes_html = ""
    for note in ["🎯 Pontos eredmény!", "🤝 BTTS eltalálva!"]:
        if note in status:
            notes_html += (f'<span class="history-badge" style="background:rgba(0,206,201,0.15);'
                           f'border:1px solid rgba(0,206,201,0.35);color:#00cec9;">{note}</span>')

    user_chip   = _history_chip(user_t, is_win, is_pend)
    comp_chip   = _history_chip(comp_t, (real == comp_t and not is_pend), is_pend)
    status_span = (f'<span class="history-badge" style="background:{sbg};border:1px solid {sbc};color:{ac};">'
                   f'{sl}</span>')

    st.markdown(
        f'<div class="history-entry" style="background:linear-gradient(160deg,{bg},{bg});'
        f'border:1px solid {bc};border-left-color:{ac};">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;'
        f'flex-wrap:wrap;gap:8px;margin-bottom:12px;">'
        f'<div><span style="font-family:\'Space Grotesk\',sans-serif;font-size:15px;font-weight:700;color:#fff;">{match}</span>'
        f'<span style="font-size:11px;color:#7766aa;margin-left:10px;">📅 {date}</span></div>'
        f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
        f'{status_span}{beat_badge}{notes_html}{xp_badge}{credit_badge}</div></div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:20px;font-size:13px;">'
        f'<div><div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Tipped</div>{user_chip}</div>'
        f'<div><div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Gép tippje</div>{comp_chip}</div>'
        f'<div><div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Eredmény tipp</div>'
        f'<span style="color:#c8b8ff;font-weight:700;">{score}</span></div>'
        f'<div><div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">BTTS</div>'
        f'<span style="color:#c8b8ff;font-weight:700;">{btts}</span></div>'
        f'<div><div style="font-size:10px;color:#554488;text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">Valós eredmény</div>'
        f'<span style="color:{rc};font-weight:700;">{real}</span></div>'
        f'</div></div>',
        unsafe_allow_html=True)
    
    
def pts_badge(pts: int, result: dict | None = None, btts_tip: str = "") -> str:
    """
    Pont-badge HTML – inline styles, competition és history nézetekhez egyaránt.
 
    Prioritás: exact_score > kimenetel (≥3 pt) > BTTS (≥1 pt) > 0 pont.
    GK bónusz badge szándékosan eltávolítva (gk_bonus flag mindig False).
 
    Args:
        pts:      Megszerzett pontok száma (0–5).
        result:   calculate_points() által visszaadott dict (opcionális).
                  Ha megvan, az exact_score flag alapján dönt, nem pontszám-küszöb alapján.
        btts_tip: A BTTS tipp értéke ("Igen" / "Nem"), csak BTTS-badge esetén jelenik meg.
 
    Returns:
        HTML string (inline <div> badge).
    """
    base = (
        "display:inline-block;border-radius:12px;padding:3px 10px;"
        "font-size:11px;font-weight:700;margin-top:2px;"
    )
    if result and result.get("exact_score"):
        return (
            f'<div style="{base}background:rgba(253,203,110,0.2);color:#fdcb6e;'
            f'border:1px solid rgba(253,203,110,0.4);">⭐ +{pts} (Pontos végeredmény!)</div>'
        )
    if pts >= 3:
        return (
            f'<div style="{base}background:rgba(46,204,113,0.2);color:#2ecc71;'
            f'border:1px solid rgba(46,204,113,0.4);">✅ +{pts} (Kimenetel)</div>'
        )
    if pts >= 1:
        btts_label = "BTTS: Nem" if btts_tip == "Nem" else "BTTS: Igen"
        return (
            f'<div style="{base}background:rgba(116,185,255,0.15);color:#74b9ff;'
            f'border:1px solid rgba(116,185,255,0.35);">🔵 +{pts} ({btts_label})</div>'
        )
    return (
        f'<div style="{base}background:rgba(231,76,60,0.1);color:#e74c3c;'
        f'border:1px solid rgba(231,76,60,0.2);">✗ 0 Pont</div>'
    )