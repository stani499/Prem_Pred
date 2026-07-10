"""
ui_components.py
Minden újrafelhasználható HTML/Plotly segédfüggvény egy helyen.
"""
import os
import base64
import datetime
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ─── Csapatlogó adatok ───────────────────────────────────
LOGO_FOLDER = "kepek/csapatkepek/64x64"
TEAM_LOGO_FILES = {
    'Arsenal': 'arsenal.football-logos.cc.png',
    'Aston Villa': 'aston-villa.football-logos.cc.png',
    'Bournemouth': 'bournemouth.football-logos.cc.png',
    'Brentford': 'brentford.football-logos.cc.png',
    'Brighton': 'brighton.football-logos.cc.png',
    'Burnley': 'burnley.football-logos.cc.png',
    'Chelsea': 'chelsea.football-logos.cc.png',
    'Crystal Palace': 'crystal-palace.football-logos.cc.png',
    'Everton': 'everton.football-logos.cc.png',
    'Fulham': 'fulham.football-logos.cc.png',
    'Ipswich': 'ipswich.football-logos.cc.png',
    'Leeds': 'leeds-united.football-logos.cc.png',
    'Leicester': 'leicester-city.football-logos.cc.png',
    'Liverpool': 'liverpool.football-logos.cc.png',
    'Luton': 'luton-town.football-logos.cc.png',
    'Man City': 'manchester-city.football-logos.cc.png',
    'Man Utd': 'manchester-united.football-logos.cc.png',
    'Man United': 'manchester-united.football-logos.cc.png',
    'Newcastle': 'newcastle.football-logos.cc.png',
    'Norwich': 'norwich-city.football-logos.cc.png',
    "Nott'm Forest": 'nottingham-forest.football-logos.cc.png',
    'Sheffield United': 'sheffield-united.football-logos.cc.png',
    'Southampton': 'southampton.football-logos.cc.png',
    'Sunderland': 'sunderland.football-logos.cc.png',
    'Spurs': 'tottenham.football-logos.cc.png',
    'Tottenham': 'tottenham.football-logos.cc.png',
    'Watford': 'watford.football-logos.cc.png',
    'West Brom': 'west-bromwich-albion.football-logos.cc.png',
    'West Ham': 'west-ham.football-logos.cc.png',
    'Wolves': 'wolves.football-logos.cc.png',
    'Blackburn': 'blackburn-rovers.football-logos.cc.png',
    'Coventry': 'coventry-city.football-logos.cc.png',
    'Middlesbrough': 'middlesbrough.football-logos.cc.png',
    'Hull': 'hull-city.football-logos.cc.png'
}
HU_DAYS = {
    'Monday': 'Hétfő', 'Tuesday': 'Kedd', 'Wednesday': 'Szerda',
    'Thursday': 'Csütörtök', 'Friday': 'Péntek',
    'Saturday': 'Szombat', 'Sunday': 'Vasárnap'
}

def file_to_b64(path: str) -> str:
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception:
        return ""

def logo_b64(team: str) -> str:
    fname = TEAM_LOGO_FILES.get(team, "")
    return file_to_b64(os.path.join(LOGO_FOLDER, fname)) if fname else ""

def logo_img_tag(team: str, size: int = 40) -> str:
    b = logo_b64(team)
    return (f'<img src="data:image/png;base64,{b}" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;vertical-align:middle;">'
            if b else "⚽")
    
def get_rank_info(level: int) -> tuple[str, str, str]:
    """
    Visszaadja a szinthez tartozó rang nevét, egy emojit, és egy CSS színkódot.
    A rangok 10 szintenként váltanak.
    """
    # Kiszámoljuk a "tier"-t (sávot). 
    # Pl. level 4 // 10 = 0 (1. sáv)
    # Pl. level 15 // 10 = 1 (2. sáv)
    # Pl. level 32 // 10 = 3 (4. sáv)
    tier = level // 10
    
    ranks = {
        0: ("Újonc", "🌱", "#2ecc71"),                  # Szint 0-9
        1: ("Amatőr Tippelő", "🎟️", "#2ecc71"),         # Szint 10-19
        2: ("Videóelemző", "📼", "#3498db"),            # Szint 20-29
        3: ("xG Vadász", "🎯", "#9b59f5"),              # Szint 30-39
        4: ("Adatbúvár", "📊", "#f1c40f"),              # Szint 40-49
        5: ("Elemző Tanonc", "📈", "#e67e22"),          # Szint 50-59
        6: ("Taktikai Elemző", "🧠", "#e74c3c"),         # Szint 60-69
        7: ("Bukméker Rémülete", "💸", "#fd79a8"),      # Szint 70-79
        8: ("Prediktív Látnok", "🤖", "#00cec9"),       # Szint 80-89
        9: ("Predikciós Mester", "🔮", "linear-gradient(135deg, #f1c40f, #e67e22)"), # Szint 90-99
    }
    
    # Ha valaki eléri a 100-as szintet (tier 10 vagy afölött)
    if tier >= 10:
        return ("A Futball Istene", "👑", "linear-gradient(135deg, #ff9f43, #ff6b6b)")
    
    return ranks.get(tier, ("Fotelkommentátor", "🛋️", "#95a5a6"))
    
    # Ha a szint 10 vagy afölötti, akkor megkapja a max rangot
    if level >= 10:
        return ("Látnok", "👁️", "linear-gradient(135deg, #f1c40f, #e67e22)")
    
    return ranks.get(level, ("Újonc", "🌱", "#2ecc71"))

def inject_css(bg_path: str = "kepek/gyep.jpg"):
    bg = file_to_b64(bg_path)
    bg_style = (
        f'background: linear-gradient(rgba(8,6,18,0.88), rgba(8,6,18,0.95)),'
        f' url("data:image/jpg;base64,{bg}"); background-size:cover; background-attachment:fixed;'
        if bg else "background: #08060f;"
    )
    css_file = file_to_b64("view/style.css")
    if css_file:
        import base64 as _b64
        raw_css = _b64.b64decode(css_file).decode()
    else:
        raw_css = ""
    st.markdown(
        f'<style>.stApp {{{bg_style} color:#e8e4f0; font-family:"Inter",sans-serif;}}'
        f'{raw_css}</style>',
        unsafe_allow_html=True
    )

def render_header(logo_path: str = "kepek/logo2.png"):
    b = file_to_b64(logo_path)
    img = (f'<img src="data:image/png;base64,{b}" style="width:196px;height:96px;object-fit:contain;">'
           if b else '<span style="font-size:72px;">⚽</span>')
    st.markdown(f"""
        <div class="pl-header">
            {img}
            <div class="pl-header-text">
                <h1>Premier League</h1>
                <p>Adatvezérelt Predikciós Rendszer</p>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_sidebar_profile(prof: dict):
    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    
    # Dinamikus XP limit kiszámítása
    req_xp = 1000 + ((prof['user_level'] - 1) // 10) * 200
    xp_pct = min(100, int(prof["user_xp"] / req_xp * 100))
    
    # Rang lekérése a jelenlegi szint alapján
    rank_name, rank_icon, rank_color = get_rank_info(prof['user_level'])
    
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
                <div style="background:linear-gradient(90deg,#6c3fc5,#9b59f5);border-radius:4px;
                            height:6px;width:{xp_pct}%;"></div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
def render_profile_card(prof: dict):
    # Dinamikus XP limit kiszámítása
    req_xp = 1000 + ((prof['user_level'] - 1) // 10) * 200
    xp_pct = min(100, int(prof["user_xp"] / req_xp * 100))
    
    # Rang lekérése
    rank_name, rank_icon, rank_color = get_rank_info(prof['user_level'])
    
    # Ha a szín nem gradiens, akkor solid hátteret adunk
    bg_style = f"background: {rank_color};" if "gradient" not in rank_color else f"background: {rank_color};"
    
    st.markdown(f"""
        <div class="profile-card">
            <div class="profile-avatar">👤</div>
            <div class="profile-name">{prof['username']}</div>
            <div>
                <span class="badge-analyst" style="{bg_style} color:#fff; border: 1px solid rgba(255,255,255,0.2);">
                    {rank_icon} {rank_name}
                </span>
            </div>
            <div class="level-label">Jelenlegi szint</div>
            <div class="level-value">{prof['user_level']}</div>
            <div class="xp-bar-bg"><div class="xp-bar-fill" style="width:{xp_pct}%;"></div></div>
            <div class="xp-text">📈 {prof['user_xp']} / {req_xp} XP</div>
        </div>
    """, unsafe_allow_html=True)

def render_stat_cards(prof: dict):
    win_rate = int(prof["correct_tips"] / prof["total_tips"] * 100) if prof["total_tips"] > 0 else 0
    cards = [
        ("Találati arány", f"{win_rate}%", "#00cec9", f"Összes tipp: {prof['total_tips']}"),
        ("Helyes tippek", prof['correct_tips'], "#2ecc71", "sikeres predikció"),
        (f"Rekord széria", f"{prof['max_streak']} 🔥", "#e17055", f"Aktuális: {prof['current_streak']}"),
        ("Gép legyőzve", f"{prof.get('beat_computer', 0)} 🤖", "#9b59f5", "olyankor, ha a gép tévedett"),
    ]
    cols = st.columns(4)
    for col, (label, value, color, sub) in zip(cols, cards):
        with col:
            st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">{label}</div>
                    <div class="stat-value" style="color:{color};">{value}</div>
                    <div class="stat-sub">{sub}</div>
                </div>
            """, unsafe_allow_html=True)

def render_match_card(lp: dict):
    h_img = logo_img_tag(lp['home'], 64)
    a_img = logo_img_tag(lp['away'], 64)
    st.markdown(f"""
        <div class="match-card">
            <div style="text-align:center;font-size:11px;color:#7766aa;
                        text-transform:uppercase;letter-spacing:2px;margin-bottom:20px;">
                {lp['algo']} · {lp['date']}
            </div>
            <div class="match-vs-row" style="gap:16px;">
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;justify-content:center;
                                background:rgba(255,255,255,0.04);border-radius:50%;
                                border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {h_img}
                    </div>
                    <span class="team-name-big">{lp['home']}</span>
                </div>
                <div class="vs-badge" style="flex:0;align-self:center;">VS</div>
                <div style="flex:1;display:flex;flex-direction:column;align-items:center;gap:10px;text-align:center;">
                    <div style="width:76px;height:76px;display:flex;align-items:center;justify-content:center;
                                background:rgba(255,255,255,0.04);border-radius:50%;
                                border:1px solid rgba(108,63,197,0.2);padding:6px;">
                        {a_img}
                    </div>
                    <span class="team-name-big">{lp['away']}</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

def render_extended_markets(res: dict):
    ext = res.get('extended')
    if not ext:
        return
    st.markdown('<div class="section-title">📐 Kiterjesztett piacok</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        pills = "".join(
            f'<span class="score-pill">{s["score"]}<span>{s["prob"]}%</span></span>'
            for s in ext["top_scores"]
        )
        st.markdown(f'<div class="market-card"><div class="market-title">🎯 Legvalószínűbb eredmények</div>{pills}</div>',
                    unsafe_allow_html=True)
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
            f'<div class="market-row"><span>{line} gól felett / alatt</span>'
            f'<b>{v["over"]}% / {v["under"]}%</b></div>'
            for line, v in ext["over_under"].items()
        )
        st.markdown(f'<div class="market-card"><div class="market-title">⚽ Over / Under</div>{rows}</div>',
                    unsafe_allow_html=True)

def render_fixture_row(fx: dict):
    home, away = fx['home'], fx['away']
    h_img = logo_img_tag(home, 32)
    a_img = logo_img_tag(away, 32)
    if fx['is_result']:
        score_html = f'<div class="fixture-score">{fx["home_goals"]} – {fx["away_goals"]}</div>'
        badge = '<span class="fixture-badge-played">✓ Lejátszott</span>'
    else:
        t = fx.get('time') or '--:--'
        score_html = f'<div class="fixture-score fixture-score-dash">{t}</div>'
        badge = '<span class="fixture-badge-upcoming">Közelgő</span>'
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

def render_fixtures_grouped(fixtures: list):
    grouped: dict = {}
    for fx in fixtures:
        grouped.setdefault(fx['date'], []).append(fx)
    for date_str in sorted(grouped):
        day_fx = grouped[date_str]
        try:
            d = datetime.datetime.strptime(date_str, '%Y-%m-%d')
            hu_day = HU_DAYS.get(d.strftime('%A'), d.strftime('%A'))
            rnd = day_fx[0].get('round', '')
            label = f"{hu_day}, {d.strftime('%Y. %m. %d.')}" + (f" · {rnd}. forduló" if rnd else "")
        except Exception:
            label = date_str
        st.markdown(f'<div class="fixture-day-label">📆 {label}</div>', unsafe_allow_html=True)
        for fx in day_fx:
            render_fixture_row(fx)

def render_standings_table(df):
    table_html = df.to_html(index=False, border=0)
    st.markdown(f"""
    <div class="standings-wrap">
        <div class="standings-bg"></div>
        <div class="standings-overlay"></div>
        <div class="standings-content">
            <style>
                .standings-content table {{width:100%;border-collapse:collapse;color:white;}}
                .standings-content th {{text-align:left;padding:10px 12px;background:rgba(255,255,255,0.04);
                    border-bottom:1px solid rgba(255,255,255,0.12);text-transform:uppercase;
                    font-size:10px;letter-spacing:1.5px;color:#9988bb;}}
                .standings-content th:first-child,
                .standings-content td:first-child {{width:42px;text-align:center;padding-left:8px;padding-right:4px;}}
                .standings-content td {{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,0.04);font-size:14px;}}
                .standings-content tr:hover td {{background:rgba(108,63,197,0.12);}}
                .standings-content tr td:first-child {{border-left:4px solid transparent;}}
                .standings-content tr:nth-child(-n+5) td:first-child {{border-left-color:#00bcd4;}}
                .standings-content tr:nth-child(6) td:first-child,
                .standings-content tr:nth-child(7) td:first-child {{border-left-color:#ff9800;}}
                .standings-content tr:nth-child(8) td:first-child {{border-left-color:#4caf50;}}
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

def _prob_bar_html(home: str, away: str, hw: float, dw: float, aw: float) -> str:
    return f"""
    <div style="margin:14px 0 6px;">
        <div style="display:flex;border-radius:8px;overflow:hidden;height:32px;font-size:12px;font-weight:700;">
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

def render_tipping_match_card(
    fx: dict,
    res: dict | None,
    comp_pick: str | None,
    is_tipped: bool,
    form_key: str,
    choice_map: dict,
    btts_map: dict,
    on_submit,          
    predictor=None,
    algo: str = "Poisson (Matematikai)",
):
    home, away = fx['home'], fx['away']
    h_b64 = logo_b64(home)
    a_b64 = logo_b64(away)
    
    h_img_big = f'<img src="data:image/png;base64,{h_b64}" style="width:64px;height:64px;object-fit:contain;">' if h_b64 else ' ⚽ '
    a_img_big = f'<img src="data:image/png;base64,{a_b64}" style="width:64px;height:64px;object-fit:contain;">' if a_b64 else ' ⚽ '
    match_dt = f"{fx['date']} {fx.get('time','') or '--:--'}"

    tipped_badge = (
        '<span style="background:rgba(46,204,113,0.2);border:1px solid rgba(46,204,113,0.4);color:#2ecc71;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;letter-spacing:0.5px;"> ✅  Tippelve</span>'
        if is_tipped else
        '<span style="background:rgba(108,63,197,0.2);border:1px solid rgba(108,63,197,0.4);color:#9b59f5;border-radius:20px;padding:2px 10px;font-size:11px;font-weight:700;"> 🎯  Tippelj!</span>'
    )

    card_html = f"""
    <div style="background:linear-gradient(160deg,#1a1035 0%,#110c28 100%);
                border:1px solid rgba(108,63,197,0.35); border-radius:20px;
                padding:22px 24px 20px; margin-bottom:20px;
                box-shadow:0 4px 24px rgba(0,0,0,0.4);">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:18px;">
            <span style="font-size:12px; color:#7766aa; letter-spacing:1px;
                         background:rgba(108,63,197,0.12); border:1px solid rgba(108,63,197,0.25);
                         border-radius:8px; padding:4px 10px;"> 📅  {match_dt}</span>
            {tipped_badge}
        </div>
        <div style="display:flex; align-items:center; justify-content:space-between; gap:16px;">
            <div style="flex:1; display:flex; flex-direction:column; align-items:center;
                        gap:10px; text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;
                             justify-content:center;background:rgba(255,255,255,0.04);
                             border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {h_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif; font-weight:700;
                              font-size:16px; color:#fff; line-height:1.2;">{home}</span>
            </div>
            <div style="display:flex;flex-direction:column;align-items:center;gap:6px;flex-shrink:0;">
                <div style="background:rgba(108,63,197,0.25); border:1px solid rgba(108,63,197,0.4);
                            border-radius:10px; padding:6px 16px; font-weight:700;
                            color:#9b59f5; font-size:14px;">VS</div>
            </div>
            <div style="flex:1; display:flex; flex-direction:column; align-items:center;
                        gap:10px; text-align:center;">
                <div style="width:72px;height:72px;display:flex;align-items:center;
                             justify-content:center;background:rgba(255,255,255,0.04);
                             border-radius:50%;border:1px solid rgba(108,63,197,0.2);padding:6px;">
                    {a_img_big}
                </div>
                <span style="font-family:'Space Grotesk',sans-serif; font-weight:700;
                              font-size:16px; color:#fff; line-height:1.2;">{away}</span>
            </div>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    if res:
        hw, dw, aw = res.get('home_win_prob', 0), res.get('draw_prob', 0), res.get('away_win_prob', 0)
        st.markdown(_prob_bar_html(home, away, hw, dw, aw), unsafe_allow_html=True)
        st.markdown(
            f'<div class="vs-computer-box" style="margin-bottom:12px;">'
            f' 🤖 Modell ({algo}) tippje: <b>{comp_pick}</b> — üsd meg!</div>',
            unsafe_allow_html=True
        )
        ext = res.get('extended')
        if ext:
            with st.expander(" 📐 Kiterjesztett piacok: eredmény / BTTS / Over-Under", expanded=False):
                render_extended_markets(res)
            score_opts = [s["score"] for s in ext["top_scores"]] + ["Egyéb"]
        else:
            score_opts = ["Egyéb"]
    else:
        st.warning(f"⚠️ A {algo} modell nem tudott statisztikát generálni ehhez a meccshez, de a tippedet leadhatod!")
        score_opts = ["Egyéb"]

    if is_tipped:
        st.success(" ✅ Erre a meccsre már leadtál tippet — a részleteket a Profil & Napló fülön látod.")
        st.markdown("<br>", unsafe_allow_html=True)
        return

    # Kártya stílust a [data-testid="stForm"] konténerre húzzuk CSS-sel.
    st.markdown(
        '<style>'
        '[data-testid="stForm"] {'
        '  background: linear-gradient(160deg, #1c1240 0%, #110c28 100%) !important;'
        '  border: 1px solid rgba(108,63,197,0.4) !important;'
        '  border-radius: 18px !important;'
        '  padding: 22px 24px 18px !important;'
        '  box-shadow: 0 6px 28px rgba(0,0,0,0.45) !important;'
        '}'
        '</style>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">'
        '<div style="width:3px;height:20px;background:linear-gradient(180deg,#6c3fc5,#9b59f5);'
        'border-radius:2px;flex-shrink:0;"></div>'
        '<span style="font-family:\'Space Grotesk\',sans-serif;font-size:15px;font-weight:700;'
        'color:#c8b8ff;">🎯 Add le a tippedet</span>'
        '</div>',
        unsafe_allow_html=True
    )

    with st.form(form_key, border=False):
        col_outcome, col_score, col_btts = st.columns([3, 2, 2], gap="large")

        with col_outcome:
            st.markdown(
                '<p style="font-size:10px;color:#7766aa;text-transform:uppercase;'
                'letter-spacing:1.5px;font-weight:700;margin-bottom:2px;">Kimenetel</p>',
                unsafe_allow_html=True)
            uout = st.radio(
                "Kimenetel", list(choice_map.keys()),
                label_visibility="collapsed", key=f"out_{form_key}"
            )

        with col_score:
            st.markdown(
                '<p style="font-size:10px;color:#7766aa;text-transform:uppercase;'
                'letter-spacing:1.5px;font-weight:700;margin-bottom:2px;">Végeredmény</p>',
                unsafe_allow_html=True)
            s1, s_sep, s2 = st.columns([5, 1, 5])
            with s1:
                home_goals = st.number_input(
                    home, min_value=0, max_value=20, value=1, step=1,
                    key=f"hg_{form_key}", label_visibility="visible"
                )
            with s_sep:
                st.markdown(
                    "<div style='text-align:center;padding-top:30px;"
                    "font-size:20px;color:#554488;font-weight:700;'>–</div>",
                    unsafe_allow_html=True)
            with s2:
                away_goals = st.number_input(
                    away, min_value=0, max_value=20, value=0, step=1,
                    key=f"ag_{form_key}", label_visibility="visible"
                )

        with col_btts:
            st.markdown(
                '<p style="font-size:10px;color:#7766aa;text-transform:uppercase;'
                'letter-spacing:1.5px;font-weight:700;margin-bottom:2px;">BTTS</p>',
                unsafe_allow_html=True)
            btip = st.radio(
                "BTTS", list(btts_map.keys()),
                label_visibility="collapsed", key=f"btts_{form_key}"
            )

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button("✅  Tipp rögzítése", use_container_width=True)
        if submitted:
            score_str = f"{int(home_goals)}-{int(away_goals)}"
            on_submit(choice_map[uout], score_str, btts_map[btip])
            
    st.markdown("<br>", unsafe_allow_html=True)