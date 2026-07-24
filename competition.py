"""
competition.py  –  Ember vs. Gép Bajnokság
==========================================
Önálló modul az „Ember vs. Gép" versenyképernyőhöz. Feladatai:
  • CSS-stílusok injektálása a Streamlit-be (inject_competition_css)
  • Pontszám összesítése a tippelési napló alapján (_compute_summary)
  • Scoreboard és statisztikák megjelenítése (_render_scoreboard)
  • Meccs-napló renderelése táblázatos formában (_render_match_history)
  • Pontszámítás egy meccshez (calculate_points)
  • Fő belépési pont: render_competition_tab()

PONTOZÁS:
  Helyes kimenetel (1X2)       → +3 pont
  Helyes gólkülönbség (GK)     → +1 pont (ha kimenetel helyes, de nem pontos végeredmény)
  Pontos végeredmény           → +2 bónusz (összesen 5 pont az alap 3-on felül)
  Helyes BTTS                  → +1 pont
  Max pontszám meccsenként     → 6 pont
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime


# ══════════════════════════════════════════════════════════════
#  CSS
# ══════════════════════════════════════════════════════════════
def inject_competition_css():
    st.markdown("""
    <style>
    .comp-wrapper {
        margin: 0 0 28px 0; padding: 32px;
        background: linear-gradient(135deg, #0d0920 0%, #110c28 100%);
        border: 1px solid rgba(155, 89, 245, 0.35);
        border-radius: 24px; position: relative; overflow: hidden;
    }
    .comp-wrapper::before {
        content: ''; position: absolute; top: -60px; right: -60px;
        width: 300px; height: 300px;
        background: radial-gradient(circle, rgba(108,63,197,0.2) 0%, transparent 70%);
        pointer-events: none;
    }
    .comp-header {
        display: flex; align-items: flex-start; gap: 16px;
        margin-bottom: 0; padding-bottom: 0;
    }
    .comp-title {
        font-family: 'Space Grotesk', sans-serif; font-size: 26px;
        font-weight: 700; color: #fff; margin: 0 0 4px;
    }
    .comp-sub { font-size: 13px; color: #9988bb; line-height: 1.6; }
    .comp-sub b { color: #c8b8ff; }

    /* Scoreboard */
    .score-board { display: flex; gap: 16px; margin-bottom: 8px; }
    .score-card {
        flex: 1; background: rgba(22, 16, 45, 0.85);
        border: 1px solid rgba(108, 63, 197, 0.3);
        border-radius: 18px; padding: 24px 20px; text-align: center;
        position: relative; overflow: hidden; transition: transform 0.2s, border-color 0.2s;
    }
    .score-card:hover { transform: translateY(-3px); border-color: rgba(108,63,197,0.6); }
    .score-card.human { border-top: 4px solid #00b894; }
    .score-card.ai    { border-top: 4px solid #e17055; }
    .score-card.draw  { border-top: 4px solid #fdcb6e; }
    .score-label {
        font-size: 13px; color: #7766aa; text-transform: uppercase;
        letter-spacing: 1px; margin-bottom: 10px; font-weight: 700;
    }
    .score-value {
        font-family: 'Space Grotesk', sans-serif; font-size: 52px;
        font-weight: 800; color: #fff; line-height: 1;
    }
    .score-pts { font-size: 13px; color: #9988bb; margin-top: 6px; }
    .score-win-badge {
        display: inline-block; margin-top: 10px;
        background: rgba(253,203,110,0.2); border: 1px solid rgba(253,203,110,0.4);
        color: #fdcb6e; border-radius: 20px; padding: 2px 12px;
        font-size: 11px; font-weight: 800; letter-spacing: 0.5px;
    }

    /* Mini stat row */
    .mini-stats { display: flex; gap: 12px; margin-top: 16px; flex-wrap: wrap; }
    .mini-stat {
        background: rgba(22,16,45,0.7); border: 1px solid rgba(108,63,197,0.2);
        border-radius: 12px; padding: 12px 16px; flex: 1; min-width: 100px; text-align: center;
    }
    .mini-stat-label { font-size: 10px; color: #7766aa; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
    .mini-stat-val { font-family: 'Space Grotesk', sans-serif; font-size: 18px; font-weight: 700; color: #fff; }

    /* Match rows */
    .match-row {
        display: flex; align-items: center; justify-content: space-between;
        background: rgba(22, 16, 45, 0.6); border: 1px solid rgba(108, 63, 197, 0.15);
        border-radius: 12px; padding: 12px 20px; margin-bottom: 8px;
        font-size: 14px; transition: border-color 0.2s;
    }
    .match-row:hover { border-color: rgba(108, 63, 197, 0.4); }
    .match-row.winner-human { border-left: 3px solid #00b894; }
    .match-row.winner-ai    { border-left: 3px solid #e17055; }
    .match-row.winner-draw  { border-left: 3px solid #fdcb6e; }
    .match-name { color: #fff; font-weight: 700; min-width: 180px; font-size: 13px; }
    .match-date { color: #554488; font-size: 11px; margin-top: 2px; }
    .match-real { color: #c8b8ff; font-weight: 700; min-width: 90px; text-align: center; }
    .tip-box {
        display: flex; flex-direction: column; align-items: center; min-width: 110px;
    }
    .tip-val { font-weight: 700; color: #fff; font-size: 12px; text-align: center; }
    .pts-badge {
        border-radius: 12px; padding: 2px 8px;
        font-size: 11px; font-weight: 700; margin-top: 4px;
    }
    .pts-perfect { background: rgba(253,203,110,0.2); color: #fdcb6e; border: 1px solid rgba(253,203,110,0.4); }
    .pts-gk      { background: rgba(0,206,201,0.15);  color: #00cec9; border: 1px solid rgba(0,206,201,0.35); }
    .pts-good    { background: rgba(46,204,113,0.2);  color: #2ecc71; border: 1px solid rgba(46,204,113,0.4); }
    .pts-btts    { background: rgba(116,185,255,0.15); color: #74b9ff; border: 1px solid rgba(116,185,255,0.35); }
    .pts-bad     { background: rgba(231,76,60,0.1);   color: #e74c3c; border: 1px solid rgba(231,76,60,0.2); }

    /* Section header */
    .section-hdr {
        font-family: 'Space Grotesk', sans-serif; font-weight: 700;
        color: #c8b8ff; font-size: 16px; margin: 28px 0 14px;
        display: flex; align-items: center; gap: 8px;
        padding-bottom: 8px; border-bottom: 1px solid rgba(108,63,197,0.2);
    }

    /* Leaderboard table header */
    .lb-header {
        display: flex; color: #7766aa; font-size: 11px; text-transform: uppercase;
        font-weight: 700; padding: 0 20px; margin-bottom: 8px; letter-spacing: 0.5px;
    }

    /* Achievement badges */
    .achievement-grid { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 12px; }
    .achievement {
        background: rgba(22,16,45,0.8); border: 1px solid rgba(108,63,197,0.25);
        border-radius: 14px; padding: 14px 18px; display: flex; align-items: center;
        gap: 12px; flex: 1; min-width: 200px; transition: border-color 0.2s;
    }
    .achievement:hover { border-color: rgba(108,63,197,0.5); }
    .achievement.unlocked { border-color: rgba(253,203,110,0.4); background: rgba(253,203,110,0.06); }
    .achievement-icon { font-size: 28px; }
    .achievement-name { font-weight: 700; color: #fff; font-size: 13px; }
    .achievement-desc { font-size: 11px; color: #7766aa; margin-top: 2px; }
    .achievement.locked .achievement-icon { filter: grayscale(1); opacity: 0.4; }
    .achievement.locked .achievement-name { color: #554488; }

    /* Form streak indicators */
    .streak-row { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
    .streak-pill {
        width: 32px; height: 32px; border-radius: 8px; display: flex;
        align-items: center; justify-content: center; font-size: 11px;
        font-weight: 800; flex-shrink: 0;
    }
    .streak-h { background: rgba(46,204,113,0.25);  color: #2ecc71; border: 1px solid rgba(46,204,113,0.4); }
    .streak-a { background: rgba(231,76,60,0.2);    color: #e74c3c; border: 1px solid rgba(231,76,60,0.35); }
    .streak-d { background: rgba(253,203,110,0.2);  color: #fdcb6e; border: 1px solid rgba(253,203,110,0.35); }
    .streak-p { background: rgba(0,206,201,0.2);    color: #00cec9; border: 1px solid rgba(0,206,201,0.35); }
    </style>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  PONTOZÁSI LOGIKA
# ══════════════════════════════════════════════════════════════
def calculate_points(tip_outcome: str, real_outcome: str,
                     tip_score: str, real_score: str,
                     tip_btts: str, real_btts: str) -> dict:
    """
    Visszaadja a részletes pontszámot egy tipp alapján.

    Pontozás:
      +3  helyes kimenetel (1X2)
      +1  helyes gólkülönbség (de nem pontos végeredmény) — csak ha a kimenetel is stimmel
      +2  pontos végeredmény (felváltja a GK bónuszt, összesen 3+2=5)
      +1  helyes BTTS
      Max: 6 pont / meccs
    """
    pts = 0
    breakdown = []

    # 1. Kimenetel
    outcome_correct = (tip_outcome == real_outcome)
    if outcome_correct:
        pts += 3
        breakdown.append("kimenetel")

    # 2. Pontos végeredmény / gólkülönbség bónusz
    exact_score = False
    gk_bonus = False
    if tip_score and real_score and "-" in tip_score and "-" in real_score:
        tip_parts  = tip_score.split("-")
        real_parts = real_score.split("-")
        try:
            tip_hg,  tip_ag  = int(tip_parts[0]),  int(tip_parts[1])
            real_hg, real_ag = int(real_parts[0]), int(real_parts[1])
            tip_gk  = tip_hg  - tip_ag
            real_gk = real_hg - real_ag

            if tip_score == real_score:
                # Pontos végeredmény: +2 bónusz (összesen 5 ha kimenetel is stimmel)
                pts += 2
                exact_score = True
                breakdown.append("pontos végeredmény")
            elif outcome_correct and tip_gk == real_gk:
                # Helyes gólkülönbség (pl. 2-1 vs 3-2): +1 bónusz
                pts += 1
                gk_bonus = True
                breakdown.append("gólkülönbség")
        except (ValueError, IndexError):
            pass

    # 3. BTTS
    btts_correct = False
    if tip_btts and real_btts:
        btts_correct = (tip_btts == real_btts)
        if btts_correct:
            pts += 1
            breakdown.append("BTTS")

    return {
        "points": pts,
        "outcome_correct": outcome_correct,
        "exact_score": exact_score,
        "gk_bonus": gk_bonus,
        "btts_correct": btts_correct,
        "breakdown": breakdown,
    }


def _pts_badge(pts: int, result: dict | None = None) -> str:
    """Pont-badge HTML a match history sorban – inline styles only."""
    base = "display:inline-block;border-radius:12px;padding:3px 10px;font-size:11px;font-weight:700;margin-top:2px;"
    if result and result.get("exact_score"):
        return f'<div style="{base}background:rgba(253,203,110,0.2);color:#fdcb6e;border:1px solid rgba(253,203,110,0.4);">⭐ +{pts} (Pontos végeredmény!)</div>'
    if result and result.get("gk_bonus") and pts >= 4:
        return f'<div style="{base}background:rgba(0,206,201,0.15);color:#00cec9;border:1px solid rgba(0,206,201,0.35);">🎯 +{pts} (GK bónusz)</div>'
    if pts >= 3:
        return f'<div style="{base}background:rgba(46,204,113,0.2);color:#2ecc71;border:1px solid rgba(46,204,113,0.4);">✅ +{pts} (Kimenetel)</div>'
    if pts == 1:
        return f'<div style="{base}background:rgba(116,185,255,0.15);color:#74b9ff;border:1px solid rgba(116,185,255,0.35);">🔵 +{pts} (BTTS)</div>'
    return f'<div style="{base}background:rgba(231,76,60,0.1);color:#e74c3c;border:1px solid rgba(231,76,60,0.2);">✗ 0 Pont</div>'


# ══════════════════════════════════════════════════════════════
#  ÖSSZESÍTŐ STATISZTIKÁK
# ══════════════════════════════════════════════════════════════
def _compute_summary(history: list) -> dict:
    """Kiszámolja az összes összesítő statisztikát."""
    played = [h for h in history if "user_points" in h]
    human_total = sum(h.get("user_points", 0) for h in played)
    ai_total    = sum(h.get("computer_points", 0) for h in played)

    # Kimenetel helyes = legalább 3 pont (az alappontok)
    h_correct = sum(1 for h in played if h.get("user_points", 0) >= 3)
    a_correct = sum(1 for h in played if h.get("computer_points", 0) >= 3)

    # Telitalálat = pontos végeredmény = 5+ pont (3 kimenetel + 2 bónusz)
    h_perfect = sum(1 for h in played if h.get("user_points", 0) >= 5)
    a_perfect = sum(1 for h in played if h.get("computer_points", 0) >= 5)

    # GK bónusz = 4 pont (3 kimenetel + 1 GK)
    h_gk = sum(1 for h in played if h.get("user_points", 0) == 4)
    a_gk = sum(1 for h in played if h.get("computer_points", 0) == 4)

    # BTTS-t találta el (van 1 pontos betét)
    h_btts = sum(1 for h in played if h.get("user_btts_correct", False))
    a_btts = sum(1 for h in played if h.get("ai_btts_correct", False))

    h_wins     = sum(1 for h in played if h.get("user_points", 0) > h.get("computer_points", 0))
    a_wins     = sum(1 for h in played if h.get("computer_points", 0) > h.get("user_points", 0))
    draws_duel = len(played) - h_wins - a_wins

    h_acc = round(h_correct / len(played) * 100, 1) if played else 0
    a_acc = round(a_correct / len(played) * 100, 1) if played else 0

    return {
        "played": played,
        "human_total": human_total, "ai_total": ai_total,
        "h_correct": h_correct, "a_correct": a_correct,
        "h_perfect": h_perfect, "a_perfect": a_perfect,
        "h_gk": h_gk, "a_gk": a_gk,
        "h_btts": h_btts, "a_btts": a_btts,
        "h_wins": h_wins, "a_wins": a_wins, "draws_duel": draws_duel,
        "h_acc": h_acc, "a_acc": a_acc,
        "n": len(played),
    }


# ══════════════════════════════════════════════════════════════
#  SCOREBOARD
# ══════════════════════════════════════════════════════════════
def _render_scoreboard(s: dict, username: str):
    if s["n"] == 0:
        leader_html = leader_html_ai = ""
    elif s["human_total"] > s["ai_total"]:
        leader_html    = '<div class="score-win-badge">🏆 Te vezetsz!</div>'
        leader_html_ai = ""
    elif s["ai_total"] > s["human_total"]:
        leader_html    = ""
        leader_html_ai = '<div class="score-win-badge">🏆 AI vezet!</div>'
    else:
        leader_html = leader_html_ai = '<div class="score-win-badge">🤝 Döntetlen!</div>'

    col_h, col_mid, col_a = st.columns([1, 0.45, 1], gap="small")

    with col_h:
        st.markdown(f"""
        <div class="score-card human" style="height:100%;">
            <div class="score-label">👤 {username}</div>
            <div class="score-value">{s['human_total']}</div>
            <div class="score-pts">Bajnoki Pont</div>
            {leader_html}
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:rgba(22,16,45,0.85);border:1px solid rgba(0,184,148,0.25);
                    border-top:none;border-radius:0 0 18px 18px;padding:12px 20px;margin-top:-8px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Tippelt meccs</span><span style="font-weight:700;color:#9988bb;">{s['n']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Pontosság</span><span style="font-weight:700;color:#00b894;">{s['h_acc']}%</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Pontos végeredmény</span><span style="font-weight:700;color:#fdcb6e;">⭐ {s['h_perfect']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">GK bónusz</span><span style="font-weight:700;color:#00cec9;">🎯 {s['h_gk']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;"><span style="color:#7766aa;">AI-t vertél</span><span style="font-weight:700;color:#9b59f5;">{s['h_wins']}×</span></div>
        </div>
        """, unsafe_allow_html=True)

    with col_mid:
        st.markdown(f"""
        <div class="score-card draw" style="display:flex;flex-direction:column;
             align-items:center;justify-content:center;padding:16px 10px;height:100%;">
            <div style="font-size:28px;margin-bottom:6px;">⚔️</div>
            <div style="font-family:'Space Grotesk',sans-serif;font-weight:800;font-size:16px;
                        color:#fdcb6e;">{s['h_wins']}–{s['draws_duel']}–{s['a_wins']}</div>
            <div style="font-size:10px;color:#7766aa;text-transform:uppercase;letter-spacing:1px;margin-top:4px;">
                GY–D–V
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_a:
        st.markdown(f"""
        <div class="score-card ai" style="height:100%;">
            <div class="score-label">🤖 Hibrid AI</div>
            <div class="score-value">{s['ai_total']}</div>
            <div class="score-pts">Bajnoki Pont</div>
            {leader_html_ai}
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:rgba(22,16,45,0.85);border:1px solid rgba(225,112,85,0.25);
                    border-top:none;border-radius:0 0 18px 18px;padding:12px 20px;margin-top:-8px;">
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Tippelt meccs</span><span style="font-weight:700;color:#9988bb;">{s['n']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Pontosság</span><span style="font-weight:700;color:#e17055;">{s['a_acc']}%</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">Pontos végeredmény</span><span style="font-weight:700;color:#fdcb6e;">⭐ {s['a_perfect']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;border-bottom:1px solid rgba(108,63,197,0.1);"><span style="color:#7766aa;">GK bónusz</span><span style="font-weight:700;color:#00cec9;">🎯 {s['a_gk']}</span></div>
            <div style="display:flex;justify-content:space-between;font-size:12px;padding:4px 0;"><span style="color:#7766aa;">Embert vert</span><span style="font-weight:700;color:#9b59f5;">{s['a_wins']}×</span></div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  MINI STAT SOR
# ══════════════════════════════════════════════════════════════
def _render_mini_stats(s: dict):
    if s["n"] == 0:
        return
    st.markdown(f"""
    <div class="mini-stats">
        <div class="mini-stat">
            <div class="mini-stat-label">Tippelt meccs</div>
            <div class="mini-stat-val">{s['n']}</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">Te – pontosság</div>
            <div class="mini-stat-val" style="color:#00b894;">{s['h_acc']}%</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">AI – pontosság</div>
            <div class="mini-stat-val" style="color:#e17055;">{s['a_acc']}%</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">Te – pontos vég.</div>
            <div class="mini-stat-val" style="color:#fdcb6e;">⭐ {s['h_perfect']}</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">AI – pontos vég.</div>
            <div class="mini-stat-val" style="color:#fdcb6e;">⭐ {s['a_perfect']}</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">GK bónusz (Te)</div>
            <div class="mini-stat-val" style="color:#00cec9;">🎯 {s['h_gk']}</div>
        </div>
        <div class="mini-stat">
            <div class="mini-stat-label">AI-t vertél</div>
            <div class="mini-stat-val" style="color:#9b59f5;">{s['h_wins']}×</div>
        </div>
    </div>
    """, unsafe_allow_html=True)



# ══════════════════════════════════════════════════════════════
#  JELVÉNYEK
# ══════════════════════════════════════════════════════════════
def _render_achievements(s: dict, username: str):
    st.markdown('<div class="section-hdr">🏅 Eredmények & Jelvények</div>', unsafe_allow_html=True)

    achievements = [
        {
            "icon": "🎯", "name": "Első vér",
            "desc": "Első helyes kimeneteled",
            "unlocked": s["h_correct"] >= 1,
        },
        {
            "icon": "⭐", "name": "Pontos lövész",
            "desc": "Pontos végeredményt tippeltél (5 pt)",
            "unlocked": s["h_perfect"] >= 1,
        },
        {
            "icon": "🎯", "name": "GK Mester",
            "desc": "Gólkülönbséget eltaláltál 3-szor",
            "unlocked": s["h_gk"] >= 3,
        },
        {
            "icon": "🤖", "name": "Gépgyőző",
            "desc": "Legalább 3×-szor vertél az AI-on",
            "unlocked": s["h_wins"] >= 3,
        },
        {
            "icon": "🔥", "name": "Tízes sorozat",
            "desc": "10 mérkőzést tippeltél",
            "unlocked": s["n"] >= 10,
        },
        {
            "icon": "🧠", "name": "Szakértő",
            "desc": "70%+ találati arány (min. 5 meccs)",
            "unlocked": s["n"] >= 5 and s["h_acc"] >= 70,
        },
        {
            "icon": "👑", "name": "Bajnok",
            "desc": "Pontversenyt vezeted",
            "unlocked": s["human_total"] > s["ai_total"] and s["n"] > 0,
        },
        {
            "icon": "💎", "name": "Telitalálat mestere",
            "desc": "3+ pontos végeredmény eltalálva",
            "unlocked": s["h_perfect"] >= 3,
        },
        {
            "icon": "🌟", "name": "Legendás",
            "desc": "25+ meccs tippelve",
            "unlocked": s["n"] >= 25,
        },
    ]

    cols = st.columns(4)
    for i, ach in enumerate(achievements):
        cls = "achievement unlocked" if ach["unlocked"] else "achievement locked"
        opacity = "1" if ach["unlocked"] else "0.5"
        with cols[i % 4]:
            st.markdown(f"""
            <div class="{cls}" style="opacity:{opacity}">
                <div class="achievement-icon">{ach['icon']}</div>
                <div>
                    <div class="achievement-name">{ach['name']}</div>
                    <div class="achievement-desc">{ach['desc']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  MECCS NAPLÓ
# ══════════════════════════════════════════════════════════════
def _render_match_history(history: list):
    st.markdown('<div class="section-hdr">⚔️ Legutóbbi Párbajok</div>', unsafe_allow_html=True)

    played = [h for h in history if "user_points" in h]
    if not played:
        st.info("Még nincs befejezett mérkőzés a bajnokságban.")
        return

    col_style = "display:inline-block;padding:10px 14px;font-size:11px;text-transform:uppercase;letter-spacing:1px;font-weight:700;"

    html = (
        '<div style="background:rgba(14,10,32,0.85);border:1px solid rgba(108,63,197,0.25);border-radius:14px;overflow:hidden;">'
        # fejléc
        '<div style="display:flex;background:rgba(108,63,197,0.12);border-bottom:1px solid rgba(108,63,197,0.25);">'
        '<div style="' + col_style + 'flex:2;color:#7766aa;">Mérkőzés</div>'
        '<div style="' + col_style + 'flex:1.2;color:#7766aa;text-align:center;">Valós</div>'
        '<div style="' + col_style + 'flex:1.8;color:#00b894;text-align:center;">👤 Tipped</div>'
        '<div style="' + col_style + 'flex:1.8;color:#e17055;text-align:center;">🤖 AI tippje</div>'
        '</div>'
    )

    cell = "padding:12px 14px;"
    for i, h in enumerate(played[:15]):
        u_pts = h.get("user_points", 0)
        a_pts = h.get("computer_points", 0)
        bc    = "#00b894" if u_pts > a_pts else ("#e17055" if a_pts > u_pts else "#fdcb6e")
        bg    = "rgba(255,255,255,0.02)" if i % 2 else "transparent"
        u_tip = h.get("user_tip", "") + " (" + h.get("score_tip", "?") + ")"
        a_tip = h.get("computer_tip", "") + " (" + h.get("computer_score_tip", "?") + ")"
        date  = h.get("date", "")
        real  = h.get("real_result", "—")
        score = h.get("real_score", "")

        badge_base = "display:inline-block;border-radius:12px;padding:3px 10px;font-size:11px;font-weight:700;margin-top:2px;"
        if u_pts >= 5:
            u_badge = '<div style="' + badge_base + 'background:rgba(253,203,110,0.2);color:#fdcb6e;border:1px solid rgba(253,203,110,0.4);">⭐ +' + str(u_pts) + ' (Pontos végeredmény!)</div>'
        elif u_pts == 4:
            u_badge = '<div style="' + badge_base + 'background:rgba(0,206,201,0.15);color:#00cec9;border:1px solid rgba(0,206,201,0.35);">🎯 +' + str(u_pts) + ' (GK bónusz)</div>'
        elif u_pts >= 3:
            u_badge = '<div style="' + badge_base + 'background:rgba(46,204,113,0.2);color:#2ecc71;border:1px solid rgba(46,204,113,0.4);">✅ +' + str(u_pts) + ' (Kimenetel)</div>'
        elif u_pts == 1:
            u_badge = '<div style="' + badge_base + 'background:rgba(116,185,255,0.15);color:#74b9ff;border:1px solid rgba(116,185,255,0.35);">🔵 +1 (BTTS)</div>'
        else:
            u_badge = '<div style="' + badge_base + 'background:rgba(231,76,60,0.1);color:#e74c3c;border:1px solid rgba(231,76,60,0.2);">✗ 0 Pont</div>'

        if a_pts >= 5:
            a_badge = '<div style="' + badge_base + 'background:rgba(253,203,110,0.2);color:#fdcb6e;border:1px solid rgba(253,203,110,0.4);">⭐ +' + str(a_pts) + ' (Pontos végeredmény!)</div>'
        elif a_pts == 4:
            a_badge = '<div style="' + badge_base + 'background:rgba(0,206,201,0.15);color:#00cec9;border:1px solid rgba(0,206,201,0.35);">🎯 +' + str(a_pts) + ' (GK bónusz)</div>'
        elif a_pts >= 3:
            a_badge = '<div style="' + badge_base + 'background:rgba(46,204,113,0.2);color:#2ecc71;border:1px solid rgba(46,204,113,0.4);">✅ +' + str(a_pts) + ' (Kimenetel)</div>'
        elif a_pts == 1:
            a_badge = '<div style="' + badge_base + 'background:rgba(116,185,255,0.15);color:#74b9ff;border:1px solid rgba(116,185,255,0.35);">🔵 +1 (BTTS)</div>'
        else:
            a_badge = '<div style="' + badge_base + 'background:rgba(231,76,60,0.1);color:#e74c3c;border:1px solid rgba(231,76,60,0.2);">✗ 0 Pont</div>'

        html += (
            '<div style="display:flex;background:' + bg + ';border-bottom:1px solid rgba(108,63,197,0.08);">'
            '<div style="' + cell + 'flex:2;border-left:3px solid ' + bc + ';">'
            '<div style="font-weight:700;color:#fff;font-size:13px;">' + h.get("match", "") + '</div>'
            '<div style="color:#554488;font-size:11px;margin-top:2px;">📅 ' + date + '</div>'
            '</div>'
            '<div style="' + cell + 'flex:1.2;text-align:center;color:#c8b8ff;font-weight:700;font-size:13px;">'
            + real + '<br><span style="color:#fff;">' + score + '</span>'
            '</div>'
            '<div style="' + cell + 'flex:1.8;text-align:center;">'
            '<div style="font-size:12px;font-weight:700;color:#fff;margin-bottom:4px;">' + u_tip + '</div>'
            + u_badge +
            '</div>'
            '<div style="' + cell + 'flex:1.8;text-align:center;">'
            '<div style="font-size:12px;font-weight:700;color:#fff;margin-bottom:4px;">' + a_tip + '</div>'
            + a_badge +
            '</div>'
            '</div>'
        )

    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)


def render_competition_tab(profile: dict):
    inject_competition_css()
    history  = profile.get("history", [])
    s        = _compute_summary(history)
    username = profile.get("username", "Te")

    # ── Fejléc banner ──
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#0d0920 0%,#1a0f3a 50%,#0d0920 100%);border:1px solid rgba(108,63,197,0.4);border-radius:24px;overflow:hidden;margin-bottom:4px;">
        <div style="padding:28px 32px 20px;display:flex;align-items:flex-start;gap:20px;">
            <div style="width:68px;height:68px;flex-shrink:0;background:rgba(108,63,197,0.35);border:1px solid rgba(155,89,245,0.5);border-radius:16px;display:flex;align-items:center;justify-content:center;font-size:34px;">⚔️</div>
            <div>
                <div style="font-family:'Space Grotesk',sans-serif;font-size:28px;font-weight:800;color:#fff;line-height:1.1;margin:0 0 6px;letter-spacing:-0.5px;">Ember <span style="color:#9b59f5;">vs.</span> Gép</div>
                <div style="font-size:13px;color:#9988bb;line-height:1.6;">Sikerül legyőzni a mesterséges intelligenciát?<br>Tippelj, szerezz pontokat, és kerülj a bajnokság élére.</div>
            </div>
        </div>
        <div style="height:1px;margin:0 32px;background:linear-gradient(90deg,transparent,rgba(108,63,197,0.4),rgba(0,184,148,0.3),transparent);"></div>
        <div style="padding:16px 32px 22px;">
            <table style="width:100%;border-collapse:separate;border-spacing:6px 0;">
                <tr>
                    <td style="white-space:nowrap;">
                        <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:8px 14px;">
                            <div style="width:28px;height:28px;border-radius:50%;flex-shrink:0;background:rgba(46,204,113,0.2);color:#2ecc71;border:1px solid rgba(46,204,113,0.35);display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-size:12px;font-weight:800;">+3</div>
                            <span style="font-size:12px;color:#c8b8ff;"><b style="color:#fff;">Helyes</b> kimenetel</span>
                        </div>
                    </td>
                    <td style="white-space:nowrap;">
                        <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:8px 14px;">
                            <div style="width:28px;height:28px;border-radius:50%;flex-shrink:0;background:rgba(0,206,201,0.2);color:#00cec9;border:1px solid rgba(0,206,201,0.35);display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-size:12px;font-weight:800;">+1</div>
                            <span style="font-size:12px;color:#c8b8ff;"><b style="color:#fff;">GK</b> bónusz</span>
                        </div>
                    </td>
                    <td style="white-space:nowrap;">
                        <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:8px 14px;">
                            <div style="width:28px;height:28px;border-radius:50%;flex-shrink:0;background:rgba(253,203,110,0.2);color:#fdcb6e;border:1px solid rgba(253,203,110,0.35);display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-size:12px;font-weight:800;">+2</div>
                            <span style="font-size:12px;color:#c8b8ff;"><b style="color:#fff;">Pontos</b> végeredmény</span>
                        </div>
                    </td>
                    <td style="white-space:nowrap;">
                        <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:8px 14px;">
                            <div style="width:28px;height:28px;border-radius:50%;flex-shrink:0;background:rgba(116,185,255,0.2);color:#74b9ff;border:1px solid rgba(116,185,255,0.35);display:flex;align-items:center;justify-content:center;font-family:'Space Grotesk',sans-serif;font-size:12px;font-weight:800;">+1</div>
                            <span style="font-size:12px;color:#c8b8ff;"><b style="color:#fff;">BTTS</b> eltalálva</span>
                        </div>
                    </td>
                    <td style="width:100%;"></td>
                    <td style="white-space:nowrap;">
                        <div style="display:flex;align-items:center;gap:12px;background:linear-gradient(135deg,rgba(108,63,197,0.25),rgba(155,89,245,0.15));border:1px solid rgba(155,89,245,0.4);border-radius:10px;padding:8px 16px;">
                            <div>
                                <div style="font-family:'Space Grotesk',sans-serif;font-size:22px;font-weight:800;color:#9b59f5;line-height:1;">6</div>
                                <div style="font-size:10px;color:#7766aa;text-transform:uppercase;letter-spacing:1px;">MAX PT</div>
                            </div>
                            <div style="border-left:1px solid rgba(155,89,245,0.3);padding-left:12px;font-size:11px;color:#7766aa;line-height:1.6;">meccs-<br>enkénti</div>
                        </div>
                    </td>
                </tr>
            </table>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if s["n"] == 0:
        st.info("ℹ️ Még nincs lezárt tipped a bajnokságban. Menj a **🎯 Tippjáték** fülre, és indítsd el a versenyt!")
        return

    # ── Scoreboard (with embedded per-card stats) ──
    _render_scoreboard(s, username)

    st.markdown("<br>", unsafe_allow_html=True)


    # ── Meccs napló ──
    _render_match_history(history)