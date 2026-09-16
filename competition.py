"""
competition.py  –  Ember vs. Gép Bajnokság
==========================================
Önálló modul az „Ember vs. Gép" versenyképernyőhöz. Feladatai:
  • Pontszám összesítése a tippelési napló alapján (_compute_summary)
  • Scoreboard és statisztikák megjelenítése (_render_scoreboard)
  • Meccs-napló renderelése táblázatos formában (_render_match_history)
  • Pontszámítás egy meccshez (calculate_points)
  • Fő belépési pont: render_competition_tab()

PONTOZÁS:
  Helyes kimenetel (1X2)       → +3 pont
  Pontos végeredmény           → +2 bónusz (összesen 5 pont)
  Helyes BTTS                  → +1 pont
  Max pontszám meccsenként     → 5 pont

CSS:  inject_competition_css() ELTÁVOLÍTVA – az összes osztály átkerült style.css-be.
Badge: _pts_badge() ELTÁVOLÍTVA – pts_badge() most ui_components.py-ban él;
       importáljuk onnan.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

from view.ui_components import pts_badge as _pts_badge   # átnevezve, visszafelé kompatibilis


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
      +2  pontos végeredmény (összesen 3+2=5)
      +1  helyes BTTS
      Max: 5 pont / meccs

    Megjegyzés: GK (gólkülönbség) bónusz szándékosan el lett távolítva,
    mert 0-0 tipp vs 1-1 valós eredménynél is teljesült volna (gk = 0 mindkét esetben).
    """
    pts = 0
    breakdown = []

    # 1. Kimenetel
    # Üres string guard: ha tip_outcome üres, nem adunk pontot ("" == "" lenne True)
    outcome_correct = bool(tip_outcome) and (tip_outcome == real_outcome)
    if outcome_correct:
        pts += 3
        breakdown.append("kimenetel")

    # 2. Pontos végeredmény bónusz 
    exact_score = False
    if tip_score and real_score and "-" in tip_score and "-" in real_score:
        if tip_score == real_score and outcome_correct:
            pts += 2
            exact_score = True
            breakdown.append("pontos végeredmény")

    # 3. BTTS (+1 pont)
    btts_correct = False
    
    actual_tip_btts = tip_btts
    if tip_score and "-" in tip_score:
        try:
            h_goal, a_goal = tip_score.split("-")
            if int(h_goal.strip()) > 0 and int(a_goal.strip()) > 0:
                actual_tip_btts = "Igen"
            else:
                actual_tip_btts = "Nem"
        except ValueError:
            pass

    if actual_tip_btts and real_btts and actual_tip_btts in ["Igen", "Nem"] and real_btts in ["Igen", "Nem"]:
        btts_correct = (actual_tip_btts == real_btts)
        if btts_correct: 
            pts += 1
            breakdown.append("BTTS")

    return {
        "points": pts,
        "outcome_correct": outcome_correct,
        "exact_score": exact_score,
        "btts_correct": btts_correct,
        "breakdown": breakdown,
    }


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

    # Telitalálat = pontos végeredmény flag (nem pontszám-küszöb!).
    h_perfect = sum(1 for h in played if h.get("u_result", {}).get("exact_score", False))
    a_perfect = sum(1 for h in played if h.get("c_result", {}).get("exact_score", False))

    # GK bónusz = a flag igaz (nem pontszám == 4)
    h_gk = sum(1 for h in played if h.get("u_result", {}).get("gk_bonus", False))
    a_gk = sum(1 for h in played if h.get("c_result", {}).get("gk_bonus", False))

    # BTTS-t találta el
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

    col_h, col_mid, col_a = st.columns([1, 0.45, 1], gap="small")

    with col_h:
        st.markdown(f"""
        <div class="score-card human" style="height:100%;">
            <div class="score-label">👤 {username}</div>
            <div class="score-value">{s['human_total']}</div>
            <div class="score-pts">Bajnoki Pont</div>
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

        u_badge = _pts_badge(u_pts, h.get("u_result"), h.get("btts_tip", ""))
        a_badge = _pts_badge(a_pts, h.get("c_result"), h.get("computer_btts_tip", ""))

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
    # CSS már a style.css-ben van – inject_competition_css() hívás eltávolítva.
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

    # ── Scoreboard ──
    _render_scoreboard(s, username)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Meccs napló ──
    _render_match_history(history)