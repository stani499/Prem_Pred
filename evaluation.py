"""
evaluation.py  –  Modell-kiértékelés szakdolgozathoz
=====================================================
Futtatás: python evaluation.py

Generált kimenetek (output/ mappába):
  - evaluation_report.txt       : Brier-score, accuracy, baseline összehasonlítás
  - accuracy_per_season.png     : Szezononkénti pontosság (modell vs. baseline)
  - brier_per_season.png        : Szezononkénti Brier-score
  - calibration_curve.png       : Valószínűség-kalibrációs görbe
  - feature_importance.png      : XGBoost feature importancia
  - shap_summary.png            : SHAP összefoglaló ábra (ha shap telepítve van)

Követelmények (pip install ...):
  pip install matplotlib shap scikit-learn xgboost lightgbm
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # Streamlit-kompatibilis; nem kell display
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

# ── Saját modulok ────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from database  import DataLayer
from predictor import PredictionEngine
from models.xgboost import RESULT_MAP

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Magyar → Angol feature nevek (ábrákhoz) ──────────────────────────────
FEATURE_LABELS = {
    "h_xg_attack_vs_a_def":  "Hazai xG-támadás vs. vendég véd.",
    "a_xg_attack_vs_h_def":  "Vendég xG-támadás vs. hazai véd.",
    "form_diff":              "Formaegyenleg-különbség",
    "xg_gen_diff":            "xG-generálás különbség",
    "goals_conceded_diff":    "Kapott gól különbség",
    "shot_accuracy_diff":     "Lövéspontosság különbség",
    "poisson_xpts_diff":      "Poisson xPts különbség",
    "elo_diff":               "Elo-rating különbség",
    "h2h_balance":            "H2H mérleg",
    "home_form_pts":          "Hazai forma (csak hazai meccs)",
    "away_form_pts":          "Vendég forma (csak vendég meccs)",
    "log_rest_days_diff":     "Log. pihenőnap különbség",
    "season_pts_diff":        "Szezonos pontszám különbség",
}


# ════════════════════════════════════════════════════════════════════════
#  1. Adatkészítés és Predikció (Csak a Teszthalmazra)
# ════════════════════════════════════════════════════════════════════════

def generate_holdout_predictions(db: DataLayer, engine: PredictionEngine):
    """
    Betölti az összes meccset, levágja a tanítóhalmazt (első 80%),
    és kizárólag a teszthalmazra (utolsó 20%) lefuttatja a Hibrid predikciót.
    """
    print("Mérkőzések betöltése és teszthalmaz leválasztása...")

    df_matches = db.execute_query("SELECT * FROM matches ORDER BY Date ASC")
    
    n = len(df_matches)
    i80 = int(n * 0.80)
    df_holdout = df_matches.iloc[i80:].copy()

    # Előzmények felépítése a feature-ökhöz
    engine.elo.build_history()
    season_pts_cache = engine.xgb._build_season_points_cache(df_matches)

    records = []
    print(f"Predikciók generálása a Hibrid (Profi) modellel a teszthalmazra ({len(df_holdout)} meccs)...")
    print("Ez eltarthat egy kis ideig...")

    for _, match in df_holdout.iterrows():
        date   = str(match["Date"])
        h_team = match["HomeTeam"]
        a_team = match["AwayTeam"]
        season = match.get("Season", "ismeretlen")

        day_cache    = season_pts_cache.get(date, {})
        season_pts_h = day_cache.get(h_team, 0)
        season_pts_a = day_cache.get(a_team, 0)

        # Nyers feature-ök lekérése a SHAP ábrához
        try:
            features = engine.xgb.build_feature_row(
                h_team, a_team, date,
                season_pts_override=(season_pts_h, season_pts_a),
                season=season
            )
        except Exception:
            features = None

        # Valós Hibrid (Profi) predikció lekérése a PredictionEngine-ből
        pred = engine.get_prediction(h_team, a_team, algorithm="Hibrid (Profi)", prediction_date=date)

        if pred and features and np.all(np.isfinite(features)):
            p_h = pred.get("home_win_prob", 33.3) / 100.0
            p_d = pred.get("draw_prob", 33.3) / 100.0
            p_a = pred.get("away_win_prob", 33.3) / 100.0

            records.append({
                "date":    date,
                "season":  season,
                "h_team":  h_team,
                "a_team":  a_team,
                "ftr":     match["FTR"],
                "y_true":  RESULT_MAP[match["FTR"]],
                "p_home":  p_h,
                "p_draw":  p_d,
                "p_away":  p_a,
                "y_pred":  int(np.argmax([p_h, p_d, p_a])),
                "features": features,
            })

    print(f"  → {len(records)} tesztmérkőzés sikeresen feldolgozva.")
    return records


# ════════════════════════════════════════════════════════════════════════
#  2. Metrikák
# ════════════════════════════════════════════════════════════════════════

def brier_score_multiclass(y_true, proba):
    """Többosztályos Brier-score: átlagos négyzethibák összege osztályonként."""
    n, k = len(y_true), proba.shape[1]
    total = 0.0
    for i in range(n):
        for c in range(k):
            o = 1.0 if y_true[i] == c else 0.0
            total += (proba[i, c] - o) ** 2
    return total / n


def baseline_proba(y_true):
    """Naiv baseline: minden meccsre az osztályeloszlást alkalmazza."""
    counts = np.bincount(y_true, minlength=3)
    return counts / counts.sum()


def home_win_baseline_proba():
    """Másik naiv baseline: mindig hazai győzelmet tippel."""
    return np.array([1.0, 0.0, 0.0])


def compute_metrics(records, split_name="Teszthalmaz"):
    """Kiszámítja és visszaadja a fontosabb metrikákat egy rekordlistára."""
    from sklearn.metrics import log_loss, accuracy_score

    y_true = np.array([r["y_true"] for r in records])
    y_pred = np.array([r["y_pred"] for r in records])
    proba  = np.array([[r["p_home"], r["p_draw"], r["p_away"]] for r in records])

    # Modell metrikák
    acc        = accuracy_score(y_true, y_pred)
    bs         = brier_score_multiclass(y_true, proba)
    ll         = log_loss(y_true, proba)

    # Naiv baseline
    bl_p       = baseline_proba(y_true)
    bl_proba   = np.tile(bl_p, (len(y_true), 1))
    bl_pred    = np.full(len(y_true), np.argmax(bl_p))
    bl_acc     = accuracy_score(y_true, bl_pred)
    bl_bs      = brier_score_multiclass(y_true, bl_proba)
    bl_ll      = log_loss(y_true, bl_proba)

    # Hazai győzelem baseline
    hw_p       = home_win_baseline_proba()
    hw_proba   = np.tile(hw_p, (len(y_true), 1))
    hw_pred    = np.zeros(len(y_true), dtype=int)
    hw_acc     = accuracy_score(y_true, hw_pred)
    hw_bs      = brier_score_multiclass(y_true, hw_proba)
    hw_ll      = log_loss(y_true, np.clip(hw_proba, 1e-7, 1 - 1e-7))

    return {
        "split":        split_name,
        "n":            len(records),
        "acc":          acc,
        "brier":        bs,
        "logloss":      ll,
        "bl_acc":       bl_acc,
        "bl_brier":     bl_bs,
        "bl_logloss":   bl_ll,
        "hw_acc":       hw_acc,
        "hw_brier":     hw_bs,
        "hw_logloss":   hw_ll,
        "y_true":       y_true,
        "y_pred":       y_pred,
        "proba":        proba,
        "class_dist":   bl_p,
    }


# ════════════════════════════════════════════════════════════════════════
#  3. Szöveges riport
# ════════════════════════════════════════════════════════════════════════

def write_report(metrics_list, path):
    lines = []
    lines.append("=" * 60)
    lines.append("  MODELL KIÉRTÉKELÉS – Premier League Előrejelző")
    lines.append("=" * 60)

    for m in metrics_list:
        lines.append(f"\n── {m['split']} ({m['n']} meccs) ──────────────────────")
        lines.append(f"  Osztályeloszlás:  H={m['class_dist'][0]:.1%}  "
                     f"D={m['class_dist'][1]:.1%}  A={m['class_dist'][2]:.1%}")
        lines.append("")
        lines.append(f"  {'Metrika':<22} {'Modell':>10} {'Naiv (prior)':>14} {'Csak hazai':>12}")
        lines.append(f"  {'-'*22} {'-'*10} {'-'*14} {'-'*12}")
        lines.append(f"  {'Pontosság (Acc)':<22} {m['acc']:>10.1%} "
                     f"{m['bl_acc']:>14.1%} {m['hw_acc']:>12.1%}")
        lines.append(f"  {'Brier-score':<22} {m['brier']:>10.4f} "
                     f"{m['bl_brier']:>14.4f} {m['hw_brier']:>12.4f}")
        lines.append(f"  {'Log Loss':<22} {m['logloss']:>10.4f} "
                     f"{m['bl_logloss']:>14.4f} {m['hw_logloss']:>12.4f}")

        # Brier-javulás a naiv baseline-hoz képest
        brier_skill = 1 - m['brier'] / m['bl_brier']
        lines.append(f"\n  Brier Skill Score (naiv baseline ellen): {brier_skill:+.1%}")
        lines.append(f"  Pontosság-különbség (naiv ellen):        {m['acc'] - m['bl_acc']:+.1%}")

    lines.append("\n" + "=" * 60)
    lines.append("Megjegyzés:")
    lines.append("  Brier Skill Score > 0 = jobb mint a naiv baseline")
    lines.append("  Brier-score: 0 = tökéletes, ~0.667 = véletlenszerű (3 osztály)")
    lines.append("  Naiv (prior): az osztályeloszlást alkalmazza minden meccsre")
    lines.append("  Csak hazai: mindig hazai győzelmet tippel")
    lines.append("=" * 60)

    text = "\n".join(lines)
    print(text)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"\n✅ Riport mentve: {path}")


# ════════════════════════════════════════════════════════════════════════
#  4. Ábrák
# ════════════════════════════════════════════════════════════════════════

PLOT_STYLE = {
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "font.family":       "DejaVu Sans",
}
plt.rcParams.update(PLOT_STYLE)
COLORS = {"modell": "#2563EB", "naiv": "#9CA3AF", "hazai": "#F59E0B"}


def plot_accuracy_per_season(records, path):
    """Szezononkénti pontosság a teszthalmazon."""
    df = pd.DataFrame(records)
    seasons = sorted(df["season"].unique())

    acc_model, acc_naive, acc_home = [], [], []

    for s in seasons:
        sub = df[df["season"] == s]
        yt  = sub["y_true"].values
        yp  = sub["y_pred"].values
        bl  = int(np.argmax(np.bincount(yt, minlength=3)))

        acc_model.append((yp == yt).mean())
        acc_naive.append((np.full_like(yt, bl) == yt).mean())
        acc_home.append((np.zeros_like(yt) == yt).mean())

    x     = np.arange(len(seasons))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, acc_model, width, label="Hibrid (Profi)", color=COLORS["modell"], zorder=3)
    ax.bar(x,         acc_naive, width, label="Naiv baseline",  color=COLORS["naiv"],  zorder=3)
    ax.bar(x + width, acc_home,  width, label="Mindig hazai",   color=COLORS["hazai"], zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("/20", "/") for s in seasons], rotation=30, ha="right")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_ylabel("Pontosság")
    ax.set_title("Szezononkénti pontosság – Teszthalmaz (Out-of-Sample)")
    ax.legend(loc="lower left")
    ax.set_ylim(0, 0.70)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✅ Szezonos accuracy ábra: {path}")


def plot_brier_per_season(records, path):
    """Szezononkénti Brier-score a teszthalmazon."""
    df = pd.DataFrame([{
        "season":  r["season"],
        "y_true":  r["y_true"],
        "p_home":  r["p_home"],
        "p_draw":  r["p_draw"],
        "p_away":  r["p_away"],
    } for r in records])

    seasons = sorted(df["season"].unique())
    bs_model, bs_naive = [], []

    for s in seasons:
        sub   = df[df["season"] == s]
        yt    = sub["y_true"].values
        proba = sub[["p_home", "p_draw", "p_away"]].values
        bl_p  = np.bincount(yt, minlength=3) / len(yt)
        bl_pr = np.tile(bl_p, (len(yt), 1))
        bs_model.append(brier_score_multiclass(yt, proba))
        bs_naive.append(brier_score_multiclass(yt, bl_pr))

    x     = np.arange(len(seasons))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, bs_model, width, label="Hibrid (Profi)", color=COLORS["modell"], zorder=3)
    ax.bar(x + width / 2, bs_naive, width, label="Naiv baseline",  color=COLORS["naiv"], zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("/20", "/") for s in seasons], rotation=30, ha="right")
    ax.set_ylabel("Brier-score (↓ jobb)")
    ax.set_title("Szezononkénti Brier-score – Teszthalmaz (Out-of-Sample)")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✅ Szezonos Brier ábra: {path}")


def plot_calibration_curve(records, path):
    """Kalibrációs görbe: a modell becsült valószínűségei vs. tényleges arányok."""
    from sklearn.calibration import calibration_curve

    p_home = np.array([r["p_home"] for r in records])
    p_draw = np.array([r["p_draw"] for r in records])
    p_away = np.array([r["p_away"] for r in records])
    y_true = np.array([r["y_true"] for r in records])

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Tökéletes kalibráció")

    for label, proba, outcome in [
        ("Hazai győzelem", p_home, (y_true == 0).astype(int)),
        ("Döntetlen",      p_draw, (y_true == 1).astype(int)),
        ("Vendég győzelem", p_away, (y_true == 2).astype(int)),
    ]:
        try:
            fraction_pos, mean_pred = calibration_curve(outcome, proba, n_bins=10)
            ax.plot(mean_pred, fraction_pos, marker="o", lw=2, label=label)
        except Exception:
            pass

    ax.set_xlabel("Becsült valószínűség")
    ax.set_ylabel("Tényleges arány")
    ax.set_title("Kalibrációs görbe – Hibrid (Profi)")
    ax.legend(loc="upper left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✅ Kalibrációs görbe: {path}")


def plot_feature_importance(xgb_engine, path):
    """XGBoost beépített feature importancia (gain alapján)."""
    booster   = xgb_engine.xgb_model.get_booster()
    scores    = booster.get_score(importance_type="gain")
    
    # xgb_engine = XGBoostModel instance
    from models.xgboost import XGBoostModel
    feat_names = XGBoostModel.FEATURE_NAMES

    importances = np.array([scores.get(f"f{i}", 0.0) for i in range(len(feat_names))])
    if importances.sum() > 0:
        importances = importances / importances.sum()

    labels = [FEATURE_LABELS.get(f, f) for f in feat_names]
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(
        [labels[i] for i in sorted_idx],
        importances[sorted_idx],
        color=COLORS["modell"],
        edgecolor="white",
    )
    ax.bar_label(bars, fmt="%.1%", padding=4, fontsize=9)
    ax.set_xlabel("Relatív fontosság (gain, %)")
    ax.set_title("XGBoost Motor Feature Importancia")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.set_xlim(0, importances.max() * 1.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"✅ Feature importancia ábra: {path}")


def plot_shap(xgb_engine, records, path):
    """
    SHAP összefoglaló ábra.
    Megjegyzés: Mivel a teljes Hibrid motor (XGB + Log + Poisson) nem támogatott 
    a SHAP TreeExplainer által, a SHAP értékek továbbra is a mögöttes XGBoost
    motorra vonatkoznak, ami adja a Hibrid döntés gerincét (50-60%).
    """
    try:
        import shap
    except ImportError:
        print("⚠️  SHAP nem elérhető (pip install shap). Kihagyva.")
        return

    X = np.array([r["features"] for r in records])
    X_sc = xgb_engine.scaler.transform(X)
    
    from models.xgboost import XGBoostModel
    labels = [FEATURE_LABELS.get(f, f) for f in XGBoostModel.FEATURE_NAMES]

    explainer   = shap.TreeExplainer(xgb_engine.xgb_model)
    shap_values = explainer.shap_values(X_sc)

    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values[:, :, 0] if shap_values.ndim == 3 else shap_values

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        sv, X_sc,
        feature_names=labels,
        show=False,
        plot_type="dot",
        max_display=13,
        plot_size=None,
    )
    plt.title("SHAP értékek – Hazai győzelem (XGBoost Motor)")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"✅ SHAP ábra: {path}")


# ════════════════════════════════════════════════════════════════════════
#  5. Főprogram
# ════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 55)
    print("  Premier League Modell Kiértékelő – Szakdolgozathoz")
    print("=" * 55)

    # Adatbázis és a teljes predikciós motor betöltése
    db     = DataLayer()
    engine = PredictionEngine(db)

    if engine.xgb.xgb_model is None:
        print("❌ XGBoost modell nem található. Futtasd le a tanítást először.")
        return

    # Csak a teszthalmazra (holdout) generálunk adatokat
    holdout_records = generate_holdout_predictions(db, engine)

    if not holdout_records:
        print("❌ Nem sikerült adatot betölteni.")
        return

    # Metrikák számítása (mivel csak a teszthalmaz van meg, csak erre)
    m_hold = compute_metrics(holdout_records, "Hibrid (Profi) - Teszthalmaz (Out-of-Sample)")

    # Szöveges riport
    write_report(
        [m_hold],
        os.path.join(OUTPUT_DIR, "evaluation_report.txt"),
    )

    # Ábrák generálása
    print("\nÁbrák generálása...")
    plot_accuracy_per_season(holdout_records, os.path.join(OUTPUT_DIR, "accuracy_per_season.png"))
    plot_brier_per_season(holdout_records,    os.path.join(OUTPUT_DIR, "brier_per_season.png"))
    plot_calibration_curve(holdout_records,   os.path.join(OUTPUT_DIR, "calibration_curve.png"))
    
    # A feature fontosság és a SHAP az XGBoost motorhoz kötődik a kódban, 
    # ezért a PredictionEngine belső XGBoost példányát adjuk át nekik.
    plot_feature_importance(engine.xgb,       os.path.join(OUTPUT_DIR, "feature_importance.png"))
    plot_shap(engine.xgb, holdout_records,    os.path.join(OUTPUT_DIR, "shap_summary.png"))

    print(f"\n✅ Minden eredmény az '{OUTPUT_DIR}/' mappában található.")
    print("   Bemásolható a dolgozatba: PNG-k és evaluation_report.txt")


if __name__ == "__main__":
    main()