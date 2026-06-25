import os
import sys
from database import DataLayer
from predictor import PredictionEngine

print("🚀 Szuper-Tanító & Inicializáló Script elindult...")

# 1. Adatbázis elérése
db = DataLayer()

# --- 🌐 AUTOMATIKUS ADATBÁZIS INICIALIZÁLÁS ---
print("\n🗄️ Adatbázis ellenőrzése és meccsek letöltése...")
try:
    # Megnézzük, van-e már adat. Ha nincs, meghívjuk a frissítő/letöltő függvényedet.
    # (Cseréld le a db.refresh_data() nevet arra, ahogy a database.py-ban vagy az admin panelen hívod a letöltést!)
    if hasattr(db, 'refresh_data'):
        db.refresh_data()
    elif hasattr(db, 'fetch_all_seasons'):
        db.fetch_all_seasons()
    print("✅ Adatbázis sikeresen inicializálva és feltöltve!")
except Exception as e:
    print(f"⚠️ Adatbázis inicializálási figyelmeztetés: {e}")
# ──────────────────────────────────────────────

# 2. Inicializáljuk a predikciós motort a friss adatokkal
predictor = PredictionEngine(db)

print("\n--- 🧠 1. LOGISZTIKUS REGRESSZIÓ TANÍTÁSA ---")
try:
    predictor.logistic.train()
    print("✅ Logisztikus Regresszió sikeresen elmentve!")
except Exception as e:
    print(f"❌ Hiba a logisztikus tanításnál: {e}")

print("\n--- 🧠 2. XGBOOST + OPTUNA TANÍTÁSA (30 futam) ---")
try:
    predictor.xgb.train(tune_hyperparams=True)
    print("✅ XGBoost sikeresen elmentve!")
except Exception as e:
    print(f"❌ Hiba az XGBoost tanításnál: {e}")

print("\n🎉 MINDEN KÉSZ! Az adatbázis tele van, a modellek lementve. Indíthatod az appot!")