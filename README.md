# Prem_Pred
Prediction app for Premier League mateches.

🛠️ Telepítés és Beállítás1. Virtuális környezet létrehozása és aktiválása
Bash 
python -m venv venv
# Windows esetén:
.\venv\Scripts\activate
Szükséges csomagok telepítése
Győződj meg róla, hogy a virtuális környezetben telepítve vannak az alábbi könyvtárak:
Bashpip install streamlit xgboost lightgbm scikit-learn pandas duckdb optuna joblib understatapi plotly
Első lépés: 
Adatbázis inicializálás és Modell tanítás (Kötelező)Mielőtt elindítanád a webes felületet, egyetlen alkalommal le kell futtatni a háttér-tanító scriptet. Ez letölti a 6 szezon történelmi adatait, felépíti az Elo-történelmet, optimalizálja az XGBoost-ot, és lementi a súlyokat a merevlemezkre:
Bash
python bajnok_tanito.py


