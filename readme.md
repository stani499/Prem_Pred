🛠️ Telepítés és Beállítás1. Virtuális környezet létrehozása és aktiválásaBashpython 
-m venv venv
# Windows esetén:
.\venv\Scripts\activate
2. Szükséges csomagok telepítése
Győződj meg róla, hogy a virtuális környezetben telepítve vannak az alábbi könyvtárak:
Bashpip install streamlit xgboost lightgbm scikit-learn pandas duckdb optuna joblib understatapi plotly
3. Első lépés: 
Adatbázis inicializálás és Modell tanítás (Kötelező)Mielőtt elindítanád a webes felületet, egyetlen alkalommal le kell futtatni a háttér-tanító scriptet. Ez letölti a 6 szezon történelmi adatait, felépíti az Elo-történelmet, optimalizálja az XGBoost-ot, és lementi a súlyokat a merevlemezkre:Bashpython bajnok_tanito.py
💻 Az Alkalmazás FuttatásaMiután a bajnok_tanito.py sikeresen lefutott és létrehozta a fájlokat, az alkalmazás azonnal indítható:Bashstreamlit run app.py
Az oldal ezt követően 0.5 másodperc alatt betölt, mivel a modellek futásidőben közvetlenül a lemezről, kész bináris fájlokból regisztrálódnak a memóriába, elkerülve a felesleges újra-tanítási folyamatokat.📊 Alkalmazott Módszertan
A mérkőzések modellezése 13 egyedileg generált mutató (Feature) alapján történik:Támadó forma: Gördülő lőtt gólok és Expected Goals (xG) mutatók.Védelmi mutatók: Gördülő kapott gólok és ellenfél xG adatai.Fegyelmi adatok: Sárga és piros lapok hatásai.Matematikai háttér: Poisson-eloszlás alapú várható pontszámok ($xPts$) és csapatok aktuális Elo-számai.