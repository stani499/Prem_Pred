markdown# ⚽ Premier League Predikciós Rendszer

Egy fejlett, adatvezérelt webes alkalmazás a **Premier League** mérkőzéseinek előrejelzésére és elemzésére. A rendszer matematikai és gépi tanulási modellek hibrid ötvözetével számítja ki a hazai/döntetlen/vendég kimenetelek valószínűségét, a pontos végeredményeket, valamint a "mindkét csapat lő gólt" (BTTS) piacot.

---

## 🛠️ Telepítés és Beállítás

Kövesd az alábbi lépéseket a projekt helyi futtatásához Windows környezetben:

### 1. Virtuális környezet létrehozása és aktiválása
Nyiss egy terminált a projekt gyökérmappájában, majd hozd létre és kapcsold be a védett Python környezetet:

```powershell
# Virtuális környezet létrehozása
python -m venv venv

# Szkriptek futtatásának engedélyezése (ha a PowerShell letiltaná)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

# Aktiválás Windows rendszeren
.\venv\Scripts\activate
```
*Sikeres aktiválás után a parancssor elején megnyílik a `(venv)` felirat.*

### 2. A szükséges függőségek telepítése
A projekthez szükséges összes külső könyvtár verziója a `requirements.txt` fájlba van konfigurálva. Telepítsd őket az alábbi paranccsal:

```powershell
pip install -r requirements.txt
```

---

## 🧠 Első lépés: Adatbázis inicializálás és Modell tanítás (Kötelező)

Mielőtt elindítanád a webes felületet, **első alkalommal le kell futtatni az adatszinkronizációs és modell-tanítási folyamatot**. Ez a modul letölti az elmúlt több mint 10 szezon történelmi adatait, szinkronizálja az Understat xG (várható gólok) mutatóit, felépíti az Elo-történelmet, optimalizálja a prediktív ML modelleket, és lementi a súlyokat a merevlemezre.

Futtasd a következő parancsot az aktív virtuális környezetben:
```powershell
python -c "from database import DataLayer; db=DataLayer(); db.update_data(force=True); from predictor import PredictionEngine; pe=PredictionEngine(db); pe.optimize_hybrid_weights()"
```

*(Megjegyzés: Ha rendelkezel különálló `train_all.py` vagy `bajnok_tanito.py` fájllal a modellek tanításához, akkor a fenti parancs helyett azt is futtathatod: `python train_all.py`)*

---

## 🚀 Az Alkalmazás Elindítása

Miután a modellek betanítása sikeresen befejeződött, a **Streamlit** alapú grafikus kezelőfelületet az alábbi paranccsal indíthatod el:

```powershell
streamlit run app.py
```

A parancs lefutása után a rendszer **automatikusan megnyitja** az alapértelmezett böngésződet a `http://localhost:8501` címen.

---

## 📊 A Rendszer Felépítése és Architektúrája

A szoftver egy többszintű hibrid predikciós motort használ a pontosság maximalizálása érdekében:
1. **Poisson-modell (Dixon-Coles korrekcióval):** Exponenciálisan súlyozott idősíkon számolja ki a csapatok támadó- és védőerejét, különös tekintettel az alacsony gólszámú (0-0, 1-1, 1-0, 0-1) mérkőzések torzításainak javítására.
2. **Elo-menedzser:** Folyamatosan frissülő relatív erőszámot vezet a csapatok aktuális minősége alapján (a feljutó csapatok automatikus baseline igazítást kapnak).
3. **Logisztikus Regresszió:** A gördülő statisztikák (forma, lövéspontosság különbségei, xG-generálás) alapján határozza meg a kimenetelek alap-valószínűségét.
4. **XGBoost & LightGBM Ensemble:** Szigorúan regularizált, kalibrált osztályozó modell, amely a bonyolultabb, nemlineáris összefüggéseket és a történelmi döntetlenhajlamot tanulja meg az adatokból.

---

## 🔒 Admin Felület

Az alkalmazás beépített háttér-automatizmussal rendelkezik (6 óránkénti auto-adatfrissítés), de a Sidebar alján található **🔐 Admin felületen** a `admin123` jelszó beírásával manuálisan is kényszeríthető a gyors adatfrissítés, a modellek teljes újratanítása, vagy a hibrid súlyok optimalizálása.
