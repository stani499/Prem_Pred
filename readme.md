# ⚽ Premier League Predikciós Rendszer – Ember vs. Gép

Automatizált, adatvezérelt webalkalmazás az angol **Premier League** mérkőzéseinek előrejelzésére. Klasszikus statisztikai és gépi tanulási modellek hibrid ötvözetével becsüli a **hazai / döntetlen / vendég** kimenetelek valószínűségét, a **pontos végeredményt** és a **BTTS** (mindkét csapat szerez gólt) piacot, majd mindezt egy játékosított felületen mutatja be, ahol a felhasználó tippjátékban mérheti össze magát a modellekkel.

> 🎓 A projekt a **Széchenyi István Egyetem** Gazdaságinformatikus BSc szakán készült **szakdolgozat** gyakorlati része (2026): *Prediktív modell fejlesztése az angol Premier League mérkőzéseinek előrejelzéséhez*.

<!-- Tegyél ide egy képernyőképet vagy GIF-et, pl.: -->
<!-- ![Tippjáték](docs/tippjatek.png) -->

---

## ✨ Fő funkciók

- **Négy predikciós modell** egy közös motorban: Poisson (Dixon-Coles), logisztikus regresszió, XGBoost és súlyozott hibrid
- **1X2 valószínűségek, pontos végeredmény, BTTS**
- **Automatikus adatfrissítés** háttérszálon (6 óránként), külső API-k és CSV-források kombinálásával, tartalék forrással
- **Ember vs. Gép tippverseny**: pontszerzés, XP, szintek, kreditek, jelvények; a komplexebb modellek eredményei kreditért oldhatók fel
- **Tabella, csapatelemző és egymás elleni (H2H) statisztikák**, formamutatókkal
- **Tippnapló**: a felhasználó tippje, a gép tippje és a valós eredmény egymás mellett
- **Admin felület**: kézi adatfrissítés, modellek újratanítása, hibrid súlyok újraoptimalizálása

---

## 🧠 Modellek és módszertan

| Modell | Szerepe |
|--------|---------|
| **Poisson + Dixon-Coles** | Időben csillapított (legutóbbi 15 meccs) támadó-/védőerő, hazai pálya előny; a Dixon-Coles korrekció javítja az alacsony gólszámú eredmények (0-0, 1-0, 0-1, 1-1) valószínűségét. Ebből készül a gólmátrix is (pontos eredmény, BTTS). |
| **Elo-értékszám** | Folyamatosan frissülő erősorrend. Feljutók fix kezdőértékről indulnak, a kieső-visszajutó csapatok pontszámából fix levonás történik. |
| **Logisztikus regresszió** | Szándékosan letisztított, két jellemzős modell: Elo-különbség és a Poisson-modell várható gólkülönbsége. |
| **XGBoost** | 12 jellemzős (xG, forma, lövéspontosság, saját számítású „döntetlenhajlam” stb.), erősen regularizált modell, **hőmérséklet-skálázással kalibrálva**. |
| **Hibrid motor** | A három modell súlyozott átlaga; a súlyokat az **SLSQP** optimalizáló illeszti a log loss minimalizálására, időrendi (walk-forward) validációval. |

### Szivárgásmentes kiértékelés
- A jellemzők kiszámításakor mindig csak a vizsgált meccs **előtti** eredmények szerepelnek.
- A modellek bővülő időablakokon (60% → 70% → 80%) tanulnak, és mindig a következő 10%-ot jósolják; a hibrid súlyok ezeken a 60–90%-os out-of-sample predikciókon készülnek.
- A végső teszt a legutolsó **10% (614 mérkőzés)**, amelyet sem a tanítás, sem a súlyillesztés nem látott.

---

## 📈 Eredmények (614 mérkőzéses, érintetlen teszthalmaz)

| Modell | Log Loss | Brier Score | Pontosság |
|--------|---------:|------------:|----------:|
| Poisson (Dixon-Coles) | 1,0150 | 0,2030 | 49,51% |
| XGBoost | 1,0060 | 0,2008 | 51,47% |
| Logisztikus regresszió | 1,0021 | 0,2004 | 51,14% |
| **Hibrid motor** | **1,0017** | **0,2003** | **51,63%** |

Az SLSQP által talált hibrid súlyok: **logisztikus regresszió 73,46%**, **Poisson 23,29%**, **XGBoost 3,24%**.

**Tanulságok:** a bonyolultabb modell nem feltétlenül jobb a zajos futballadatokon, az egyszerű, Elo-alapú logisztikus regresszió bizonyult a legstabilabbnak. A hibrid javulása a legjobb egyéni modellhez képest marginális (log loss: 0,0004), szignifikanciatesztet nem végeztem, ezért az előnye nem tekinthető bizonyítottnak. Az 51,63%-os pontosság a vak tippelés (~33%) fölött és a becslések szerinti piaci szint (~53–55%) közelében van.

---

## 🏗️ Architektúra

Négy réteg, a felsőbb réteg csak az alatta lévővel kommunikál:

1. **Megjelenítés:** Streamlit, saját HTML/CSS, tippjáték-logika
2. **Alkalmazáslogika:** `PredictionEngine`, gördülő statisztikák, tippkiértékelés, háttér-frissítő szál
3. **Modellréteg:** Poisson, Elo, logisztikus regresszió, XGBoost (egymástól függetlenül cserélhetők)
4. **Adatkezelés:** `DataLayer`, **DuckDB** (beágyazott, oszlopalapú), szálbiztos hozzáférés, paraméteres SQL

### Adatforrások
| Forrás | Tartalom |
|--------|----------|
| football-data.co.uk (CSV) | Eredmények és lövések 2010/11-től, tartalék élő forrás |
| football-data.org (API) | Az aktuális szezon lejátszott meccsei (hiba esetén automatikus váltás CSV-re) |
| Understat | Várható gólok (xG) 2014-től |

A csapatnevek egységesítése (`TEAM_NAME_MAPPING`), a dátumok normalizálása és a tranzakciós írás visszagörgetéssel biztosítja az adatminőséget. A gördülő statisztikák memóriabeli gyorsítótára (`RollingStatsCache`) a tanítási időt ~20–30 percről **1–2 percre** csökkentette (≈26 000 SQL-hívás helyett egyetlen tömeges lekérdezés).

---

## 🛠️ Technológiai stack

**Python** · **Streamlit** · **DuckDB** · **pandas / NumPy** · **scikit-learn** · **XGBoost** · **SciPy** (SLSQP, kalibráció) · saját HTML/CSS

---

## 📁 Projektstruktúra

```
├── app.py                  # Streamlit alkalmazás, fülek, állapotkezelés
├── view/ui_components.py   # Egyedi HTML/CSS komponensek
├── predictor.py            # PredictionEngine, hibrid keverés, kiegészítő piacok
├── database.py             # DataLayer: DuckDB, letöltés, xG-szinkron, tabella
├── models/                 # Poisson, Elo, logisztikus regresszió, XGBoost
├── src/
│   ├── competition.py      # Tippek pontozása, Ember vs. Gép
│   └── team_stats.py       # Gördülő statisztikák, feljutók alapértékei
├── data/                   # Szezononkénti CSV fájlok
└── requirements.txt
```

> Ellenőrizd, hogy a fájlnevek egyeznek a repóval.

---

## 🚀 Telepítés és futtatás (Windows)

```powershell
# 1. Virtuális környezet
python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\venv\Scripts\activate

# 2. Függőségek
pip install -r requirements.txt
```

**Első indítás (kötelező):** adatletöltés, xG-szinkron, Elo-történet, modellek betanítása és hibrid súlyok optimalizálása:

```powershell
python -c "from database import DataLayer; db=DataLayer(); db.update_data(force=True); from predictor import PredictionEngine; pe=PredictionEngine(db); pe.optimize_hybrid_weights()"
```

**Alkalmazás indítása:**

```powershell
streamlit run app.py
```

Megnyílik a `http://localhost:8501` címen.

---

## 🔐 Admin felület és biztonság

Az oldalsáv alján, jelszóval védve érhető el. A jelszó **környezeti változóból vagy secrets fájlból** jön, összehasonlítása időállandó függvénnyel történik, és ha nincs beállítva, az admin belépés tiltott. A további védelmek: paraméteres SQL (SQL-injektálás ellen), zárolt adatbázis-hozzáférés, tartalék adatforrások.

---

## 🔭 Továbbfejlesztési lehetőségek

- Mélytanulási modellek (RNN/LSTM) a formaingadozás pontosabb követésére
- Játékosspecifikus adatok (sérülések, eltiltások) bevonása
- Szignifikanciateszt a hibrid és az egyéni modellek összehasonlításához
- Többfelhasználós működés (tippek külön adatbázistáblában)

---

## ⚠️ Felelősségkizárás

Oktatási és portfólió célú projekt. Az előrejelzések valószínűségi becslések, nem fogadási tanácsok.

---

## 👤 Szerző

**Stanka Gergő Balázs** – Gazdaságinformatikus BSc, Széchenyi István Egyetem
[GitHub](https://github.com/...) · [LinkedIn](https://linkedin.com/in/...) · stanka.gergo@gmail.com
