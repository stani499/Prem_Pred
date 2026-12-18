# ⚽ Premier League Predikciós Rendszer – Ember vs. Gép

Automatizált, adatvezérelt webalkalmazás az angol **Premier League** mérkőzéseinek előrejelzésére. Klasszikus statisztikai és gépi tanulási modellek hibrid ötvözetével becsüli a **hazai / döntetlen / vendég** kimenetelek valószínűségét, a **pontos végeredményt** és a **BTTS** (mindkét csapat szerez gólt) piacot, majd mindezt egy játékosított felületen mutatja be, ahol a felhasználó tippjátékban mérheti össze magát a modellekkel.

> 🎓 A projekt a **Széchenyi István Egyetem** Gazdaságinformatikus BSc szakán készült **szakdolgozat** gyakorlati része (2026): *Prediktív modell fejlesztése az angol Premier League mérkőzéseinek előrejelzéséhez*.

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

Az SLSQP által talált hibrid súlyok: **logisztikus regresszió 73,46%**, **Poisson 23,29%**, **XGBoost 3,24%**. (Forrás: `models/saved/hybrid_eval_metrics.json`.)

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
├── predictor.py            # PredictionEngine, hibrid keverés, kiegészítő piacok
├── database.py             # DataLayer: DuckDB, letöltés, xG-szinkron, tabella
├── models/
│   ├── elo.py              # Elo-értékszám
│   ├── poisson.py          # Poisson + Dixon-Coles
│   ├── logistic.py         # Logisztikus regresszió
│   ├── xgboost.py          # XGBoost + hőmérséklet-kalibráció
│   └── saved/              # A szakdolgozatban használt betanított modellek (lásd lent)
├── src/
│   ├── competition.py      # Tippek pontozása, Ember vs. Gép
│   └── team_stats.py       # Gördülő statisztikák, feljutók alapértékei
├── view/
│   ├── ui_components.py    # Egyedi HTML/CSS komponensek
│   └── style.css
├── data/                   # Szezononkénti CSV fájlok, fixtures_2627.json
├── kepek/                  # Logók, háttérképek
└── requirements.txt
```

> A `models/xgboost.py` neve megegyezik az `xgboost` könyvtáréval, ezért az alkalmazást és a parancsokat mindig a **repó gyökeréből** kell indítani, a `models/` mappából nem.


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

Linux/macOS rendszeren az aktiválás: `source venv/bin/activate`.

**Opcionális környezeti változók** (vagy `.streamlit/secrets.toml`):

```powershell
$env:FOOTBALL_DATA_API_KEY = "<kulcs>"   # football-data.org; nélküle az élő szezon a CSV-tartalék forrásból töltődik
$env:ADMIN_PASSWORD        = "<jelszó>"  # nélküle az admin belépés tiltott
```

Az adatbázis (`data/premier_league.db`) **nem része a repónak**, az első indításkor jön létre a `data/` mappában lévő CSV-kből, az API-ból és az Understatból. Ehhez internetkapcsolat kell.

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

## 📎 Kapcsolat a szakdolgozattal és a mentett modellek

A `models/saved/` mappa a szakdolgozat elkészítésekor betanított állapotot tartalmazza, így az alkalmazás újratanítás nélkül is elindul, és a dolgozat eredményei ellenőrizhetők.

| Fájl | Tartalom |
|------|----------|
| `hybrid_eval_metrics.json` | A dolgozat 5. táblázatának forrása: 614 meccses, érintetlen teszthalmaz, mind a négy modell mérőszámai és a hibrid súlyok |
| `hybrid_weights.pkl` | Hibrid súlyok (XGBoost, logisztikus, Poisson sorrendben): 0,0324 / 0,7346 / 0,2329 |
| `xgb_model.json`, `scaler.pkl`, `xgb_temp.pkl` | XGBoost modell, jellemző-skálázó és a kalibrációs hőmérséklet (1,12) |
| `logistic_model.pkl`, `logistic_scaler.pkl` | Logisztikus regresszió és skálázója |

**Újratanítás felülírja ezeket.** Az automatikus frissítés (az első futás az indítás után 2 perccel, utána 6 óránként, ha új meccs érkezett) és az admin felület újratanítási funkciói a mappa tartalmát újragenerálják, a mérési eredmények pedig új adatokkal eltérhetnek. Ilyenkor további mérési fájlok (`logistic_eval_metrics.json`, `xgb_eval_metrics.json`) is létrejönnek, amelyek egy másik, egyszeri hold-out mérésből származnak, és nem azonosak a dolgozat számaival. A dolgozat állapota a repó eredeti, commitolt fájljaival állítható vissza.

A fájlok betöltéséhez a `requirements.txt` szerinti könyvtárverziók ajánlottak. Eltérő verziónál a betöltés hibázhat, ilyenkor az első indítási parancs újragenerálja a modelleket.

### Implementációs részletek, amelyek a dolgozatban nem szerepelnek

- **Hibrid súlyok kiválasztása:** az SLSQP-illesztést egy időbeli keresztvalidáció előzi meg. Az illesztett súlyok csak akkor kerülnek használatba, ha a validáción legalább 0,0005 log loss-szal jobbak az egyenlő (1/3–1/3–1/3) súlyú átlagnál, különben az egyenlő súlyok maradnak (`SELECT_MARGIN` a `predictor.py`-ban). A dolgozatban közölt súlyok az illesztett változatot jelentik. Ha nincs mentett súlyfájl, az alapérték 0,30 (XGBoost) / 0,55 (logisztikus) / 0,15 (Poisson).
- **XGBoost-kalibráció:** a hőmérséklet keresése az 1,0–1,5 tartományban fut, de az eredmény legalább 1,12 (`MIN_TEMPERATURE`). A mentett modellben a hőmérséklet pontosan ez az alsó korlát. A tanítás emellett exponenciális időbeli súlyozást használ (`HALF_LIFE = 1500` meccs).
- **Poisson-modell:** a Dixon-Coles ρ (−0,18) és az időbeli csillapítás α (0,0035) rögzített konstans, nincs becsülve. Negatív ρ mellett a 0-0 és az 1-1 eredmény valószínűsége nő, az 1-0 és a 0-1 csökken.
- **Elo:** kezdőérték 1500 (az első szezon csapatai) és 1380 (feljutók), K = 20. Ha egy csapat egy szezonnál hosszabb kihagyás után tér vissza, 150 pontot veszít, de legfeljebb 1380-ig esik.
- **Játéktesztelés:** az admin felületen a „+50 Kredit (Teszt)” gomb csak tesztelési célt szolgál.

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
