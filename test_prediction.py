from database import DataLayer
from models.poisson import PoissonModel
from models.logistic import LogisticModel
import datetime

# 1. Adatbázis és Modellek inicializálása
db = DataLayer()
poisson_model = PoissonModel(db)
log_model = LogisticModel(db)

# 2. A Logisztikus modellt BE KELL TANÍTANI (ez összeszedi a múltbeli adatokat)
print("Logisztikus regresszió tanítása folyamatban...")
log_model.train() 

# 3. Tesztelés egy konkrét meccsel
home_team = "Arsenal"
away_team = "West Ham"

print("\n" + "="*50)
print(f" ELŐREJELZÉS ÖSSZEHASONLÍTÁSA: {home_team} vs {away_team}")
print("="*50)

# --- POISSON EREDMÉNY ---
p_res = poisson_model.calculate(home_team, away_team, mode='avg_goals')
if p_res:
    print(f"\n[ POISSON MODELL ]")
    print(f" Várható gólok: {p_res['home_exp']} - {p_res['away_exp']}")
    print(f" Esélyek: H: {p_res['home_win_prob']}% | D: {p_res['draw_prob']}% | V: {p_res['away_win_prob']}%")

# --- LOGISZTIKUS REGRESSZIÓ EREDMÉNY ---
l_res = log_model.predict(home_team, away_team)
if l_res:
    print(f"\n[ LOGISZTIKUS REGRESSZIÓ ]")
    print(f" Esélyek: H: {l_res['home_win']}% | D: {l_res['draw']}% | V: {l_res['away_win']}%")

print("\n" + "="*50)