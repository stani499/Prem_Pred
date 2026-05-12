from database import DataLayer
from poisson import PoissonPredictor

db = DataLayer()
model = PoissonPredictor(db)

# Próbáljuk ki az Arsenal - West Ham párosítást (Ügyelj a pontos nevekre!)
result = model.predict("Arsenal", "West Ham", mode='avg_goals')

if result:
    print(f"Várható gólok: Arsenal {result['home_exp']} - West Ham {result['away_exp']}")
    print(f"Hazai győzelem: {result['home_win_prob']}%")
    print(f"Döntetlen: {result['draw_prob']}%")
    print(f"Vendég győzelem: {result['away_win_prob']}%")