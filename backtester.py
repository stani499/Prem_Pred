import os
import argparse
import pandas as pd
from datetime import datetime

# Importáljuk az adatbázist és a prediktort a meglévő projektből
from database import DataLayer
from predictor import PredictionEngine

# Színek a szebb terminál kimenethez
G = '\033[92m'  # Zöld
R = '\033[91m'  # Piros
Y = '\033[93m'  # Sárga
C = '\033[96m'  # Cián
W = '\033[0m'   # Alap (Fehér)

def run_backtest(season, algo, limit=None):
    print(f"\n{C}{'='*65}{W}")
    print(f"{C}🧪 PREMIER LEAGUE BACKTESTER INDÍTÁSA{W}")
    print(f"{C}Szezon:{W} {season}  |  {C}Modell:{W} {algo}")
    print(f"{C}{'='*65}{W}\n")
    
    # Inicializáljuk a már meglévő adatbázist és modellt
    db = DataLayer()
    predictor = PredictionEngine(db)
    
    # Lekérdezzük a meccseket (kronológiai sorrendben)
    query = "SELECT Date, HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches WHERE Season = ? ORDER BY Date ASC"
    df = db.execute_query(query, [season])
    
    if df.empty:
        print(f"{R}❌ Nincs adat a {season} szezonhoz. Ellenőrizd az adatbázist!{W}")
        return

    if limit:
        df = df.head(limit)
        print(f"{Y}⚠️ Figyelem: A tesztelés korlátozva az első {limit} mérkőzésre.{W}\n")
        
    total = len(df)
    correct_1x2 = 0
    correct_exact = 0
    results_list = []
    
    # Fejléc kiírása
    print(f"{'Dátum':<12} | {'Mérkőzés':<30} | {'Valós':<7} | {'Tipp':<7} | {'Eredmény'}")
    print("-" * 75)
    
    for i, row in df.iterrows():
        date_str = str(row['Date']).split(' ')[0]
        home = row['HomeTeam']
        away = row['AwayTeam']
        real_ftr = row['FTR']
        real_score = f"{int(row['FTHG'])}-{int(row['FTAG'])}"
        
        try:
            # A prediction_date paraméter biztosítja, hogy NINCS adatszivárgás (data leakage)
            res = predictor.get_prediction(home, away, algorithm=algo, mode='avg_goals', prediction_date=date_str)
        except Exception as e:
            print(f"{R}Hiba a predikciónál ({home} vs {away}): {e}{W}")
            continue
            
        if not res:
            continue
            
        # Döntési logika – megegyezik az app.py computer_pick() függvényével
        h = res['home_win_prob']
        d = res['draw_prob']
        a = res['away_win_prob']

        p = {'H': h, 'D': d, 'A': a}
        pred_ftr = max(p, key=p.get)
            
        # 2. Pontos Eredmény kinyerése
        pred_score = "N/A"
        if res.get("extended") and res["extended"].get("top_scores"):
            pred_score = res["extended"]["top_scores"][0]["score"]
            
        # Siker ellenőrzés
        is_correct = pred_ftr == real_ftr
        if is_correct:
            correct_1x2 += 1
            
        if pred_score == real_score:
            correct_exact += 1
            
        # Vizuális jelzés a konzolon
        if is_correct:
            mark = f"{G}✅ Eltalálva{W}"
        else:
            mark = f"{R}❌ Tévesztve{W}"
            
        match_str = f"{home} - {away}"
        print(f"{date_str:<12} | {match_str:<30} | {real_ftr:<7} | {pred_ftr:<7} | {mark}")
        
        results_list.append({
            "Date": date_str,
            "Home": home,
            "Away": away,
            "Real_FTR": real_ftr,
            "Pred_FTR": pred_ftr,
            "Real_Score": real_score,
            "Pred_Score": pred_score,
            "Home_Win_Prob": round(res['home_win_prob'], 3),
            "Draw_Prob": round(res['draw_prob'], 3),
            "Away_Win_Prob": round(res['away_win_prob'], 3),
            "Correct_1X2": int(is_correct),
            "Correct_Score": int(pred_score == real_score)
        })
        
    # --- KIÉRTÉKELÉS ÉS EXPORTÁLÁS ---
    acc_1x2 = (correct_1x2 / total) * 100
    acc_exact = (correct_exact / total) * 100
    
    print(f"\n{C}{'='*65}{W}")
    print(f"{Y}📊 BACKTEST ÖSSZEGZÉS ({total} mérkőzés){W}")
    print(f"{C}{'='*65}{W}")
    print(f"Végkimenetel (1X2) pontosság : {G if acc_1x2 > 50 else R}{acc_1x2:.2f}%{W} ({correct_1x2}/{total})")
    print(f"Pontos végeredmény pontosság : {G if acc_exact > 8 else R}{acc_exact:.2f}%{W} ({correct_exact}/{total})")
    
    # ── MENTÉS AZ EXPORTS MAPPÁBA (Modelanként külön fájl) ──
    output_dir = "exports"
    os.makedirs(output_dir, exist_ok=True)
    
    safe_algo = algo.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "-")
    safe_season = season.replace("/", "-")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    filename = os.path.join(output_dir, f"backtest_{safe_algo}_{safe_season}_{timestamp}.csv")
    
    res_df = pd.DataFrame(results_list)
    res_df.to_csv(filename, index=False, encoding='utf-8')
    print(f"\n{G}💾 Részletes CSV adathalmaz kimentve ide: {filename}{W}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Premier League Modell Backtester")
    parser.add_argument('--season', type=str, default="2024/2025", help="Tesztelendő szezon (pl. 2024/2025)")
    parser.add_argument('--algo', type=str, default="Hibrid (Profi)", help="Algoritmus neve (pl. XGBoost, Poisson, Hibrid (Profi))")
    parser.add_argument('--limit', type=int, default=None, help="Mérkőzések számának korlátozása (teszteléshez)")
    
    args = parser.parse_args()
    run_backtest(season=args.season, algo=args.algo, limit=args.limit)