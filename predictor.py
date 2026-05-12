from models.poisson import PoissonModel
# Ide jönnek majd a további importok:
# from models.ml_models import MLModelManager 

class PredictionEngine:
    def __init__(self, db):
        """
        A központi vezérlőegység, amely koordinálja a különböző 
        predikciós algoritmusokat.
        """
        self.db = db
        # Példányosítjuk a matematikai modellt
        self.poisson = PoissonModel(db)
        
        # Itt töltenénk be az AI modelleket is:
        # self.ml_manager = MLModelManager(db)

    def get_prediction(self, home_team, away_team, algorithm='Poisson (Matematikai)', mode='avg_goals'):
        """
        Ez a fő bemeneti pont a UI (Streamlit) számára.
        Visszaad egy egységes formátumú eredményt, függetlenül attól, 
        melyik algoritmus futott a háttérben.
        """
        
        # 1. Algoritmus kiválasztása
        if algorithm == 'Poisson (Matematikai)':
            result = self.poisson.calculate(home_team, away_team, mode)
            
        elif algorithm == 'Logisztikus Regresszió':
            # Ez még fejlesztés alatt, egyelőre üres választ adunk
            result = self._get_empty_result()
            
        elif algorithm == 'XGBoost (AI)':
            # Ez is fejlesztés alatt
            result = self._get_empty_result()
            
        else:
            return None

        return result

    def _get_empty_result(self):
        """Segédfüggvény a még el nem készült modellekhez."""
        return {
            'home_exp': 0.0, 'away_exp': 0.0,
            'home_win_prob': 0.0, 'draw_prob': 0.0, 'away_win_prob': 0.0,
            'matrix': None
        }