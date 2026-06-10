import pandas as pd
import numpy as np
import logging
from lightgbm import LGBMClassifier
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report
import joblib
import config
import os

logger = logging.getLogger(__name__)

def train_model():
    logger.info("Modelleme (Training) aşaması ve Çoklu LightGBM Optimizasyonu başlatılıyor...")
    
    try:
        df = pd.read_csv(config.FEATURES_DATA)
        
        feature_cols = [
            'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
            'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv',
            'tournament_weight', 'is_neutral', 'h2h_adv', 'home_elo', 'away_elo'
        ]
        
        X = df[feature_cols].fillna(0)
        
        # 🛡️ SIZINTI KALKANI: Kronolojik Ayırma (X için)
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        
        # 🚀 3 FARKLI İDDAA PAZARI VE MODEL DOSYALARI
        targets = {
            'match_result': 'models/match_result.pkl', # 1X2 Taraf Bahsi
            'over_25': 'models/over_25.pkl',           # 2.5 Alt/Üst
            'btts': 'models/btts.pkl'                  # KG Var/Yok
        }
        
        param_dist = {
            'n_estimators': [100, 200],
            'max_depth': [5, 10, 15],
            'learning_rate': [0.01, 0.05, 0.1],
            'num_leaves': [31, 50],
            'class_weight': ['balanced', None]
        }
        
        tscv = TimeSeriesSplit(n_splits=3)
        os.makedirs('models', exist_ok=True)
        
        # Her bir pazar için ayrı ayrı LightGBM eğitiyoruz
        for target_col, model_path in targets.items():
            logger.info(f"\n==================================================")
            logger.info(f"🎯 HEDEF PAZAR EĞİTİLİYOR: {target_col.upper()}")
            logger.info(f"==================================================")
            
            y = df[target_col]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            model = LGBMClassifier(random_state=config.RANDOM_STATE, verbose=-1)
            
            random_search = RandomizedSearchCV(
                model, param_distributions=param_dist, n_iter=5, # Optimizasyon hızı için 5 iterasyon
                cv=tscv, scoring='f1_macro', n_jobs=-1,
                random_state=config.RANDOM_STATE
            )
            
            random_search.fit(X_train, y_train)
            best_model = random_search.best_estimator_
            
            y_pred = best_model.predict(X_test)
            acc = accuracy_score(y_test, y_pred) * 100
            
            logger.info(f"✅ {target_col.upper()} Gerçek İsabet Oranı: %{acc:.2f}")
            logger.info(f"Sınıflandırma Raporu:\n{classification_report(y_test, y_pred)}")
            
            joblib.dump(best_model, model_path)
            logger.info(f"🧠 Model kaydedildi: {model_path}\n")
        
        logger.info("🏆 TÜM MODELLERİN EĞİTİMİ BAŞARIYLA TAMAMLANDI!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Model eğitimi sırasında kritik hata oluştu: {str(e)}")
        return False

if __name__ == "__main__":
    train_model()