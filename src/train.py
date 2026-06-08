import pandas as pd
import numpy as np
import logging
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, log_loss, confusion_matrix, f1_score
import joblib
import config

# Loglama kurulumu
logger = logging.getLogger(__name__)

def train_model():
    logger.info("Modelleme (Training) aşaması ve Hiperparametre Optimizasyonu başlatılıyor...")
    df = pd.read_csv(config.FEATURES_DATA)
    
    feature_cols = [
        'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
        'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv',
        'tournament_weight', 'is_neutral'
    ]
    target_col = 'match_result'
    
    X = df[feature_cols].fillna(0)
    y = df[target_col]
    
    # Hiperparametre Uzayı
    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'class_weight': ['balanced', 'balanced_subsample']
    }
    
    # Zaman serisi validasyonu
    tscv = TimeSeriesSplit(n_splits=3)
    
    # RandomizedSearch ile en iyi parametreleri ara
    model = RandomForestClassifier(random_state=config.RANDOM_STATE)
    random_search = RandomizedSearchCV(
        model, param_distributions=param_dist, n_iter=10, 
        cv=tscv, scoring='f1_macro', n_jobs=-1, verbose=1
    )
    
    random_search.fit(X, y)
    best_model = random_search.best_estimator_
    
    logger.info(f"En iyi parametreler: {random_search.best_params_}")
    
    # Nihai Test
    split_idx = int(len(X) * 0.8)
    X_test = X.iloc[split_idx:]
    y_test = y.iloc[split_idx:]
    
    y_pred = best_model.predict(X_test)
    
    logger.info("\n--- 📊 FİNAL MODEL KARNESİ ---")
    logger.info(f"Accuracy: %{accuracy_score(y_test, y_pred) * 100:.2f}")
    
    joblib.dump(best_model, config.MATCH_MODEL)
    logger.info(f"🧠 Optimize edilmiş model kaydedildi: {config.MATCH_MODEL}")
    
    return True