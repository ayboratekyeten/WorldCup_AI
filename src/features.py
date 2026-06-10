import pandas as pd
import numpy as np
import logging
import os
import joblib
import config

logger = logging.getLogger(__name__)

def create_features():
    print("Özellik Mühendisliği (Feature Engineering) başlatılıyor...")
    
    try:
        df = pd.read_csv(config.CLEAN_DATA)
    except FileNotFoundError:
        print(f"Hata: {config.CLEAN_DATA} bulunamadı.")
        return None

    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by='date').reset_index(drop=True)
    df['match_id'] = df.index

    # 1. Maç Sonuçlarını Hesapla
    def get_match_result(row):
        if row['home_score'] > row['away_score']: return 1
        elif row['home_score'] == row['away_score']: return 0
        else: return 2
    df['match_result'] = df.apply(get_match_result, axis=1)
    # 🚀 YENİ İDDAA PAZARLARI (ALT/ÜST & KG VAR/YOK)
    df['total_goals'] = df['home_score'] + df['away_score']
    df['over_25'] = (df['total_goals'] > 2).astype(int) # 2.5 Üst ise 1, Alt ise 0
    df['btts'] = ((df['home_score'] > 0) & (df['away_score'] > 0)).astype(int) # Karşılıklı Gol Var ise 1, Yoksa 0

    # 🚀 H2H ALGORİTMASI ARTIK DOĞRUDAN PIPELINE İÇİNDE AKTİF
    logger.info("Takımların İkili Rekabet (H2H) ve Dinamik ELO Puanları hesaplanıyor...")
    h2h_adv = []
    h2h_history = {}
    
    elo_dict = {}
    INITIAL_ELO = 1500
    K_FACTOR = 30 # ELO K-Faktörü
    
    home_elo_before = []
    away_elo_before = []
    
    for idx, row in df.iterrows():
        t1 = row['home_team']
        t2 = row['away_team']
        matchup_key = tuple(sorted([str(t1), str(t2)]))
        
        # --- H2H GEÇMİŞİ ---
        if matchup_key not in h2h_history:
            h2h_history[matchup_key] = {t1: 0, t2: 0}
        
        home_past_goals = h2h_history[matchup_key][t1]
        away_past_goals = h2h_history[matchup_key][t2]
        h2h_adv.append(home_past_goals - away_past_goals)
        
        # --- ELO BAŞLANGIÇ ---
        if t1 not in elo_dict: elo_dict[t1] = INITIAL_ELO
        if t2 not in elo_dict: elo_dict[t2] = INITIAL_ELO
        
        r1 = elo_dict[t1]
        r2 = elo_dict[t2]
        
        # Oynanacak bu maçtan ÖNCEKİ güçleri matrise yazıyoruz (Sızıntı kalkanı)
        home_elo_before.append(r1)
        away_elo_before.append(r2)
        
        # --- ELO GÜNCELLEMESİ (MAÇ SONRASI) ---
        # 1. Beklenen İhtimal Hesaplaması
        we1 = 1 / (10 ** ((r2 - r1) / 400) + 1)
        we2 = 1 / (10 ** ((r1 - r2) / 400) + 1)
        
        # 2. Gerçek Sonuç Skoru (W)
        if row['match_result'] == 1:
            w1, w2 = 1, 0
        elif row['match_result'] == 0:
            w1, w2 = 0.5, 0.5
        else:
            w1, w2 = 0, 1
            
        # 3. Dinamik K-Faktörü (Turnuva ne kadar önemliyse değişim o kadar büyük olur)
        dynamic_k = K_FACTOR * row.get('tournament_weight', 1.0)
        
        # 4. Yeni Güçleri Kaydet
        elo_dict[t1] = r1 + dynamic_k * (w1 - we1)
        elo_dict[t2] = r2 + dynamic_k * (w2 - we2)
        
        # H2H Sonrası Güncelleme
        h2h_history[matchup_key][t1] += row['home_score']
        h2h_history[matchup_key][t2] += row['away_score']

    df['h2h_adv'] = h2h_adv
    df['home_elo'] = home_elo_before
    df['away_elo'] = away_elo_before
    
    # ELO Sözlüğünü modeller klasörüne kaydet ki predictor anlık güçleri bilebilsin
    # MODEL_DIR değil, MODELS_DIR olmalı.
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    joblib.dump(elo_dict, f"{config.MODELS_DIR}/elo_dict.pkl")

    print("Takımların Zenginleştirilmiş Genel ve İç/Dış Saha Form Yapıları hesaplanıyor...")

    # 2. Vektörel Ayrıştırma (Ev ve Deplasman)
    home_df = df[['match_id', 'date', 'home_team', 'home_score', 'away_score', 'match_result', 'is_neutral']].copy()
    home_df.rename(columns={'home_team': 'team', 'home_score': 'gf', 'away_score': 'ga'}, inplace=True)
    home_df['points'] = home_df['match_result'].map({1: 3, 0: 1, 2: 0})
    home_df['is_home_side'] = 1 

    away_df = df[['match_id', 'date', 'away_team', 'away_score', 'home_score', 'match_result', 'is_neutral']].copy()
    away_df.rename(columns={'away_team': 'team', 'away_score': 'gf', 'home_score': 'ga'}, inplace=True)
    away_df['points'] = away_df['match_result'].map({2: 3, 0: 1, 1: 0})
    away_df['is_home_side'] = 0 

    # Birleştir ve sırala
    team_df = pd.concat([home_df, away_df]).sort_values(by=['date', 'match_id'])
    team_df['gd'] = team_df['gf'] - team_df['ga']

    # 3. Genel Form Hesaplamaları (Son 5 Maç)
    w_5 = config.WINDOW_SIZE
    def roll_general(col):
        return team_df.groupby('team')[col].transform(lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean())

    team_df['rolling_gf'] = roll_general('gf')
    team_df['rolling_ga'] = roll_general('ga')
    team_df['rolling_gd'] = roll_general('gd')
    team_df['rolling_pts'] = roll_general('points')

    # 4. Yakın Dönem Form Hesaplamaları (Son 3 Maç Momentum)
    w_3 = 3
    team_df['short_rolling_pts'] = team_df.groupby('team')['points'].transform(
        lambda x: x.rolling(window=w_3, min_periods=1, closed='left').mean()
    )

    # 5. Saha Avantajı Formu
    team_df['home_advantage_stat'] = team_df[(team_df['is_home_side'] == 1) & (team_df['is_neutral'] == 0)].groupby('team')['gd'].transform(
        lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean()
    )
    team_df['away_advantage_stat'] = team_df[(team_df['is_home_side'] == 0) & (team_df['is_neutral'] == 0)].groupby('team')['gd'].transform(
        lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean()
    )

    fill_cols = ['rolling_gf', 'rolling_ga', 'rolling_gd', 'rolling_pts', 'short_rolling_pts', 'home_advantage_stat', 'away_advantage_stat']
    for col in fill_cols:
        team_df[col] = team_df[col].fillna(team_df[col].median())

    # 6. Verileri Ana Tabloya Yapıştır
    home_feats = team_df[['match_id', 'team', 'rolling_gf', 'rolling_ga', 'rolling_gd', 'rolling_pts', 'short_rolling_pts', 'home_advantage_stat']].rename(
        columns={'team': 'home_team', 'rolling_gf': 'home_rolling_gf', 'rolling_ga': 'home_rolling_ga', 
                 'rolling_gd': 'home_rolling_gd', 'rolling_pts': 'home_rolling_pts', 'short_rolling_pts': 'home_short_pts',
                 'home_advantage_stat': 'home_adv'})
    
    away_feats = team_df[['match_id', 'team', 'rolling_gf', 'rolling_ga', 'rolling_gd', 'rolling_pts', 'short_rolling_pts', 'away_advantage_stat']].rename(
        columns={'team': 'away_team', 'rolling_gf': 'away_rolling_gf', 'rolling_ga': 'away_rolling_ga', 
                 'rolling_gd': 'away_rolling_gd', 'rolling_pts': 'away_rolling_pts', 'short_rolling_pts': 'away_short_pts',
                 'away_advantage_stat': 'away_adv'})

    home_feats = home_feats.dropna(subset=['home_adv']).ffill().bfill()
    away_feats = away_feats.dropna(subset=['away_adv']).ffill().bfill()

    df = df.merge(home_feats, on=['match_id', 'home_team'], how='left')
    df = df.merge(away_feats, on=['match_id', 'away_team'], how='left')
    
    final_fill_cols = [
        'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
        'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv',
        'h2h_adv'
    ]
    
    for col in final_fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    df = df.drop(columns=['match_id'], errors='ignore')
    
    if 'h2h_adv' not in df.columns:
        logger.warning("⚠️ h2h_adv sütunu merge sırasında kaybolmuş! Güvenlik için 0.0 basılıyor.")
        df['h2h_adv'] = 0.0
        
    df.to_csv(config.FEATURES_DATA, index=False)
    return df

if __name__ == "__main__":
    create_features()