import pandas as pd
import numpy as np
import sys
from pathlib import Path

import config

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

    print("Takımların Zenginleştirilmiş Genel ve İç/Dış Saha Form Yapıları hesaplanıyor...")

    # 2. Vektörel Ayrıştırma (Ev ve Deplasman)
    home_df = df[['match_id', 'date', 'home_team', 'home_score', 'away_score', 'match_result', 'is_neutral']].copy()
    home_df.rename(columns={'home_team': 'team', 'home_score': 'gf', 'away_score': 'ga'}, inplace=True)
    home_df['points'] = home_df['match_result'].map({1: 3, 0: 1, 2: 0})
    home_df['is_home_side'] = 1  # Maçı ev sahibi olarak oynadı

    away_df = df[['match_id', 'date', 'away_team', 'away_score', 'home_score', 'match_result', 'is_neutral']].copy()
    away_df.rename(columns={'away_team': 'team', 'away_score': 'gf', 'ga_score': 'home_score', 'home_score': 'ga'}, inplace=True)
    away_df['points'] = away_df['match_result'].map({2: 3, 0: 1, 1: 0})
    away_df['is_home_side'] = 0  # Maçı deplasman olarak oynadı

    # Birleştir ve sırala
    team_df = pd.concat([home_df, away_df]).sort_values(by=['date', 'match_id'])
    team_df['gd'] = team_df['gf'] - team_df['ga']

    # 3. Genel Form Hesaplamaları (Son 5 Maç - Sızıntısız)
    w_5 = config.WINDOW_SIZE
    def roll_general(col):
        return team_df.groupby('team')[col].transform(lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean())

    team_df['rolling_gf'] = roll_general('gf')
    team_df['rolling_ga'] = roll_general('ga')
    team_df['rolling_gd'] = roll_general('gd')
    team_df['rolling_pts'] = roll_general('points')

    # 4. Yakın Dönem Form Hesaplamaları (Son 3 Maç Momentum - Rehber: Adım 2.2 Çözümü)
    w_3 = 3
    team_df['short_rolling_pts'] = team_df.groupby('team')['points'].transform(
        lambda x: x.rolling(window=w_3, min_periods=1, closed='left').mean()
    )

    # 5. Saha Avantajı Formu (Nötr olmayan maçlarda Ev/Deplasman performansı - Rehber: Adım 2.2 Çözümü)
    # Takımların sadece Ev Sahibi olduğu ve Nötr olmayan eski maçlarına bakıyoruz
    team_df['home_advantage_stat'] = team_df[(team_df['is_home_side'] == 1) & (team_df['is_neutral'] == 0)].groupby('team')['gd'].transform(
        lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean()
    )
    # Sadece Deplasman olduğu maçlardaki gol farkı trendi
    team_df['away_advantage_stat'] = team_df[(team_df['is_home_side'] == 0) & (team_df['is_neutral'] == 0)].groupby('team')['gd'].transform(
        lambda x: x.rolling(window=w_5, min_periods=1, closed='left').mean()
    )

    # Rehber: Adım 2.3 Çözümü - Körü körüne fillna(0) yerine mantıklı başlangıç değerleri (imputasyon)
    fill_cols = ['rolling_gf', 'rolling_ga', 'rolling_gd', 'rolling_pts', 'short_rolling_pts', 'home_advantage_stat', 'away_advantage_stat']
    for col in fill_cols:
        # Geçmişi olmayan (ilk kez maça çıkan) takımlara o sütunun tarihsel medyanını ata, 0 verip cezalandırma!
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

    # Ev ve Deplasman özellikleri için ayrı ayrı gruplardan merge ettiğimiz için saha verileri bozulmaz, çakışanları ffill ile toparlarız
    home_feats = home_feats.dropna(subset=['home_adv']).ffill().bfill()
    away_feats = away_feats.dropna(subset=['away_adv']).ffill().bfill()

    df = df.merge(home_feats, on=['match_id', 'home_team'], how='left')
    df = df.merge(away_feats, on=['match_id', 'away_team'], how='left')
    
    # Madde 2 Çözümü: Takımlar arası veri sızmasını engellemek için ffill yerine güvenli medyan dolgusu
    fill_cols = [
        'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
        'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv'
    ]
    for col in fill_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    df = df.drop(columns=['match_id'])
    df.to_csv(config.FEATURES_DATA, index=False)
    print(f"Zenginleştirilmiş Özellikler başarıyla kaydedildi: {config.FEATURES_DATA}")
    
    return df

if __name__ == "__main__":
    create_features()
    