import pandas as pd
import joblib
import sys
from pathlib import Path

# Kök dizindeki config.py'a ulaşabilmek için yolu ekliyoruz
import config

def get_latest_form(team_name, df):
    """
    Takımın oynadığı en son maçı bulup formunu çeker.
    Takım yoksa, "Global Ortalamaları" (Ligin genel dinamiğini) döndürür.
    """
    team_matches = df[(df['home_team'] == team_name) | (df['away_team'] == team_name)]
    
    if team_matches.empty:
        print(f"⚠️ UYARI: '{team_name}' veri setinde yok! Makine global ortalamaları kullanıyor.")
        return {
            'gf': df['home_rolling_gf'].mean(),
            'ga': df['home_rolling_ga'].mean(),
            'gd': df['home_rolling_gd'].mean(),
            'pts': df['home_rolling_pts'].mean(),
            'short_pts': df['home_short_pts'].mean(),
            'adv': df['home_adv'].mean()
        }
    
    last_match = team_matches.iloc[-1]
    
    if last_match['home_team'] == team_name:
        return {
            'gf': last_match['home_rolling_gf'],
            'ga': last_match['home_rolling_ga'],
            'gd': last_match['home_rolling_gd'],
            'pts': last_match['home_rolling_pts'],
            'short_pts': last_match['home_short_pts'],
            'adv': last_match['home_adv']
        }
    else:
        return {
            'gf': last_match['away_rolling_gf'],
            'ga': last_match['away_rolling_ga'],
            'gd': last_match['away_rolling_gd'],
            'pts': last_match['away_rolling_pts'],
            'short_pts': last_match['away_short_pts'],
            'adv': last_match['away_adv']
        }

def predict_match(home_team, away_team, is_neutral=1, tournament_weight=3.0):
    # Madde 3 Çözümü: Takım isimlerini temizle ve baş harflerini büyüt (Title Case)
    home_team = str(home_team).strip().title()
    away_team = str(away_team).strip().title()
    
    print(f"Veriler toplanıyor: {home_team} vs {away_team}...")
    
    # ... (kodun geri kalanı aynı şekilde devam ediyor)
    
    try:
        model = joblib.load(config.MATCH_MODEL)
        df = pd.read_csv(config.FEATURES_DATA)
    except FileNotFoundError:
        print("Hata: Model veya özellik verisi bulunamadı! Önce train.py çalıştırılmalı.")
        return

    h_form = get_latest_form(home_team, df)
    a_form = get_latest_form(away_team, df)
    
    # Modelin eğitimde gördüğü 14 özellik (Birebir aynı sıra)
    feature_cols = [
        'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
        'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv',
        'tournament_weight', 'is_neutral'
    ]
    
    features_df = pd.DataFrame([[
        h_form['gf'], h_form['ga'], h_form['gd'], h_form['pts'], h_form['short_pts'], h_form['adv'],
        a_form['gf'], a_form['ga'], a_form['gd'], a_form['pts'], a_form['short_pts'], a_form['adv'],
        tournament_weight, is_neutral
    ]], columns=feature_cols)
    
    probs = model.predict_proba(features_df)[0]
    classes = model.classes_
    prob_dict = dict(zip(classes, probs))
    
    print("\n" + "="*40)
    print(f"🔮 YAPAY ZEKA TAHMİNİ: {home_team} vs {away_team}")
    print("="*40)
    print(f"Ev Sahibi ({home_team}) Kazanır : %{prob_dict.get(1, 0)*100:.1f}")
    print(f"Beraberlik Biter           : %{prob_dict.get(0, 0)*100:.1f}")
    print(f"Deplasman ({away_team}) Kazanır : %{prob_dict.get(2, 0)*100:.1f}")
    print("="*40)

if __name__ == "__main__":
    predict_match("Turkey", "Portugal", is_neutral=1, tournament_weight=3.0)