import pandas as pd
import joblib
import logging
import sys           # 🚀 EKSİK OLAN BUYDU
import difflib
from pathlib import Path
import config

logger = logging.getLogger(__name__)

# ... kodun geri kalanı ...

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
import difflib

# Manuel olarak bildiğimiz kısaltmalar ve yerel isimler
ALIAS_DICT = {
    "usa": "united states",
    "us": "united states",
    "korea republic": "south korea",
    "korea": "south korea",
    "españa": "spain",
    "türkiye": "turkey",
    "turkiye": "turkey",
    "uae": "united arab emirates",
    "dr congo": "congo dr"
}

def standardize_team_name(team_input, valid_teams):
    """Kullanıcının girdiği takımı verisetindeki orijinal formata akıllıca çevirir."""
    team_lower = str(team_input).strip().lower()
    
    # 1. Aşama: Manuel Alias Sözlüğü Kontrolü
    if team_lower in ALIAS_DICT:
        team_lower = ALIAS_DICT[team_lower]
        
    valid_teams_lower = [str(t).lower() for t in valid_teams]
    
    # 2. Aşama: Tam Eşleşme
    if team_lower in valid_teams_lower:
        idx = valid_teams_lower.index(team_lower)
        return valid_teams[idx] # Orijinal büyük/küçük harf formatını döndür
        
    # 3. Aşama: Akıllı Tahmin (Harf hatası yapıldıysa - örn: "Brazzill")
    matches = difflib.get_close_matches(team_lower, valid_teams_lower, n=1, cutoff=0.7)
    if matches:
        idx = valid_teams_lower.index(matches[0])
        logger.info(f"💡 Akıllı Eşleşme: '{team_input}' -> '{valid_teams[idx]}' olarak algılandı.")
        return valid_teams[idx]
        
    # Hiçbir şey bulunamazsa varsayılan olarak geri döndür
    return str(team_input).strip().title()

logger = logging.getLogger(__name__)

def get_latest_form(team_name, df):
    team_matches = df[(df['home_team'] == team_name) | (df['away_team'] == team_name)]
    if team_matches.empty:
        return {'gf': df['home_rolling_gf'].mean(), 'ga': df['home_rolling_ga'].mean(), 'gd': df['home_rolling_gd'].mean(), 'pts': df['home_rolling_pts'].mean(), 'short_pts': df['home_short_pts'].mean(), 'adv': df['home_adv'].mean()}
    
    last_match = team_matches.iloc[-1]
    if last_match['home_team'] == team_name:
        return {'gf': last_match['home_rolling_gf'], 'ga': last_match['home_rolling_ga'], 'gd': last_match['home_rolling_gd'], 'pts': last_match['home_rolling_pts'], 'short_pts': last_match['home_short_pts'], 'adv': last_match['home_adv']}
    else:
        return {'gf': last_match['away_rolling_gf'], 'ga': last_match['away_rolling_ga'], 'gd': last_match['away_rolling_gd'], 'pts': last_match['away_rolling_pts'], 'short_pts': last_match['away_short_pts'], 'adv': last_match['away_adv']}

def get_h2h_adv(home_team, away_team, df):
    matches = df[((df['home_team'] == home_team) & (df['away_team'] == away_team)) | 
                 ((df['home_team'] == away_team) & (df['away_team'] == home_team))]
    if matches.empty:
        return 0.0
    last_match = matches.iloc[-1]
    if 'h2h_adv' not in last_match:
        return 0.0
    if last_match['home_team'] == home_team:
        return last_match['h2h_adv'] + (last_match['home_score'] - last_match['away_score'])
    else:
        return -(last_match['h2h_adv']) + (last_match['away_score'] - last_match['home_score'])

def predict_match(home_team, away_team, is_neutral=1, tournament_weight=3.0, live_h_elo=None, live_a_elo=None, return_shap=False):
    
    try:
        df = pd.read_csv(config.FEATURES_DATA)
        # Tüm geçerli takımların listesini çıkar
        valid_teams = pd.concat([df['home_team'], df['away_team']]).unique().tolist()
        
        # 🚀 Akıllı İsim Standardizasyonu Devrede
        home_team = standardize_team_name(home_team, valid_teams)
        away_team = standardize_team_name(away_team, valid_teams)
        
        logger.info(f"Veriler toplanıyor: {home_team} vs {away_team}...")
    
    
        model = joblib.load(config.MATCH_MODEL)
        df = pd.read_csv(config.FEATURES_DATA)
        
        # ... (get_latest_form ve get_h2h_adv fonksiyonları aynı kalacak)
        h_form = get_latest_form(home_team, df)
        a_form = get_latest_form(away_team, df)
        current_h2h = get_h2h_adv(home_team, away_team, df)
        
        # 🌐 CANLI ELO ENTEGRASYONU (UI'dan gelirse onu kullan, gelmezse PKL'ye dön)
        if live_h_elo is not None and live_a_elo is not None:
            h_elo, a_elo = live_h_elo, live_a_elo
        else:
            try:
                elo_dict = joblib.load('models/elo_dict.pkl')
                h_elo = elo_dict.get(home_team, 1500)
                a_elo = elo_dict.get(away_team, 1500)
            except:
                h_elo, a_elo = 1500, 1500

        # TAM 17 SÜTUN (ELO'LAR EKLENDİ)
        feature_cols = [
            'home_rolling_gf', 'home_rolling_ga', 'home_rolling_gd', 'home_rolling_pts', 'home_short_pts', 'home_adv',
            'away_rolling_gf', 'away_rolling_ga', 'away_rolling_gd', 'away_rolling_pts', 'away_short_pts', 'away_adv',
            'tournament_weight', 'is_neutral', 'h2h_adv', 'home_elo', 'away_elo'
        ]
        
        # TAM 17 VERİLİ MATRİS
        features_df = pd.DataFrame([[
            h_form['gf'], h_form['ga'], h_form['gd'], h_form['pts'], h_form['short_pts'], h_form['adv'],
            a_form['gf'], a_form['ga'], a_form['gd'], a_form['pts'], a_form['short_pts'], a_form['adv'],
            tournament_weight, is_neutral, current_h2h, h_elo, a_elo
        ]], columns=feature_cols)
        
        # 🚀 3 FARKLI MOTORU YÜKLE VE TAHMİN YAPTIR
        model_mr = joblib.load('models/match_result.pkl')
        model_o25 = joblib.load('models/over_25.pkl')
        model_btts = joblib.load('models/btts.pkl')
        
        probs_mr = model_mr.predict_proba(features_df)[0]
        probs_o25 = model_o25.predict_proba(features_df)[0]
        probs_btts = model_btts.predict_proba(features_df)[0]
        
        # Olasılıkları tek bir Mega Sözlükte (Dictionary) topla
        prob_dict = {
            'match_result': dict(zip(model_mr.classes_, probs_mr)),
            'over_25': dict(zip(model_o25.classes_, probs_o25)), # 0: Alt, 1: Üst
            'btts': dict(zip(model_btts.classes_, probs_btts))    # 0: Yok, 1: Var
        }
        
        if return_shap:
            return prob_dict, features_df, model_mr # SHAP grafiği ana taraf bahsi üzerinden çizilsin
        return prob_dict
        
    except Exception as e:
        logger.error(f"❌ Tahmin işlemi sırasında beklenmeyen hata: {str(e)}")
        return None