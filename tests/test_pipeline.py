import pytest
import pandas as pd
from src.predictor import predict_match, standardize_team_name
import pytest
from src.predictor import predict_match, standardize_team_name

def test_predict_match_return_formats():
    # Modelin dönüş formatı artık 3 elemanlı bir Tuple (prob_dict, features_df, model)
    result = predict_match("Turkey", "Portugal", is_neutral=1, tournament_weight=3.0, return_shap=True)
    
    assert isinstance(result, tuple), "Dönen veri tuple olmalı!"
    
    prob_dict, features_df, model = result
    
    assert isinstance(prob_dict, dict), "Olasılıklar sözlük (dict) formatında gelmeli."
    assert 'match_result' in prob_dict, "Çoklu tahmin pazarında 'match_result' anahtarı bulunmalı."
    
    mr_probs = prob_dict['match_result']
    assert sum(mr_probs.values()) > 0.99, "Taraf bahsi olasılıklarının toplamı 1'e (~%100) eşit olmalı!"

# --- 1. VERİ TEMİZLİĞİ VE AKILLI EŞLEŞME TESTLERİ ---
def test_standardize_team_name():
    # Sistemin bilebileceği örnek bir geçerli takım havuzu
    valid_teams = ["Turkey", "United States", "South Korea", "Spain", "Brazil"]
    
    # Kural 1: Alias (Kısaltma/Yerel İsim) Testi
    assert standardize_team_name("usa", valid_teams) == "United States", "Alias sözlüğü 'usa'yı algılayamadı!"
    assert standardize_team_name("España", valid_teams) == "Spain", "Alias sözlüğü 'España'yı algılayamadı!"
    
    # Kural 2: Harf Hatası (Fuzzy Matching) Testi
    assert standardize_team_name("Brazill", valid_teams) == "Brazil", "Bozuk yazım 'Brazill' düzeltilemedi!"
    assert standardize_team_name("turkiye", valid_teams) == "Turkey", "Bozuk yazım 'turkiye' düzeltilemedi!"
    
    # Kural 3: Tam Eşleşme (Büyük/Küçük Harf Duyarsız)
    assert standardize_team_name("SOUTH KOREA", valid_teams) == "South Korea", "Büyük/küçük harf formatı korunamadı!"

# --- 2. TAHMİN MOTORU (PREDICTOR) ÇIKTI FORMATI TESTLERİ ---
def test_predict_match_return_formats():
    """
    predict_match fonksiyonunun hem arayüz (SHAP) hem de terminal/API için 
    doğru veri tiplerini döndürüp döndürmediğini test eder.
    """
    # Senaryo A: Web Arayüzü / SHAP Formatı (return_shap=True)
    # Beklenen: prob_dict, features_df, model (3 elemanlı Tuple)
    result_shap = predict_match("Turkey", "Brazil", return_shap=True)
    
    assert result_shap is not None, "Tahmin motoru çöktü ve None döndürdü! Model veya veri dosyaları eksik olabilir."
    assert len(result_shap) == 3, "SHAP formatı tam olarak 3 parça veri döndürmeli."
    
    prob_dict, features_df, model = result_shap
    assert isinstance(prob_dict, dict), "İlk eleman olasılık sözlüğü (dict) olmalı."
    assert isinstance(features_df, pd.DataFrame), "İkinci eleman pandas DataFrame olmalı."
    assert hasattr(model, 'predict'), "Üçüncü eleman geçerli bir makine öğrenmesi modeli olmalı."
    
    # Senaryo B: Standart Terminal Formatı (return_shap=False)
    # Beklenen: Sadece prob_dict (Dict)
    result_std = predict_match("Turkey", "Brazil", return_shap=False)
    
    assert isinstance(result_std, dict), "Standart mod (SHAP kapalıyken) sadece olasılık sözlüğünü döndürmeli!"
    assert sum(result_std.values()) > 0.99, "Olasılıkların toplamı %100'e (1.0) eşit olmalı!"