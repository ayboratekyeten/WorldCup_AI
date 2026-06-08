import os
import pandas as pd
import pytest
import config
from src.data_loader import load_and_clean_data
from src.features import create_features
from src.predictor import get_latest_form

def test_data_loader_returns_dataframe():
    """Veri yükleyici çalışıyor mu ve gerekli sütunları üretiyor mu?"""
    df = load_and_clean_data()
    assert df is not None, "Veri yükleme işlemi None döndürdü!"
    assert not df.empty, "Veri seti tamamen boş geldi!"
    assert 'is_neutral' in df.columns, "is_neutral sütunu eksik!"
    assert 'tournament_weight' in df.columns, "tournament_weight sütunu eksik!"
    assert os.path.exists(config.CLEAN_DATA), "clean.csv dosyası kaydedilemedi!"

def test_features_creates_advanced_stats():
    """Özellik mühendisliği yeni özellikleri (home_adv, short_pts vb.) başarıyla oluşturuyor mu?"""
    df = create_features()
    assert df is not None, "Özellik üretimi başarısız oldu!"
    assert 'home_adv' in df.columns, "Ev sahibi avantajı (home_adv) hesaplanamadı!"
    assert 'away_short_pts' in df.columns, "Kısa dönem form (short_pts) eksik!"
    assert os.path.exists(config.FEATURES_DATA), "features.csv dosyası kaydedilemedi!"

def test_predictor_fallback_mechanism():
    """Sistemde hiç olmayan bir takım sorulduğunda model çökmeyip global ortalamaları dönüyor mu?"""
    df = pd.read_csv(config.FEATURES_DATA)
    # Veri setinde olmayan uydurma bir takım gönderiyoruz
    form = get_latest_form("Bilinmeyen_Uzaylilar_FC", df)
    
    assert isinstance(form, dict), "Dönen form verisi bir sözlük (dict) olmalı!"
    assert 'gf' in form, "Gol atma (gf) anahtarı eksik!"
    assert form['gf'] > 0, "Global ortalama 0'dan büyük olmalı!"