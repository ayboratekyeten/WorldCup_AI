import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Kök dizindeki config.py'a ulaşabilmek için yolu ekliyoruz
import config

def load_and_clean_data():
    print("Veri hattı (Pipeline) başlatılıyor...")
    
    try:
        df = pd.read_csv(config.RAW_DATA)
    except FileNotFoundError:
        print(f"HATA: {config.RAW_DATA} bulunamadı!")
        return None

    # 1. Tarih Dönüşümü
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']) # Tarihi bozuk olanları uçur
    df = df.sort_values(by='date').reset_index(drop=True)
    
    # 2. Eksik Veri Yönetimi (Rehber: Madde 1 Çözümü)
    # Skorları eksik olan maçlar eğitim için zehirdir, onlara 0 basmak yerine siliyoruz
    df = df.dropna(subset=['home_score', 'away_score'])
    
    # Diğer sütunlardaki eksiklikleri (eğer varsa) zaman serisi mantığıyla "ileri/geri doldurma" ile tamamla
    # Sadece sayısal sütunlarda zaman serisi dolgusu yap, kategorik verileri bozma!
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].ffill().bfill()
    
    # 3. Güvenli Nötr Saha Dönüşümü (Rehber: Madde 1 Çözümü)
    df['is_neutral'] = pd.to_numeric(df['neutral'], errors='coerce').fillna(0).astype(int)
    
    # 4. Zenginleştirilmiş Turnuva Ağırlıklandırması (Rehber: Madde 2 Çözümü)
    def get_tournament_weight(t_name):
        t_name = str(t_name).lower()
        if 'world cup' in t_name and 'qualification' not in t_name:
            return 3.0  # Dünya Kupası Finalleri (En Yüksek Stres)
        elif 'continental' in t_name or 'copa america' in t_name or 'euro' in t_name or 'african cup' in t_name:
            return 2.5  # Kıta şampiyonaları
        elif 'qualification' in t_name:
            return 1.5  # Elemeler
        elif 'nations league' in t_name:
            return 1.2  # Uluslar Ligi
        elif 'friendly' in t_name:
            return 0.5  # Hazırlık maçları (En Düşük Stres)
        else:
            return 1.0  # Diğer resmi turnuvalar

    df['tournament_weight'] = df['tournament'].apply(get_tournament_weight)
    
    # Temizlenmiş veriyi kaydet
    df.to_csv(config.CLEAN_DATA, index=False)
    print(f"Veri başarıyla temizlendi ve kaydedildi: {config.CLEAN_DATA}")
    
    return df

if __name__ == "__main__":
    load_and_clean_data()