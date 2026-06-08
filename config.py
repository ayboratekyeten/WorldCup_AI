from pathlib import Path

# Proje Kök Dizini
BASE_DIR = Path(__file__).resolve().parent

# Dizinler
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SRC_DIR = BASE_DIR / "src"

# DİZİNLERİ OTOMATİK OLUŞTUR (Madde 6 ve Öneri 2 Çözümü)
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SRC_DIR.mkdir(parents=True, exist_ok=True)

# Dosya Yolları
RAW_DATA = DATA_DIR / "raw.csv"
CLEAN_DATA = DATA_DIR / "clean.csv"
FEATURES_DATA = DATA_DIR / "features.csv"
MATCH_MODEL = MODELS_DIR / "match_result.pkl"

# Hiperparametreler ve Ayarlar
RANDOM_STATE = 42
WINDOW_SIZE = 5