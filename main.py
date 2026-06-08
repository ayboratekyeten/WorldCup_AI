import argparse
import logging
import sys
from pathlib import Path

from src.data_loader import load_and_clean_data
from src.features import create_features
from src.train import train_model
from src.predictor import predict_match

# Madde 8 Çözümü: Profesyonel Logging Ayarları
# Hem terminale renkli/düzenli basar, hem de kök dizinde "worldcup_ai.log" dosyasına kaydeder.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("worldcup_ai.log", encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def main():
    # Madde 4 Çözümü: Sabit takımlar yerine İnteraktif CLI (Terminal) Argümanları
    parser = argparse.ArgumentParser(description="WorldCup_AI: Kantitatif Futbol Tahmin Motoru")
    parser.add_argument('--train', action='store_true', help="Veriyi temizle, özellikleri üret ve modeli baştan eğit.")
    parser.add_argument('--predict', nargs=2, metavar=('HOME', 'AWAY'), help="İki takım arasında maç tahmini yap. Örn: --predict Turkey Portugal")
    parser.add_argument('--neutral', type=int, choices=[0, 1], default=1, help="Tarafsız saha mı? (0: Hayır, 1: Evet - Varsayılan: 1)")
    parser.add_argument('--weight', type=float, default=3.0, help="Turnuva ağırlığı (Varsayılan: 3.0 - Dünya Kupası)")

    args = parser.parse_args()

    # Eğer hiçbir argüman girilmediyse yardımı göster
    if len(sys.argv) == 1:
        parser.print_help()
        return

    logger.info("="*50)
    logger.info("🚀 WORLDCUP_AI: INTERAKTİF KOMUTA MERKEZİ AKTİF")
    logger.info("="*50)

    # 1. Senaryo: Kullanıcı --train komutu verirse tüm boru hattını (pipeline) çalıştır
    if args.train:
        logger.info("[AŞAMA 1] Veri temizliği yapılıyor...")
        df_clean = load_and_clean_data()
        if df_clean is None:
            logger.error("❌ Veri yükleme başarısız. Pipeline durduruluyor.")
            return
        
        logger.info("[AŞAMA 2] Özellikler üretiliyor...")
        df_features = create_features()
        if df_features is None:
            logger.error("❌ Özellik üretimi başarısız. Pipeline durduruluyor.")
            return
        
        logger.info("[AŞAMA 3] Model eğitiliyor...")
        model_status = train_model()
        if not model_status:
            logger.error("❌ Model eğitimi başarısız. Pipeline durduruluyor.")
            return
        logger.info("✅ Eğitim Pipeline'ı Başarıyla Tamamlandı!")

    # 2. Senaryo: Kullanıcı --predict komutu ile takım isimleri girerse sadece tahmin yap
    if args.predict:
        home_team = args.predict[0]
        away_team = args.predict[1]
        logger.info(f"\n[AŞAMA 4] Tahmin İsteği Alındı: {home_team} vs {away_team}")
        
        # predictor.py'daki ana fonksiyonu çağırıyoruz
        predict_match(home_team, away_team, is_neutral=args.neutral, tournament_weight=args.weight)

if __name__ == "__main__":
    main()