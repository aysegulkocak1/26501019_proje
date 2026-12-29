"""Sentetik veri hazırlama (hazirla.py) ve doğrulama (dogrula.py) ayarları."""
from pathlib import Path

PROJE = Path(__file__).resolve().parent.parent
DATA = PROJE / "data"

# Öğretmen model (Qwen3-14B-AWQ) Colab'da notebooks/03_sentetik_uretim_yerel.ipynb ile çalışır.

# --- Veri boyutları ----------------------------------------------------------
N_HEDEF = 3000                          # her yöntemden eğitime girecek örnek sayısı
N_TOHUM = 5000                          # HIZLI_TEST'te tohumların %60-80'i geçerli çıktı -> 3000 için pay
SEED = 1234

# --- Embedding (yerel) ---------------------------------
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Doğrulama eşikleri ------------------------------------------------------
TEST_SIZINTI_ESIK = 0.92                # test sorusuna bu benzerlikten fazlası atılır
TRAIN_KOPYA_ESIK = 0.97                 # train sorusunun neredeyse kopyası atılır
ORIJINAL_BENZERLIK_ESIK = 0.97          # 1'li: orijinalin neredeyse birebir kopyası atılır (mantık değişimi
                                        # küçük metin farkı olabilir: 'alıyor' -> 'veriyor'; yeniden boyamayı
                                        # işlem imzası kontrolü yakalar)
BOSA_HESAP_ESIK = 1                     # çözümde hesaplanıp hiç kullanılmayan ara sonuç sayısı bu kadarsa ele
                                        # (2 ile 3'lü örneklerde boşa hesaplı tutarsız sorular kalıyordu; orijinal GSM8K'da >=1 oranı ~%5)
KAYNAK_BENZERLIK_ESIK = 0.85            # 2'li/3'lü: herhangi bir kaynağa metin benzerliği bunun üstüyse atılır
KOD_ZAMAN_ASIMI = 5                     # python_code çalıştırma süresi (sn)
ADIM_ARALIGI = {1: (1, 10), 2: (2, 10), 3: (4, 12)}   # yönteme göre çözüm satır sayısı (3'lü: en az 4)
SORU_UZUNLUK = (60, 1500)               # karakter
