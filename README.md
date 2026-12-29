# GSM8K: Sentetik Veri Üretim Yöntemlerinin Karşılaştırılması

GSM8K eğitim kümesinden üç yöntemle sentetik problem üretilir ve Llama-3.2-1B (Instruct ve base) LoRA ile
eğitilerek test başarısına etkisi ölçülür. Öğretmen model: Qwen3-14B-AWQ (Colab, vLLM).

| Yöntem | Fikir |
|---|---|
| 1'li | Tek problemin mantığını değiştirme: işlemi tersine çevirme, bilinmeyeni değiştirme, hesabı değiştiren yeni adım ekleme |
| 2'li | Modelin çözebildiği (kolay) ve çözemediği (zor) benzer iki problemden aradaki zorlukta yeni problem |
| 3'lü | Benzer üç problemden rol bazlı sentez: 1. bağlam ve başlangıç değerleri, 2. ara ilişki, 3. son adım |

## Dosyalar
```
ortak/ortak.py             ortak yardımcılar (veri yükleme, cevap ayıklama, sohbet şablonu, tahmin üretimi)
ortak/notebook_uret.py     notebooks/ klasöründeki .ipynb dosyalarını üretir (ortak.py'yi içlerine gömer)
sentetik/config.py         veri boyutları ve doğrulama eşikleri
sentetik/promptlar.py      öğretmen model promptları (1'li, 2'li, 3'lü)
sentetik/hazirla.py        train/val bölme, embedding, kaynak (tohum) seçimi
sentetik/dogrula.py        üretilen soruları filtreleme -> sentetik_{1,2,3}.jsonl
notebooks/00_taban_ve_zorluk.ipynb      eğitimsiz model testi + eğitim sorularında kolay/zor etiketi (Colab)
notebooks/03_sentetik_uretim_yerel.ipynb  Qwen3-14B-AWQ ile sentetik soru üretimi (Colab, L4)
notebooks/04_llama_cozumleri.ipynb      Llama'nın kendi doğru çözümlerini üretme (Deneme 2-3 için, Colab)
notebooks/01_egitim.ipynb               LoRA eğitimi + test değerlendirmesi, tüm deneyler sırayla (Colab)
analiz/rapor_sekiller.py   test tahminlerinden rapor tabloları (LaTeX) ve grafikler
```

## Çalıştırma sırası
1. **Kurulum (PC):** `pip install -r requirements.txt`
2. **Veri bölme (PC):** `python sentetik/hazirla.py --adim split` → 500 doğrulama, 6973 eğitim havuzu sorusu.
3. **Colab, `00_taban_ve_zorluk`:** eğitimsiz modeli test eder, havuzdaki soruları kolay/zor etiketler → `train_zorluk.jsonl`.
4. **Kaynak seçimi (PC):** `python sentetik/hazirla.py --adim tohum` → her yöntem için 5000 kaynak.
5. **Colab, `03_sentetik_uretim_yerel`:** her kaynaktan 2 aday soru → `ham_{1,2,3}.jsonl`.
6. **Doğrulama (PC):** `python sentetik/dogrula.py --yontem 1` (2, 3) → her yöntemden 3000 soru.
7. **Colab, `04_llama_cozumleri`:** (yalnızca Deneme 2-3) her soruyu Llama'ya 8 kez, çözülemeyenleri 24 kez daha çözdürür.
8. **Colab, `01_egitim`:** ayar hücresine göre deneyleri sırayla eğitir ve test eder. Drive'a düzenli kayıt yapar, koparsa kaldığı yerden devam eder.
9. **Rapor (PC):** Drive'daki `preds/` klasörünü `data/preds/` altına koyup `python analiz/rapor_sekiller.py`.

`notebook_uret.py` değiştirilirse notebook'lar `python ortak/notebook_uret.py .` ile yeniden üretilir.

## Deneyler (`01_egitim.ipynb`)
Her denemede aynı modeller: Orijinal (1 epoch), Orijinal (3 epoch; 1. ve 2. epoch da test edilir),
Orijinal + 1'li / 2'li / 3'lü (3000 soru), Orijinal + tümü (9000 soru).

| Deneme | Ayar hücresi |
|---|---|
| Deneme 1: Instruct, GSM8K/Qwen çözümleri | `TABAN='instruct'`, `COZUM='gsm8k'` (LR 2e-4) |
| Deneme 2: Instruct, Llama'nın kendi çözümleri | `TABAN='instruct'`, `COZUM='llama'`, `COZUM_K=1`, `MIN_DOGRU=1`, `KOLAY_ESIK=2`, `LR=2e-4`, `VARYANTLAR=[('_L','rastgele',1,['M1',...,'M6'])]` |
| Deneme 3: Instruct, birden fazla Llama çözümü | `TABAN='instruct'`, `COZUM='llama'` (varsayılan ayarlar: en fazla 4 çözüm, en az 2 kez doğru, LR 5e-5) |
| Base model | `TABAN='base'` (Question/Answer düz metin, GSM8K/Qwen çözümleri, eğitimsiz model 0-shot ve 8-shot) |

## Ortak kurallar
- Test: GSM8K test kümesinin tamamı (1319 soru), greedy decoding, en fazla 768 token, her soru bir kez.
- Kayıp yalnızca çözüm kısmından hesaplanır (`train_on_responses_only`).
- Bütün çözümler aynı biçimde: adım satırları, son satır `#### cevap` (GSM8K'daki `<<...>>` etiketleri silinir).
- LoRA: r=16, alpha=16, 7 doğrusal katman, etkin batch 16, cosine öğrenme oranı, seed 3407.
