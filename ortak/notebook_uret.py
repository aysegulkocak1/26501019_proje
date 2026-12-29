"""Colab notebook'larını üretir: python nb_yap.py <proje_dizini>"""
import json
import sys
from pathlib import Path

OUT = Path(sys.argv[1]) / "notebooks"
OUT.mkdir(parents=True, exist_ok=True)


def nb(cells):
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}


def md(s): return ("markdown", s)
def code(s): return ("code", s)


KURULUM = code("""
%%capture
!pip install unsloth
""")

ORTAK_SRC = (Path(sys.argv[1]) / "ortak" / "ortak.py").read_text(encoding="utf-8")
# PC'deki ortak/ortak.py'nin birebir kopyası (nb_yap.py ile otomatik gömülür)
ORTAK = ("code", "%%writefile /content/ortak.py\n" + ORTAK_SRC)
PROMPTLAR_SRC = (Path(sys.argv[1]) / "sentetik" / "promptlar.py").read_text(encoding="utf-8")
PROMPTLAR = ("code", "%%writefile /content/promptlar.py\n" + PROMPTLAR_SRC)

DRIVE = code("""
# Drive yalnızca ÇIKTILAR için (Colab koparsa kaybolmasın). Elle hiçbir şey yüklemen gerekmez.
from google.colab import drive
drive.mount('/content/drive')

import sys, os, json, glob
from pathlib import Path
PROJE = Path('/content/drive/MyDrive/kolektif_proje')   # otomatik oluşturulur
DATA, PREDS, MODELLER = PROJE/'data', PROJE/'preds', PROJE/'modeller'
for d in (DATA, PREDS, MODELLER): d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, '/content')
import importlib, ortak; importlib.reload(ortak)
from ortak import read_jsonl, write_jsonl, to_messages, tahmin_uret, load_gsm8k_split, bolme_yap, duz_metin, few_shot_sec

# Bölme: ilk çalıştırmada oluşturulur ve Drive'a data/bolme.json olarak kaydedilir
# (yalnızca val'e ayrılan 500 sorunun id'leri). Sonraki her çalıştırma aynı dosyayı kullanır.
BOLME = DATA/'bolme.json'
if BOLME.exists():
    bolme = json.load(open(BOLME, encoding='utf-8'))
else:
    bolme = bolme_yap()
    json.dump(bolme, open(BOLME, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
havuz, val, test = load_gsm8k_split(bolme)
print(f'havuz={len(havuz)} val={len(val)} test={len(test)} | bölme: {BOLME}')
""")

MODEL_YUKLE = """
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

def model_yukle(ad, sohbet=True, max_seq=None):
    # sohbet=False: base model, düz metin (Question/Answer) formatı; şablon uygulanmaz
    model, tok = FastLanguageModel.from_pretrained(
        model_name=ad, max_seq_length=max_seq or MAX_SEQ, dtype=None, load_in_4bit=False)
    if sohbet:
        tok = get_chat_template(tok, chat_template='llama-3.1')
    return model, tok
"""

# ---------------------------------------------------------------------------
nb00 = nb([
    md("""
# 00 — Taban model (M0) ve train zorluk etiketleri

Bu notebook iki iş yapar:
1. Eğitimsiz `Llama-3.2-1B-Instruct` modelini **test** kümesinde ölçer (M0) → `preds/preds_M0.jsonl`
2. Aynı modeli **train havuzunda** (6973 soru) çalıştırır; doğru bildiği soru = *kolay*, bilemediği = *zor* → `data/train_zorluk.jsonl`

**Hiçbir dosya yüklemene gerek yok.** `ortak.py` notebook'a gömülü, GSM8K doğrudan Hugging Face'ten iner.
Train/val bölmesi burada yapılır ve `data/bolme.json` dosyasına kaydedilir (yalnızca val'e ayrılan 500 id).
Drive yalnızca çıktılar için bağlanır.
Çalışma zamanı: **T4 GPU**. Colab koparsa hücreleri tekrar çalıştır; tahminler kaldığı yerden devam eder.

Bitince son hücre `bolme.json` ve `train_zorluk.jsonl` dosyalarını indirir; ikisini PC'de `data/` klasörüne koy.
"""),
    KURULUM, ORTAK, DRIVE,
    code("""
MODEL_ADI = 'unsloth/Llama-3.2-1B-Instruct'
MAX_SEQ = 2048
BATCH = 32            # bellek hatası alırsan 16 yap
MAX_NEW = 768
HIZLI_TEST = False    # True: 50'şer soruyla uçtan uca deneme
""" + MODEL_YUKLE + """
model, tokenizer = model_yukle(MODEL_ADI)
FastLanguageModel.for_inference(model)
"""),
    md("## 1) Test kümesi — M0"),
    code("""
test_k = test[:50] if HIZLI_TEST else test
ek = '_hizli' if HIZLI_TEST else ''
_ = tahmin_uret(model, tokenizer, test_k, PREDS/f'preds_M0{ek}.jsonl',
                batch_size=BATCH, max_new_tokens=MAX_NEW, etiket='M0 test')
"""),
    code("""
# Birkaç örnek çıktıya göz at (format doğru mu?)
for r in read_jsonl(PREDS/f'preds_M0{ek}.jsonl')[:3]:
    print('GOLD', r['gold'], '| strict', r['strict'], '| flex', r['flexible'])
    print(r['cikti'][-400:]); print('-'*80)
"""),
    md("## 2) Train havuzu — zorluk etiketleri (T4'te ~1-2 saat)"),
    code("""
havuz_k = havuz[:50] if HIZLI_TEST else havuz
sonuc = tahmin_uret(model, tokenizer, havuz_k, PREDS/f'train_havuz_M0{ek}.jsonl',
                    batch_size=BATCH, max_new_tokens=MAX_NEW, etiket='M0 train havuz')
zorluk = [{'id': r['id'], 'dogru_strict': r['dogru_strict'],
           'dogru_flexible': r['dogru_flexible']} for r in sonuc]
write_jsonl(DATA/f'train_zorluk{ek}.jsonl', zorluk)
k = sum(z['dogru_flexible'] for z in zorluk)
print(f'kolay={k}  zor={len(zorluk)-k}  -> data/train_zorluk{ek}.jsonl')
"""),
    code("""
# PC'ye indir -> ikisini de kolektif_proje/data/ klasörüne koy
from google.colab import files
files.download(str(DATA/'bolme.json'))
files.download(str(DATA/f'train_zorluk{ek}.jsonl'))
"""),
])

# ---------------------------------------------------------------------------
nb01 = nb([
    md("""
# 01 — Eğitim + test değerlendirmesi (tüm deneyler sırayla)

`DENEY_LISTESI` içindeki deneyleri **sırayla, kendiliğinden** çalıştırır. Her deney:
LoRA eğitimi → Drive'a kayıt → test kümesinde greedy değerlendirme → `preds/preds_{DENEY}.jsonl`

| DENEY | Veri | Epoch |
|---|---|---|
| M1 | Orijinal (6973) | 1 |
| M2 | Orijinal | 3 (epoch 1/2 checkpoint'leri `M2_ep1`, `M2_ep2` olarak da test edilir) |
| M3 | Orijinal + 1'li (3000) | 1 |
| M4 | Orijinal + 2'li (3000) | 1 |
| M5 | Orijinal + 3'lü (3000) | 1 |
| M6 | Orijinal + 1'li + 2'li + 3'lü | 1 |

**`TABAN = 'base'`:** Llama-3.2-1B (instruct değil) kullanılır. Format düz metin (`Question: ...` / `Answer: ...`),
çözümler GSM8K/Qwen. Önce eğitimsiz base model **M0_B** 0-shot ve 8-shot ölçülür; tüm dosyalar `_B` ile biter.

- Sentetik dosyalar (`sentetik_1/2/3.jsonl`) başta **bir kez** istenir, Drive'a kaydedilir.
- **İlk seferde** `HIZLI_TEST = True` ile dene (her deney: 200 örnek, 20 adım, 50 test sorusu; toplam birkaç dakika).
- **Colab koparsa** tüm hücreleri yeniden çalıştır: biten deneyler atlanır, yarım kalan deney
  son checkpoint'ten (eğitim) ya da kalan sorulardan (test) devam eder.
- Bir deney hata verirse döngü durmaz, sonrakine geçer; sonda hangi deneylerin hata verdiği yazılır.
"""),
    KURULUM, ORTAK, DRIVE,
    code("""
DENEY_LISTESI = ['M1', 'M2', 'M3', 'M4', 'M5', 'M6']   # sırayla çalışır; bitenler atlanır
HIZLI_TEST = False
# TABAN: 'base'     -> Llama-3.2-1B (instruct DEĞİL). Düz metin formatı (Question:/Answer:), GSM8K/Qwen çözümleri.
#                      Önce eğitimsiz base model (M0_B) 0-shot ve 8-shot ölçülür. Dosya adları '_B' ile biter.
#        'instruct' -> Llama-3.2-1B-Instruct, sohbet şablonu (önceki tüm deneyler)
TABAN = 'base'
FEW_SHOT_K = 8     # M0_B'nin few-shot ölçümü için örnek sayısı (train havuzundan, sabit seed)
COZUM = 'llama'    # 'gsm8k': GSM8K/Qwen çözümleri | 'llama': notebook 04'teki Llama'nın kendi doğru çözümleri
if TABAN == 'base':
    COZUM = 'gsm8k'   # base model kendi doğru çözümlerini üretemez -> GSM8K/Qwen çözümleri (aşağıdaki llama ayarları kullanılmaz)
# --- yalnızca COZUM='llama' için ---
COZUM_K = 4        # soru başına en fazla kaç FARKLI doğru çözüm eğitime girer (1 = eski davranış)
MIN_DOGRU = 2      # Llama'nın en az kaç denemede doğru çözdüğü sorular alınır (1 = tek, şans eseri doğrular da girer)
KOLAY_ESIK = 6/8   # ilk turda bu oranın üstünde çözülen (kolay) sorular sadece KOLAY_K çözümle girer (DART-Math gibi:
KOLAY_K = 2        #  zor sorulara daha çok örnek). Kapatmak için KOLAY_ESIK = 2
# Çözüm seçimi varyantları: (ad soneki, seçim, soru başı çözüm sayısı K, deneyler). Sırayla çalışır, bitenler atlanır.
#   'rastgele': doğru çözümlerden rastgele K tane (kolay sorularda KOLAY_K)
#   'kisa'    : her sorunun en KISA K doğru çözümü (aynı doğrulukla daha az token?). Sorular yine en az
#               MIN_DOGRU kez çözülmüş olmalı. K=1'de çözümler rastgeleden ~%22, K=2'de ~%11 kısa; K=4'te fark ~%3.
VARYANTLAR = [
    ('_L2', 'rastgele', COZUM_K, ['M1', 'M2', 'M3', 'M4', 'M5', 'M6']),
    ('_K',  'kisa',     1,       ['M1', 'M6']),
]
ETIKET, SECIM, VAR_K = VARYANTLAR[0][:3]   # (döngü bunları deney deney değiştirir)

def calisma_plani():
    if COZUM != 'llama':
        return [('', 'rastgele', COZUM_K, d) for d in DENEY_LISTESI]
    return [(e, s, k, d) for e, s, k, ds in VARYANTLAR for d in ds]
if COZUM == 'llama':   # sentetik dosya ve çözüm okuma için tüm varyantlardaki deneylerin birleşimi
    DENEY_LISTESI = sorted({d for *_, ds in VARYANTLAR for d in ds})

DENEYLER = {
    'M1': dict(ek_veri=[], epoch=1),
    'M2': dict(ek_veri=[], epoch=3),
    'M3': dict(ek_veri=['sentetik_1'], epoch=1),
    'M4': dict(ek_veri=['sentetik_2'], epoch=1),
    'M5': dict(ek_veri=['sentetik_3'], epoch=1),
    'M6': dict(ek_veri=['sentetik_1', 'sentetik_2', 'sentetik_3'], epoch=1),
}
MODEL_ADI = 'unsloth/Llama-3.2-1B-Instruct'
if TABAN == 'base':
    MODEL_ADI = 'unsloth/Llama-3.2-1B'
    DENEY_LISTESI = ['M0'] + [d for d in DENEY_LISTESI if d != 'M0']
    DENEYLER['M0'] = dict(ek_veri=[], epoch=1)   # eğitim yok, sadece ölçüm
BICIM = 'duz' if TABAN == 'base' else 'chat'
TABAN_EK = '_B' if TABAN == 'base' else ''
MAX_SEQ = 1024
SEED = 3407
LORA_R, LORA_ALPHA = 16, 16
LR = 5e-5 if COZUM == 'llama' else 2e-4   # llama modunda model ham modele yakın kalsın diye düşük
BATCH, GRAD_ACC = 8, 2        # efektif batch 16
EVAL_BATCH, MAX_NEW = 32, 768
KAYIT_ADIM = 10 if HIZLI_TEST else 100   # her N adımda Drive'a checkpoint
"""),
    md("## Sentetik dosyalar (bir kez)"),
    code("""
# Listedeki deneylerin ihtiyaç duyduğu sentetik dosyalar Drive'da yoksa hepsini BİR KEZ ister.
gerekli = sorted({ad for d in DENEY_LISTESI for ad in DENEYLER[d]['ek_veri']})
eksik = [ad for ad in gerekli if not (DATA/f'{ad}.jsonl').exists()]
if eksik:
    from google.colab import files
    import re
    print('Lütfen PC\\'deki data/ klasöründen şunları seç (birden fazla seçebilirsin):',
          [f'{a}.jsonl' for a in eksik])
    for ad_dosya, icerik in files.upload().items():
        m = re.search(r'sentetik_\\d', ad_dosya)
        if m: (DATA/f'{m.group()}.jsonl').write_bytes(icerik); print('kaydedildi:', m.group())
for ad in gerekli:
    n = len(read_jsonl(DATA/f'{ad}.jsonl'))
    print(f'{ad}: {n} örnek')
    assert n > 0, f'{ad}.jsonl eksik! Bu hücreyi yeniden çalıştırıp dosyayı seç.'
"""),
    md("## Deney fonksiyonu"),
    code(MODEL_YUKLE + """
import gc, random, re, traceback, torch
from datasets import Dataset
from trl import SFTTrainer, SFTConfig
from unsloth import is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only
from transformers import TrainerCallback
from transformers.trainer_utils import get_last_checkpoint

TEST_Q = {t['question'].strip().lower() for t in test}

def ad_of(deney):
    return deney + TABAN_EK + (ETIKET if COZUM == 'llama' else '') + ('_hizli' if HIZLI_TEST else '')

LLAMA_COZUM, LLAMA_NDOGRU, LLAMA_ORAN = {}, {}, {}
if COZUM == 'llama':
    # notebook 04'ün çıktıları: her soru için Llama'nın doğru çözümleri
    for kaynak in ['orijinal'] + sorted({a for d in DENEY_LISTESI for a in DENEYLER[d]['ek_veri']}):
        rs = read_jsonl(DATA/f'cozum_{kaynak}.jsonl')
        assert rs, f'data/cozum_{kaynak}.jsonl yok! Önce notebook 04\\'ü (HIZLI_TEST=False) çalıştır.'
        LLAMA_COZUM.update({r['id']: list(r['cozumler']) for r in rs})
        LLAMA_NDOGRU.update({r['id']: r['n_dogru'] for r in rs})   # kaç denemede doğru (tekrarlar dahil)
        LLAMA_ORAN.update({r['id']: r['n_dogru'] / r['n'] for r in rs})  # ilk turdaki çözme oranı (zorluk)
        # 2. tur (ek deneme) çözümleri de eklenir; ipuçlu çözümler (cozum_*_ipucu) KULLANILMAZ
        for r in read_jsonl(DATA/f'cozum_{kaynak}_ek.jsonl'):
            LLAMA_COZUM.setdefault(r['id'], []).extend(r['cozumler'])
            LLAMA_NDOGRU[r['id']] = LLAMA_NDOGRU.get(r['id'], 0) + r['n_dogru']
    # Negatif ara sonuç ya da "mutlak değer" içeren çözümler atılır: GSM8K cevapları negatif olmadığı için
    # bunlar çoğunlukla yanlış kurulmuş denklemle şans eseri doğru cevaba varan çözümler (ör. -1200 -> 1200).
    NEGATIF_RE = re.compile(r'absolute value|=\\s*-\\s*\\$?\\d', re.I)
    n_once = sum(len(v) for v in LLAMA_COZUM.values())
    LLAMA_COZUM = {i: [c for c in v if not NEGATIF_RE.search(c)] for i, v in LLAMA_COZUM.items()}
    print('negatif/mutlak değer içerdiği için atılan çözüm:', n_once - sum(len(v) for v in LLAMA_COZUM.values()))
    print('Llama çözümü olan soru:', sum(bool(v) for v in LLAMA_COZUM.values()), '/', len(LLAMA_COZUM))

def cozum_degistir(egitim):
    # Her soru için Llama'nın FARKLI doğru çözümlerinden en fazla COZUM_K tanesini (soruya göre sabit seed ile)
    # ayrı örnek olarak ekler. MIN_DOGRU'dan az denemede doğru çözülen sorular (şans eseri doğru olma riski
    # yüksek) ve hiç çözülemeyenler atılır.
    out, az, yok, kolay = [], 0, 0, 0
    for e in egitim:
        c = LLAMA_COZUM.get(e['id'])
        if not c: yok += 1; continue
        if LLAMA_NDOGRU.get(e['id'], 0) < MIN_DOGRU: az += 1; continue
        k = VAR_K
        if LLAMA_ORAN.get(e['id'], 0) >= KOLAY_ESIK: k = min(KOLAY_K, VAR_K); kolay += 1
        if SECIM == 'kisa':
            sec = sorted(c, key=lambda t: (len(t), t))[:k]
        else:
            sec = random.Random(f"{SEED}-{e['id']}").sample(c, min(k, len(c)))
        out += [{**e, 'solution': s} for s in sec]
    n_soru = len(egitim) - az - yok
    print(f'[{ETIKET} seçim={SECIM} K={VAR_K}] ort. çözüm uzunluğu {sum(len(o["solution"]) for o in out) / max(len(out), 1):.0f} karakter')
    print(f'Llama çözümleri: {n_soru}/{len(egitim)} soru, {len(out)} örnek (soru başı ort. {len(out) / max(n_soru, 1):.2f}) | '
          f'hiç çözülemeyen: {yok} | {MIN_DOGRU} kezden az doğru: {az} (atıldı) | kolay (K={min(KOLAY_K, VAR_K)}): {kolay}')
    return out

def pred_dosyalari(deney):
    ad = ad_of(deney)
    if deney == 'M0':
        return [PREDS/f'preds_{ad}.jsonl', PREDS/f'preds_{ad}_{FEW_SHOT_K}shot.jsonl']
    return [PREDS/f'preds_{ad}.jsonl'] + \\
           [PREDS/f'preds_{ad}_ep{i}.jsonl' for i in range(1, DENEYLER[deney]['epoch'])
            if DENEYLER[deney].get('ara_test', True)]

def tamam_mi(deney):
    n = 50 if HIZLI_TEST else len(test)
    return all(len({r['id'] for r in read_jsonl(f)}) >= n for f in pred_dosyalari(deney))

def bellek_temizle():
    gc.collect(); torch.cuda.empty_cache()

def deney_calistir(deney):
    cfg, ad = DENEYLER[deney], ad_of(deney)
    ckpt = PROJE/'checkpoints'/ad
    print('=' * 70, f'\\n{ad} {cfg}')
    if deney == 'M0':   # eğitimsiz taban model: 0-shot ve few-shot (few-shot prompt uzun -> max_seq 2048)
        test_k = test[:50] if HIZLI_TEST else test
        model, tokenizer = model_yukle(MODEL_ADI, BICIM == 'chat', max_seq=2048)
        FastLanguageModel.for_inference(model)
        tahmin_uret(model, tokenizer, test_k, PREDS/f'preds_{ad}.jsonl', batch_size=EVAL_BATCH,
                    max_new_tokens=MAX_NEW, etiket=ad, bicim=BICIM)
        shots = few_shot_sec(havuz, FEW_SHOT_K)
        print('few-shot örnekleri:', [r['id'] for r in havuz if (r['question'], r['solution']) in shots])
        tahmin_uret(model, tokenizer, test_k, PREDS/f'preds_{ad}_{FEW_SHOT_K}shot.jsonl', batch_size=EVAL_BATCH // 2,
                    max_new_tokens=MAX_NEW, etiket=f'{ad}_{FEW_SHOT_K}shot', bicim=BICIM, shots=shots)
        del model, tokenizer; bellek_temizle()
        return

    # --- veri ---
    egitim = list(havuz)
    for ek_ad in cfg['ek_veri']:
        ek = read_jsonl(DATA/f'{ek_ad}.jsonl')
        assert ek, f'{ek_ad}.jsonl bulunamadı/boş!'
        egitim += ek
        print(f'+ {ek_ad}: {len(ek)}')
    if COZUM == 'llama':
        egitim = cozum_degistir(egitim)
    random.Random(SEED).shuffle(egitim)
    assert not any(e['question'].strip().lower() in TEST_Q for e in egitim), 'TEST SIZINTISI!'
    val_k, test_k = val, test
    if HIZLI_TEST:
        egitim, val_k, test_k = egitim[:200], val[:50], test[:50]
    print('eğitim', len(egitim), '| val', len(val_k), '| test', len(test_k))

    # --- eğitim (bitmişse atla) ---
    bitti = MODELLER/ad/'adapter_config.json'
    if bitti.exists():
        print('Eğitim zaten tamamlanmış, kayıtlı model yükleniyor:', MODELLER/ad)
        model, tokenizer = model_yukle(str(MODELLER/ad), BICIM == 'chat')
    else:
        model, tokenizer = model_yukle(MODEL_ADI, BICIM == 'chat')
        model = FastLanguageModel.get_peft_model(
            model, r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0, bias='none',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            use_gradient_checkpointing='unsloth', random_state=SEED)

        def metne(k):
            if BICIM == 'duz':   # BOS + "Question: <soru>" + yeni satır + "Answer: <çözüm>" + EOS
                return {'text': tokenizer.bos_token + duz_metin(k['question'], k['solution']) + tokenizer.eos_token}
            return {'text': tokenizer.apply_chat_template(
                to_messages(k['question'], k['solution']), tokenize=False)}
        train_ds = Dataset.from_list([metne(k) for k in egitim])
        val_ds = Dataset.from_list([metne(k) for k in val_k])

        class EpochSonuKaydet(TrainerCallback):
            # Her epoch sonunda LoRA'yı ckpt/epoch_k altına kaydeder (M2'nin ara epoch testleri için)
            def on_epoch_end(self, args, state, control, model=None, **kw):
                k = round(state.epoch)
                yol = ckpt/f'epoch_{k}'
                model.save_pretrained(str(yol)); tokenizer.save_pretrained(str(yol))
                print(f'epoch {k} kaydedildi -> {yol}')

        args = SFTConfig(
            output_dir=str(ckpt), dataset_text_field='text',
            save_strategy='steps', save_steps=KAYIT_ADIM, save_total_limit=2,
            eval_strategy='steps' if HIZLI_TEST else 'epoch', eval_steps=KAYIT_ADIM,
            per_device_train_batch_size=BATCH, gradient_accumulation_steps=GRAD_ACC,
            per_device_eval_batch_size=BATCH,
            num_train_epochs=cfg['epoch'], max_steps=20 if HIZLI_TEST else -1,
            learning_rate=LR, lr_scheduler_type='cosine', warmup_ratio=0.03,
            weight_decay=0.01, optim='adamw_8bit',
            fp16=not is_bfloat16_supported(), bf16=is_bfloat16_supported(),
            logging_steps=10, seed=SEED, report_to='none')
        trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=train_ds,
                             eval_dataset=val_ds, args=args, callbacks=[EpochSonuKaydet()])
        # Kayıp yalnızca asistanın çözümünden hesaplansın
        if BICIM == 'duz':
            trainer = train_on_responses_only(trainer, instruction_part='Question:', response_part='Answer:')
        else:
            trainer = train_on_responses_only(
                trainer,
                instruction_part='<|start_header_id|>user<|end_header_id|>\\n\\n',
                response_part='<|start_header_id|>assistant<|end_header_id|>\\n\\n')
        lab = trainer.train_dataset[0]['labels']
        print('maske kontrolü (yalnızca çözüm görünmeli):\\n',
              tokenizer.decode([t for t in lab if t != -100])[:300])

        son = get_last_checkpoint(str(ckpt)) if ckpt.exists() else None
        print('devam edilen checkpoint:', son or 'yok, baştan başlıyor')
        trainer.train(resume_from_checkpoint=son)
        model.save_pretrained(str(MODELLER/ad)); tokenizer.save_pretrained(str(MODELLER/ad))
        (PROJE/'sonuclar').mkdir(exist_ok=True)
        json.dump(trainer.state.log_history, open(PROJE/'sonuclar'/f'log_{ad}.json', 'w'), indent=1)
        for h in trainer.state.log_history:
            if 'eval_loss' in h: print(f"epoch {h['epoch']:.2f}  eval_loss {h['eval_loss']:.4f}")
        del trainer, train_ds, val_ds

    # --- test ---
    FastLanguageModel.for_inference(model)
    tahmin_uret(model, tokenizer, test_k, PREDS/f'preds_{ad}.jsonl',
                batch_size=EVAL_BATCH, max_new_tokens=MAX_NEW, etiket=ad, bicim=BICIM)
    del model, tokenizer; bellek_temizle()

    # --- (M2) ara epoch'lar ---
    for i in (range(1, cfg['epoch']) if cfg.get('ara_test', True) else []):
        ck = ckpt/f'epoch_{i}'
        if not ck.exists(): print('bulunamadı:', ck); continue
        m, t = model_yukle(str(ck), BICIM == 'chat')
        FastLanguageModel.for_inference(m)
        tahmin_uret(m, t, test_k, PREDS/f'preds_{ad}_ep{i}.jsonl',
                    batch_size=EVAL_BATCH, max_new_tokens=MAX_NEW, etiket=f'{ad}_ep{i}', bicim=BICIM)
        del m, t; bellek_temizle()
"""),
    md("## Tüm deneyleri çalıştır"),
    code("""
import time
hatalar = {}
for ETIKET, SECIM, VAR_K, d in calisma_plani():
    if tamam_mi(d):
        print(f'{ad_of(d)}: zaten tamamlanmış, atlanıyor'); continue
    t0 = time.time()
    try:
        deney_calistir(d)
        print(f'{ad_of(d)} bitti: {(time.time() - t0) / 60:.1f} dk')
    except Exception as e:
        traceback.print_exc()
        hatalar[ad_of(d)] = repr(e)
        print(f'!!! {ad_of(d)} hata verdi, sonraki deneye geçiliyor')
    finally:
        bellek_temizle()
print('\\nHata veren deneyler:', hatalar or 'yok')
"""),
    md("## Özet"),
    code("""
print(f"{'model':16s} {'n':>5s} {'strict':>8s} {'flexible':>9s} {'medyan uzunluk':>15s}")
for ETIKET, SECIM, VAR_K, d in calisma_plani():
    for f in pred_dosyalari(d):
        rs = read_jsonl(f)
        if not rs: print(f'{f.stem[6:]:16s}  (yok)'); continue
        n = len(rs)
        L = sorted(len(r['cikti']) for r in rs)
        print(f"{f.stem[6:]:16s} {n:5d} {sum(r['dogru_strict'] for r in rs)/n:8.2%} "
              f"{sum(r['dogru_flexible'] for r in rs)/n:9.2%} {L[n // 2]:15d}")
"""),
])

# ---------------------------------------------------------------------------
nb03 = nb([
    md("""
# 03 — Sentetik veri üretimi (yerel öğretmen model, Colab L4)

Öğretmen model Colab'da çalışır:
**Qwen3-14B-AWQ + vLLM** (L4'e sığar; limit yok). Her tohum için ayrı istek, tohum başına
`N_ADAY` aday üretilir; doğrulama PC'de `dogrula.py` ile yapılır (ilk geçerli aday seçilir).

1. Çalışma zamanı: **L4 GPU**. İlk hücre vLLM'i kurar (birkaç dakika). Kurulumdan sonra Colab
   "oturumu yeniden başlat" derse yeniden başlatıp **kurulum hücresi hariç** devam et.
2. İlk çalıştırmada PC'deki `data/tohum_1.jsonl`, `tohum_2.jsonl`, `tohum_3.jsonl` dosyalarını seçmeni ister (bir kez).
3. Önce `HIZLI_TEST = True` (yöntem başına 20 tohum) ile dene, çıktıya bak, sonra tam koşu.
4. Çıktılar Drive'a parça parça yazılır; Colab koparsa yeniden çalıştır, kaldığı yerden devam eder.
5. Bitince `ham_1/2/3.jsonl` dosyalarını indir → PC'de `data/` → `python sentetik/dogrula.py --yontem 1` (2, 3).
"""),
    code("""
%%capture
!pip install vllm
"""),
    ORTAK, PROMPTLAR, DRIVE,
    code("""
# Tohum dosyaları (PC'de embedding ile seçildi): Drive'da yoksa YA DA sayısı TOHUM_SAYISI'ndan farklıysa
# (eski sürüm) bilgisayarından seçmeni ister.
import re
TOHUM_SAYISI = 5000   # sentetik/config.py içindeki N_TOHUM ile aynı olmalı
eksik = [y for y in (1, 2, 3) if not (DATA/f'tohum_{y}.jsonl').exists()
         or len(read_jsonl(DATA/f'tohum_{y}.jsonl')) != TOHUM_SAYISI]
if eksik:
    from google.colab import files
    print('PC\\'deki data/ klasöründen şunları seç:', [f'tohum_{y}.jsonl' for y in eksik])
    for ad_dosya, icerik in files.upload().items():
        m = re.search(r'tohum_(\\d)', ad_dosya)
        if m: (DATA/f'tohum_{m.group(1)}.jsonl').write_bytes(icerik); print('kaydedildi:', ad_dosya)
print({y: len(read_jsonl(DATA/f'tohum_{y}.jsonl')) for y in (1, 2, 3)})
"""),
    code("""
OGRETMEN = 'Qwen/Qwen3-14B-AWQ'   # alternatif (daha hızlı, daha zayıf): 'Qwen/Qwen3-8B'
YONTEMLER = [1, 2, 3]
DUSUNME = True        # Qwen3 düşünme modu: üretim, bağımsız çözüm ve val ölçümünde. Daha doğru ama çok daha yavaş.
N_ADAY = 2            # tohum başına kaç aday (düşünme kapalıyken 3 adayla tohumların %60-80'i geçerliydi;
                      # düşünme açıkken HIZLI_TEST'teki geçerli oranına göre ayarla)
SICAKLIK = 0.6 if DUSUNME else 0.8          # Qwen3 önerisi: düşünmede 0.6, top_k 20
MAX_TOKENS = 8192 if DUSUNME else 1200      # üretim: düşünce + JSON
COZ_MAX = 6144 if DUSUNME else 1024         # bağımsız çözüm: düşünce + çözüm
PARCA = 200           # kaç tohumda bir Drive'a yazılsın (koparsa en fazla bu kadarı tekrar üretilir)
HIZLI_TEST = False    # True: yöntem başına 20 tohum, çıktı ham_{y}_hizli.jsonl
SIFIRLA = []          # ör. [1]: o yöntemin Drive'daki eski ham/hatali dosyalarını *_eski_<zaman> adıyla kenara
                      # alır ve baştan üretir (prompt değiştiyse). Bir kez çalıştırdıktan sonra [] yap.
"""),
    code("""
from vllm import LLM, SamplingParams
llm = LLM(model=OGRETMEN, max_model_len=12288 if DUSUNME else 4096, gpu_memory_utilization=0.90, seed=1234)
tok = llm.get_tokenizer()
sp = SamplingParams(n=N_ADAY, temperature=SICAKLIK, top_p=0.95, top_k=20, max_tokens=MAX_TOKENS, seed=1234)
# bağımsız çözüm / val ölçümü: düşünme açıkken Qwen greedy önermiyor (tekrara girer) -> 0.6 + sabit seed
sp_coz = (SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=COZ_MAX, seed=1234) if DUSUNME
          else SamplingParams(temperature=0, max_tokens=COZ_MAX))
"""),
    md("""
## (İsteğe bağlı, 1–2 dk) Öğretmen GSM8K'da ne kadar başarılı?
Öğretmen modeli val kümesinden 200 soruda, üretimdeki düşünme ayarıyla ölçer. ~%90 altı çıkarsa başka model düşün.
"""),
    code("""
from ortak import SYSTEM_PROMPT, extract_strict, extract_flexible, is_correct
from promptlar import dusunceyi_ayir
olc = val[:200]
ps = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT},
                               {'role': 'user', 'content': k['question']}],
                              tokenize=False, add_generation_prompt=True, enable_thinking=DUSUNME) for k in olc]
out = [dusunceyi_ayir(o.outputs[0].text) or '' for o in llm.generate(ps, sp_coz, use_tqdm=True)]
st = sum(is_correct(extract_strict(m), k['gold']) for k, m in zip(olc, out))
fl = sum(is_correct(extract_flexible(m), k['gold']) for k, m in zip(olc, out))
print(f'{OGRETMEN} | düşünme={DUSUNME} | val {len(olc)} soru | strict {st/len(olc):.1%} | flexible {fl/len(olc):.1%}')
"""),
    code("""
import time, datetime as dt
from promptlar import istek_promptu, json_ayikla, dusunceyi_ayir
from ortak import SYSTEM_PROMPT, extract_strict, extract_flexible
from ortak import append_jsonl
havuz_d = {k['id']: k for k in havuz}

def sohbet(icerik, sistem=None):
    m = ([{'role': 'system', 'content': sistem}] if sistem else []) + [{'role': 'user', 'content': icerik}]
    return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=DUSUNME)

def bagimsiz_coz(satirlar, y):
    # Üretilen her soruyu öğretmene ÇÖZÜMÜNÜ GÖSTERMEDEN sıfırdan çözdürür; cevabı satıra yazar.
    # dogrula.py bu cevap üretilen cevapla tutmazsa örneği eler (belirsiz/tutarsız soruları yakalar).
    if not satirlar: return
    ps = [tok.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT},
                                   {'role': 'user', 'content': r['question']}],
                                  tokenize=False, add_generation_prompt=True, enable_thinking=DUSUNME)
          for r in satirlar]
    for r, o in zip(satirlar, llm.generate(ps, sp_coz, use_tqdm=True)):
        m = dusunceyi_ayir(o.outputs[0].text)   # None = düşünce yarıda kesildi -> cevap yok (dogrula eler)
        r['bagimsiz_cevap'] = (extract_strict(m) or extract_flexible(m)) if m else 'KESILDI'

def prompt_yap(y, t):
    msgs = [{'role': 'user', 'content': istek_promptu(y, [t], havuz_d)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=DUSUNME)

ek_ad = '_hizli' if HIZLI_TEST else ''
for y in SIFIRLA:
    damga = dt.datetime.now().strftime('%m%d_%H%M')
    for f in (DATA/f'ham_{y}{ek_ad}.jsonl', DATA/f'hatali_{y}.jsonl'):
        if f.exists():
            f.rename(f.with_name(f'{f.stem}_eski_{damga}.jsonl')); print('kenara alındı:', f.name)

for y in YONTEMLER:
    tohumlar = read_jsonl(DATA/f'tohum_{y}.jsonl')
    if HIZLI_TEST: tohumlar = tohumlar[:20]
    cikti = DATA/f"ham_{y}{'_hizli' if HIZLI_TEST else ''}.jsonl"
    bitmis = {r['seed_id'] for r in read_jsonl(cikti)}
    kalan = [t for t in tohumlar if t['seed_id'] not in bitmis]
    print(f'yöntem {y}: toplam={len(tohumlar)} biten={len(bitmis)} kalan={len(kalan)}')
    for s in range(0, len(kalan), PARCA):
        parca = kalan[s:s + PARCA]
        t0 = time.time()
        sonuc = llm.generate([prompt_yap(y, t) for t in parca], sp, use_tqdm=True)
        satirlar, bos, hatalilar = [], 0, []
        for t, r in zip(parca, sonuc):
            for j, o in enumerate(r.outputs):
                cevap = dusunceyi_ayir(o.text)   # düşünceyi at; yarıda kesildiyse None
                d = json_ayikla(cevap) if cevap is not None else None
                if d is None:
                    bos += 1
                    hatalilar.append({'seed_id': t['seed_id'], 'aday': j, 'bitis': o.finish_reason, 'metin': o.text})
                    continue
                satirlar.append({**d, 'task_id': t['seed_id'], 'seed_id': t['seed_id'], 'yontem': y,
                                 'kaynak_ids': t['kaynak_ids'], 'tip': t.get('tip'), 'aday': j,
                                 'model': OGRETMEN, 'dusunme': DUSUNME,
                                 'dusunme_token': len(o.token_ids), 'zaman': dt.datetime.now().isoformat(timespec='seconds')})
        bagimsiz_coz(satirlar, y)       # ikinci geçiş: bağımsız yeniden çözüm
        append_jsonl(cikti, satirlar)   # her parçadan sonra Drive'a yazılır
        append_jsonl(DATA/f'hatali_{y}.jsonl', hatalilar)   # çözümlenemeyen ham çıktılar (inceleme için)
        print(f'  [{min(s + PARCA, len(kalan))}/{len(kalan)}] +{len(satirlar)} aday Drive\\'a kaydedildi '
              f'({bos} çözümlenemedi), {time.time() - t0:.0f} sn')
        if hatalilar:
            h = hatalilar[0]
            print(f"  ÖRNEK ÇÖZÜMLENEMEYEN ({h['seed_id']}, bitiş={h['bitis']}):\\n{h['metin'][-800:]}\\n")
        n_aday = len(parca) * N_ADAY
        if bos > 0.5 * n_aday:
            raise RuntimeError(f'Adayların {bos}/{n_aday} tanesi çözümlenemedi; boşa GPU harcamamak için '
                               f'durduruldu. Yukarıdaki örneği ve data/hatali_{y}.jsonl dosyasını Claude\\'a göster.')
"""),
    code("""
# İlk birkaç adaya göz at
for r in read_jsonl(DATA/f"ham_{YONTEMLER[0]}{'_hizli' if HIZLI_TEST else ''}.jsonl")[:3]:
    print('='*90); print(r['question']); print('---'); print(r['solution'])
    print('final:', r['final_answer'], '| code:', r['python_code'][:200])
"""),
    code("""
# PC'ye indir -> kolektif_proje/data/ klasörüne koy, sonra: python sentetik/dogrula.py --yontem 1 (2, 3)
from google.colab import files
for y in YONTEMLER:
    files.download(str(DATA/f"ham_{y}{'_hizli' if HIZLI_TEST else ''}.jsonl"))
"""),
])

# ---------------------------------------------------------------------------
nb04 = nb([
    md("""
# 04 — Llama'nın kendi çözümleri (rejection sampling)

Her soruya **Llama-3.2-1B-Instruct**'tan `N_ORNEK` çözüm örneklenir (sıcaklıkla); `#### cevap`ı doğru
olanlar saklanır. Notebook 01'de `COZUM = 'llama'` seçilince eğitim hedefi olarak GSM8K/Qwen
çözümleri yerine bu çözümler kullanılır (model kendi tarzını korur).

- Sorular: orijinal train havuzu (6973) + `sentetik_1/2/3` (3000'er). Doğru cevaplar zaten biliniyor.
- Çıktı Drive'da: `data/cozum_{kaynak}.jsonl` (id, gold, n_dogru, birbirinden farklı doğru çözümler).
- Çalışma zamanı: **L4** (T4 de olur, daha yavaş). İlk hücre vLLM'i kurar; Colab yeniden başlat derse
  yeniden başlatıp **kurulum hücresi hariç** devam et.
- Önce `HIZLI_TEST = True` (kaynak başına 50 soru) ile dene.
- Parça parça Drive'a yazılır; Colab koparsa yeniden çalıştır, kaldığı yerden devam eder.
"""),
    code("""
%%capture
!pip install vllm
"""),
    ORTAK, DRIVE,
    code("""
OGRENCI = 'unsloth/Llama-3.2-1B-Instruct'
KAYNAKLAR = ['orijinal', 'sentetik_1', 'sentetik_2', 'sentetik_3']
N_ORNEK = 8           # soru başına kaç çözüm örneklensin
SICAKLIK = 0.8
MAX_TOKENS = 768      # testteki MAX_NEW ile aynı; yarıda kesilen çözüm sayılmaz
PARCA = 1000          # kaç soruda bir Drive'a yazılsın
EK_ORNEK = 24         # 2. tur: ilk turda çözülemeyenlere ek deneme (eğitimde kullanılır). 0 = kapalı
N_IPUCU = 8           # 3. tur: hâlâ çözülemeyenlere cevap ipucuyla deneme (YALNIZCA analiz). 0 = kapalı
HIZLI_TEST = False    # True: kaynak başına 50 soru, çıktı cozum_{kaynak}_hizli.jsonl
"""),
    code("""
# Sentetik dosyalar Drive'da yoksa (01 çalıştıysa zaten vardır) bilgisayarından seçmeni ister.
import re
eksik = [k for k in KAYNAKLAR if k != 'orijinal' and not (DATA/f'{k}.jsonl').exists()]
if eksik:
    from google.colab import files
    print('PC\\'deki data/ klasöründen şunları seç:', [f'{a}.jsonl' for a in eksik])
    for ad_dosya, icerik in files.upload().items():
        m = re.search(r'sentetik_\\d', ad_dosya)
        if m: (DATA/f'{m.group()}.jsonl').write_bytes(icerik); print('kaydedildi:', m.group())

def sorular(kaynak):
    return havuz if kaynak == 'orijinal' else read_jsonl(DATA/f'{kaynak}.jsonl')
print({k: len(sorular(k)) for k in KAYNAKLAR})
"""),
    code("""
from vllm import LLM, SamplingParams
llm = LLM(model=OGRENCI, max_model_len=2048, gpu_memory_utilization=0.85, seed=1234)
tok = llm.get_tokenizer()
sp = SamplingParams(n=N_ORNEK, temperature=SICAKLIK, top_p=0.95, max_tokens=MAX_TOKENS, seed=1234)
"""),
    code("""
import time
from ortak import to_messages, extract_strict, is_correct, append_jsonl, cozum_sorunu

def prompt_yap(q):
    # date_string: Llama şablonu bugünün tarihini sisteme yazar; sabitleyelim (tekrarlanabilirlik)
    return tok.apply_chat_template(to_messages(q), tokenize=False, add_generation_prompt=True,
                                   date_string='26 Jul 2024')

def degerlendir(k, o):
    # Yarıda kesilmeyen, '#### cevap'ı doğru olan ve temizlik kontrolünden geçen çözümleri (tekrarsız) saklar.
    # cozum_sorunu: '####' tek ve son satırda olmalı; basit eşitliklerde hesap hatası olmamalı
    # (yanlış hesapla şans eseri doğru cevap).
    dogru, n_dogru, elenen = [], 0, {'format': 0, 'hesap': 0}
    for c in o.outputs:
        t = c.text.strip()
        if c.finish_reason == 'stop' and is_correct(extract_strict(t), k['gold']):
            n_dogru += 1
            sorun = cozum_sorunu(t)
            if sorun: elenen[sorun] += 1
            elif t not in dogru: dogru.append(t)
    return {'id': k['id'], 'gold': k['gold'], 'n': len(o.outputs), 'n_dogru': n_dogru,
            'elenen': elenen, 'cozumler': dogru}

print('örnek prompt:\\n', prompt_yap('What is 2+3?'))
ek = '_hizli' if HIZLI_TEST else ''
for kaynak in KAYNAKLAR:
    qs = sorular(kaynak)[:50] if HIZLI_TEST else sorular(kaynak)
    cikti = DATA/f'cozum_{kaynak}{ek}.jsonl'
    bitmis = {r['id'] for r in read_jsonl(cikti)}
    kalan = [k for k in qs if k['id'] not in bitmis]
    print(f'{kaynak}: toplam={len(qs)} biten={len(bitmis)} kalan={len(kalan)}')
    for s in range(0, len(kalan), PARCA):
        parca, t0 = kalan[s:s + PARCA], time.time()
        sonuc = llm.generate([prompt_yap(k['question']) for k in parca], sp, use_tqdm=True)
        satirlar = [degerlendir(k, o) for k, o in zip(parca, sonuc)]
        append_jsonl(cikti, satirlar)
        en_az1 = sum(r['n_dogru'] > 0 for r in satirlar)
        print(f"  [{min(s + PARCA, len(kalan))}/{len(kalan)}] Drive'a kaydedildi | en az 1 doğru: "
              f"{en_az1}/{len(satirlar)} | {time.time() - t0:.0f} sn")
"""),
    md("""
## 2. tur: çözülemeyenlere ek deneme (eğitimde KULLANILIR)
İlk turda hiç temiz doğru çözümü çıkmayan sorulara `EK_ORNEK` deneme daha yapılır (farklı seed).
Sonuç `cozum_{kaynak}_ek.jsonl`'a yazılır; notebook 01 bunu ana dosyayla birleştirir.
"""),
    code("""
sp_ek = SamplingParams(n=EK_ORNEK, temperature=SICAKLIK, top_p=0.95, max_tokens=MAX_TOKENS, seed=5678)

def tur_calistir(kaynak, adaylar, cikti, prompt_fn, sp_, degerlendir_fn, etiket):
    bitmis = {r['id'] for r in read_jsonl(cikti)}
    kalan = [k for k in adaylar if k['id'] not in bitmis]
    print(f'{kaynak} [{etiket}]: aday={len(adaylar)} biten={len(bitmis)} kalan={len(kalan)}')
    for s in range(0, len(kalan), PARCA):
        parca, t0 = kalan[s:s + PARCA], time.time()
        sonuc = llm.generate([prompt_fn(k) for k in parca], sp_, use_tqdm=True)
        satirlar = [degerlendir_fn(k, o) for k, o in zip(parca, sonuc)]
        append_jsonl(cikti, satirlar)
        print(f"  [{min(s + PARCA, len(kalan))}/{len(kalan)}] Drive'a kaydedildi | kurtarılan: "
              f"{sum(bool(r['cozumler']) for r in satirlar)}/{len(satirlar)} | {time.time() - t0:.0f} sn")

def cozumsuzler(kaynak, *dosya_ekleri):
    # verilen dosyaların hiçbirinde temiz doğru çözümü olmayan sorular
    cozulen = set()
    for e in dosya_ekleri:
        cozulen |= {r['id'] for r in read_jsonl(DATA/f'cozum_{kaynak}{e}.jsonl') if r['cozumler']}
    qs = sorular(kaynak)[:50] if HIZLI_TEST else sorular(kaynak)
    return [k for k in qs if k['id'] not in cozulen]

if EK_ORNEK:
    for kaynak in KAYNAKLAR:
        tur_calistir(kaynak, cozumsuzler(kaynak, ek), DATA/f'cozum_{kaynak}_ek{ek}.jsonl',
                     lambda k: prompt_yap(k['question']), sp_ek, degerlendir, 'ek deneme')
"""),
    md("""
## 3. tur: ipuçlu çözüm — yalnızca analiz için (eğitimde KULLANILMAZ)
Hâlâ çözülemeyen sorularda Llama'ya **sadece doğru cevap** ipucu olarak verilir (STaR "rationalization").
Sonuç `cozum_{kaynak}_ipucu.jsonl`'a yazılır; notebook 01 bu dosyayı okumaz. Rapor için:
"Llama çözemediği soruların kaçını cevabı bilince gerekçelendirebiliyor?"
"""),
    code("""
import re
sp_ipucu = SamplingParams(n=N_IPUCU, temperature=SICAKLIK, top_p=0.95, max_tokens=MAX_TOKENS, seed=9012)
IPUCU_ATIF = re.compile(r"\\b(hint|given (final )?answer|correct (final )?answer is|we (already )?know (that )?the "
                        r"(final )?answer|the answer (is|was) given|as (stated|given) in the (question|problem))\\b", re.I)

def ipucu_prompt(k):
    q = (k['question'] + f"\\n\\nHint: the correct final answer is {k['gold']}. Write the full step-by-step "
         "solution that leads to it, as if you solved it yourself. Do not mention this hint.")
    return prompt_yap(q)

def ipucu_degerlendir(k, o):
    r = degerlendir(k, o)
    temiz = [t for t in r['cozumler'] if not IPUCU_ATIF.search(t)]
    r['elenen']['ipucu_atfi'] = len(r['cozumler']) - len(temiz)
    r['cozumler'] = temiz
    return r

if N_IPUCU:
    for kaynak in KAYNAKLAR:
        tur_calistir(kaynak, cozumsuzler(kaynak, ek, f'_ek{ek}'), DATA/f'cozum_{kaynak}_ipucu{ek}.jsonl',
                     ipucu_prompt, sp_ipucu, ipucu_degerlendir, 'ipucu')
"""),
    md("## Özet (rapor için: Llama hangi kaynağın sorularını ne kadar çözebiliyor?)"),
    code("""
print(f"{'kaynak':12s} {'soru':>5s} {'ort. doğru oranı':>17s} {'en az 1 doğru':>14s} "
      f"{'kullanılabilir':>15s} {'elenen format/hesap':>20s}")
for kaynak in KAYNAKLAR:
    rs = read_jsonl(DATA/f'cozum_{kaynak}{ek}.jsonl')
    if not rs: continue
    n = len(rs)
    ef = sum(r['elenen']['format'] for r in rs); eh = sum(r['elenen']['hesap'] for r in rs)
    print(f"{kaynak:12s} {n:5d} {sum(r['n_dogru'] / r['n'] for r in rs) / n:17.1%} "
          f"{sum(r['n_dogru'] > 0 for r in rs) / n:14.1%} {sum(bool(r['cozumler']) for r in rs) / n:15.1%} "
          f"{ef:>12d}/{eh:<7d}")
print('kullanılabilir = temizlik kontrolünden geçen en az bir doğru çözümü olan sorular (1. tur)')

print(f"\\n{'kaynak':12s} {'soru':>5s} {'1. tur':>8s} {'+ek deneme':>11s} {'eğitimde':>9s} {'ipucuyla':>9s} {'hiç':>6s}")
for kaynak in KAYNAKLAR:
    qs = sorular(kaynak)[:50] if HIZLI_TEST else sorular(kaynak)
    cozulen = lambda e: {r['id'] for r in read_jsonl(DATA/f'cozum_{kaynak}{e}.jsonl') if r['cozumler']}
    t1, t2, t3 = cozulen(ek), cozulen(f'_ek{ek}'), cozulen(f'_ipucu{ek}')
    n = len(qs)
    print(f"{kaynak:12s} {n:5d} {len(t1):8d} {len(t2):11d} {len(t1 | t2) / n:9.1%} {len(t3):9d} "
          f"{n - len(t1 | t2 | t3):6d}")
print('eğitimde = 1. tur + ek deneme (ipuçlu çözümler eğitime GİRMEZ)')
ip = [r for k in KAYNAKLAR for r in read_jsonl(DATA/f'cozum_{k}_ipucu{ek}.jsonl') if r['cozumler']]
if ip: print('\\nörnek ipuçlu çözüm (', ip[0]['id'], '):\\n', ip[0]['cozumler'][0])
r = next((r for r in read_jsonl(DATA/f'cozum_{KAYNAKLAR[0]}{ek}.jsonl') if r['cozumler']), None)
if r: print('\\nörnek doğru çözüm (', r['id'], '):\\n', r['cozumler'][0])
"""),
    code("""
# (İsteğe bağlı) PC'ye indir -> data/ klasörüne koy; Claude çözümleri inceleyebilir.
from google.colab import files
for kaynak in KAYNAKLAR:
    for e in ('', '_ek', '_ipucu'):
        f = DATA/f'cozum_{kaynak}{e}{ek}.jsonl'
        if f.exists(): files.download(str(f))
"""),
])

# ---------------------------------------------------------------------------
for ad, n in [("00_taban_ve_zorluk", nb00), ("01_egitim", nb01),
              ("03_sentetik_uretim_yerel", nb03), ("04_llama_cozumleri", nb04)]:
    (OUT / f"{ad}.ipynb").write_text(json.dumps(n, ensure_ascii=False, indent=1), encoding="utf-8")
    print("yazıldı:", ad)
