"""PC (sentetik üretim) ve Colab (eğitim/değerlendirme) tarafında ORTAK kullanılan yardımcılar.

Cevap ayıklama, çözüm temizleme ve sohbet formatı her yerde birebir aynı olsun diye
tek bir dosyada tutulur. Colab'da Drive'dan `sys.path` ile import edilir.

Veri kaydı formatı (tüm .jsonl dosyaları):
    {"id": "train_12", "question": "...", "solution": "adım\\nadım\\n#### 42",
     "gold": "42", "adim": 3}
"""
from __future__ import annotations

import json
import random
import math
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Sabitler
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a helpful math assistant. Solve the problem step by step, "
    "one short calculation per line. End your answer with a final line "
    "of the form '#### <number>'."
)
VAL_SIZE = 500
SPLIT_SEED = 42

_NUM = r"-?[\d,]*\.?\d+"
_CALC_RE = re.compile(r"<<[^>]*>>")
_STRICT_RE = re.compile(r"####\s*\$?\s*(" + _NUM + ")")
_ANY_NUM_RE = re.compile(_NUM)


# ---------------------------------------------------------------------------
# JSONL
# ---------------------------------------------------------------------------
def read_jsonl(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Sayı / cevap işlemleri
# ---------------------------------------------------------------------------
def normalize_number(s) -> str | None:
    """'1,234.50' -> '1234.5', '42.0' -> '42'. Sayı değilse None."""
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        x = float(s)
    except ValueError:
        return None
    if x != x or x in (float("inf"), float("-inf")):
        return None
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.6f}".rstrip("0").rstrip(".")


def extract_strict(text: str) -> str | None:
    """'#### N' kalıbındaki (son) sayı."""
    m = _STRICT_RE.findall(text or "")
    return normalize_number(m[-1]) if m else None


def extract_flexible(text: str) -> str | None:
    """Çıktıdaki son sayı."""
    m = _ANY_NUM_RE.findall(text or "")
    return normalize_number(m[-1]) if m else None


def is_correct(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Llama'nın kendi çözümleri (notebook 04, rejection sampling) için temizlik kontrolü
# ---------------------------------------------------------------------------
_ESITLIK_RE = re.compile(
    r"(?<![\w.])\$?(\d[\d,]*\.?\d*)\s*(%?)\s*([+\-−*/x×÷])\s*\$?(\d[\d,]*\.?\d*)\s*(%?)\s*=\s*\$?(-?\d[\d,]*\.?\d*)(%?)")


def aritmetik_hatalari(metin: str) -> list[str]:
    """Metindeki 'a op b = c' biçimli basit eşitliklerden hesabı yanlış olanları döner.
    Yuvarlamaya izin verir (%1 ya da 0.01). Yüzdeler (20% x 50) 0.20 sayılır. Belirsiz
    durumları atlar: zincirleme ifadenin parçası ('2 + 3 * 4 = 14'), kesirli/karma sayılar
    ('1 1/2', '= 5/6'), sayıya yapışık harf ('= 5A')."""
    metin = metin or ""
    hatalar = []
    for m in _ESITLIK_RE.finditer(metin):
        once = metin[max(0, m.start() - 3):m.start()]
        sonra = metin[m.end():m.end() + 2]
        if re.search(r"[+\-−*/x×÷(]\s*$", once) or re.search(r"\d[ \t]$", once):
            continue                                  # zincirin parçası ya da karma sayı (1 1/2)
        if re.match(r"\s*/|[A-Za-z]|\s\d+/", sonra) or re.match(r"\s*\d+/", metin[m.end():m.end() + 6]):
            continue                                  # sonuç kesir (5/6) ya da '5A' gibi
        if re.match(r"\s*/\s*\d", metin[m.end(4) + len(m.group(5)):m.end(4) + len(m.group(5)) + 4]):
            continue
        try:
            x, y, c = (float(g.replace(",", "").rstrip(".")) for g in (m.group(1), m.group(4), m.group(6)))
        except ValueError:
            continue
        if m.group(2): x /= 100
        if m.group(5): y /= 100
        if m.group(7) and (m.group(2) or m.group(5)): c /= 100   # '100 - 50 = 50%' yüzde puanı
        op = m.group(3)
        if op == "+":
            v = x + y
        elif op in "-−":
            v = x - y
        elif op in "*x×":
            v = x * y
        else:
            if y == 0:
                continue
            v = x / y
        yakin = lambda u: abs(u - c) <= max(0.01, 0.01 * abs(c))
        if yakin(v) or yakin(v * 100):                      # v*100: yüzde puanı ya da cent ($1 / 2 = 50 cents)
            continue
        if op in "/÷" and (yakin(math.floor(v)) or yakin(math.ceil(v))):
            continue                                        # tam bölme: '17/3 = 5' (5 tam kutu)
        hatalar.append(m.group(0).strip())
    return hatalar


def cozum_sorunu(metin: str) -> str | None:
    """Doğru cevaplı bir model çözümünü eğitimde kullanmaya engel bir sorun varsa nedenini döner.
    - '####' tam bir kez ve son satırda olmalı (başlık olarak kullanılmamalı)
    - basit eşitliklerde hesap hatası olmamalı (yanlış hesapla 'şans eseri' doğru cevap)"""
    t = (metin or "").strip()
    if t.count("####") != 1 or not t.splitlines()[-1].lstrip().startswith("####"):
        return "format"
    if aritmetik_hatalari(t):
        return "hesap"
    return None


# ---------------------------------------------------------------------------
# GSM8K çözüm temizleme
# ---------------------------------------------------------------------------
def count_steps(raw_answer: str) -> int:
    """Orijinal GSM8K çözümündeki adım sayısı: <<..>> hesap etiketi sayısı,
    hiç yoksa #### öncesindeki boş olmayan satır sayısı."""
    n = len(_CALC_RE.findall(raw_answer))
    if n == 0:
        body = raw_answer.split("####")[0]
        n = len([l for l in body.splitlines() if l.strip()])
    return max(n, 1)


def clean_solution(raw_answer: str) -> tuple[str, str]:
    """GSM8K çözümünü tek tip formata çevirir.
    Döner: (temiz_cozum, gold)  temiz_cozum son satırı '#### N'."""
    body, _, final = raw_answer.rpartition("####")
    gold = normalize_number(final)
    body = _CALC_RE.sub("", body)
    lines = [re.sub(r"[ \t]+", " ", l).strip() for l in body.splitlines()]
    lines = [l for l in lines if l]
    return "\n".join(lines + [f"#### {gold}"]), gold


def solution_steps(solution: str) -> int:
    """Temizlenmiş/sentetik çözümde '####' öncesindeki satır sayısı."""
    body = solution.split("####")[0]
    return len([l for l in body.splitlines() if l.strip()])


# ---------------------------------------------------------------------------
# GSM8K yükleme ve sabit bölme
# ---------------------------------------------------------------------------
def _record(prefix: str, i: int, ex: dict) -> dict:
    sol, gold = clean_solution(ex["answer"])
    return {
        "id": f"{prefix}_{i}",
        "question": ex["question"].strip(),
        "solution": sol,
        "gold": gold,
        "adim": count_steps(ex["answer"]),
    }


def bolme_yap(n_train: int = 7473, seed: int = SPLIT_SEED, val_size: int = VAL_SIZE) -> dict:
    """Train'den val'e ayrılacak soruları seçer. Sonuç bolme.json olarak kaydedilir.
    GSM8K'da hazır id yok; id = HF 'openai/gsm8k' (main) içindeki satır sırası (0'dan)."""
    idx = list(range(n_train))
    random.Random(seed).shuffle(idx)
    return {
        "aciklama": "val_ids train'den ayrılan doğrulama soruları; geri kalan train = havuz. "
                    "train_i / test_i = openai/gsm8k (main) ilgili split'in i. satırı (0'dan).",
        "seed": seed, "val_size": val_size,
        "val_ids": [f"train_{i}" for i in sorted(idx[:val_size])],
    }


def load_gsm8k_split(bolme: dict | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Döner: (train_havuz, val, test). bolme verilmezse bolme_yap() ile oluşturulur."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main")
    train = [_record("train", i, ex) for i, ex in enumerate(ds["train"])]
    test = [_record("test", i, ex) for i, ex in enumerate(ds["test"])]
    bolme = bolme or bolme_yap(len(train))
    val_ids = set(bolme["val_ids"])
    val = [k for k in train if k["id"] in val_ids]
    havuz = [k for k in train if k["id"] not in val_ids]
    return havuz, val, test


# ---------------------------------------------------------------------------
# Sohbet formatı
# ---------------------------------------------------------------------------
def to_messages(question: str, solution: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]
    if solution is not None:
        msgs.append({"role": "assistant", "content": solution.strip()})
    return msgs


# ---------------------------------------------------------------------------
# Düz metin formatı (base model için; sohbet şablonu yok)
#   Question: <soru>
#   Answer: <adım adım çözüm, son satır '#### N'>
# Few-shot'ta örnekler aynı formatta, aralarında boş satırla öne eklenir.
# ---------------------------------------------------------------------------
def duz_metin(question: str, solution: str | None = None, shots=()) -> str:
    s = "".join(f"Question: {q.strip()}\nAnswer: {a.strip()}\n\n" for q, a in shots)
    s += f"Question: {question.strip()}\nAnswer:"
    if solution is not None:
        s += " " + solution.strip()
    return s


def duz_kes(text: str) -> str:
    """Base model çözümden sonra yeni bir 'Question:' yazmaya devam ederse orayı keser."""
    i = (text or "").find("Question:")
    return text if i < 0 else text[:i]


def few_shot_sec(havuz: list[dict], k: int = 8, seed: int = 0) -> list[tuple[str, str]]:
    """Few-shot örnekleri: train havuzundan sabit seed ile, 2-4 adımlı k soru (prompt kısa kalsın)."""
    aday = [r for r in havuz if 2 <= r["adim"] <= 4]
    sec = random.Random(seed).sample(aday, k)
    return [(r["question"], r["solution"]) for r in sec]


# ---------------------------------------------------------------------------
# Colab: toplu çıkarım (torch yalnızca burada, gerektiğinde import edilir)
# ---------------------------------------------------------------------------
def tahmin_uret(model, tokenizer, kayitlar: list[dict], cikti_yolu,
                batch_size: int = 32, max_new_tokens: int = 768,
                etiket: str = "", bicim: str = "chat", shots=()) -> list[dict]:
    """Greedy decoding ile kayıtları çözer, her batch'i cikti_yolu'na EKLER.
    bicim='chat': sohbet şablonu (instruct) | 'duz': Question/Answer düz metin (base), shots ile few-shot.
    Colab koparsa yeniden çağırınca bitmiş id'leri atlar (kaldığı yerden devam).
    Döner: cikti_yolu'ndaki tüm tahmin kayıtları (kayitlar sırasıyla)."""
    import torch
    from tqdm.auto import tqdm

    cikti_yolu = Path(cikti_yolu)
    bitmis = {r["id"] for r in read_jsonl(cikti_yolu)}
    kalan = [k for k in kayitlar if k["id"] not in bitmis]
    print(f"[{etiket}] toplam={len(kayitlar)} biten={len(bitmis)} kalan={len(kalan)}")

    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    eos_ids = [tokenizer.eos_token_id]
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot, int) and eot >= 0 and eot not in eos_ids:
        eos_ids.append(eot)

    if bicim == "duz":
        prompts = {k["id"]: tokenizer.bos_token + duz_metin(k["question"], shots=shots) for k in kalan}
    else:
        prompts = {
            k["id"]: tokenizer.apply_chat_template(
                to_messages(k["question"]), tokenize=False, add_generation_prompt=True)
            for k in kalan
        }
    durdur = dict(stop_strings=["Question:"], tokenizer=tokenizer) if bicim == "duz" else {}
    # Benzer uzunluktakileri birlikte işlemek padding israfını azaltır.
    kalan = sorted(kalan, key=lambda k: len(prompts[k["id"]]))

    for s in tqdm(range(0, len(kalan), batch_size), desc=etiket or "tahmin"):
        batch = kalan[s:s + batch_size]
        enc = tokenizer([prompts[k["id"]] for k in batch], return_tensors="pt",
                        padding=True, add_special_tokens=False).to(model.device)
        gen_args = dict(max_new_tokens=max_new_tokens, do_sample=False,
                        temperature=None, top_p=None, use_cache=True,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids)
        with torch.no_grad():
            try:
                out = model.generate(**enc, **gen_args, **durdur)
            except (TypeError, ValueError) as e:      # stop_strings desteklenmezse: yine doğru, sadece yavaş
                if not durdur: raise
                print("stop_strings kullanılamadı, kesme sonradan yapılacak:", repr(e)[:120])
                durdur = {}
                out = model.generate(**enc, **gen_args)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tokenizer.batch_decode(gen, skip_special_tokens=True)
        if bicim == "duz":
            texts = [duz_kes(t).strip() for t in texts]
        rows = []
        for k, t in zip(batch, texts):
            st, fl = extract_strict(t), extract_flexible(t)
            rows.append({
                "id": k["id"], "gold": k["gold"], "cikti": t,
                "strict": st, "flexible": fl,
                "dogru_strict": is_correct(st, k["gold"]),
                "dogru_flexible": is_correct(fl, k["gold"]),
            })
        append_jsonl(cikti_yolu, rows)

    tum = {r["id"]: r for r in read_jsonl(cikti_yolu)}
    sonuc = [tum[k["id"]] for k in kayitlar if k["id"] in tum]
    n = max(len(sonuc), 1)
    print(f"[{etiket}] strict={sum(r['dogru_strict'] for r in sonuc)/n:.4f} "
          f"flexible={sum(r['dogru_flexible'] for r in sonuc)/n:.4f} (n={len(sonuc)})")
    return sonuc


# ---------------------------------------------------------------------------
# Hızlı kendi kendine test:  python ortak/ortak.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    raw = ("Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
           "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n#### 72")
    sol, gold = clean_solution(raw)
    assert gold == "72", gold
    assert "<<" not in sol and sol.endswith("#### 72"), sol
    assert count_steps(raw) == 2
    assert solution_steps(sol) == 2
    assert extract_strict("so 5+5=10\n#### 1,000") == "1000"
    assert extract_strict("answer is 10") is None
    assert extract_flexible("The answer is $12.50.") == "12.5"
    assert is_correct("12.5", "12.50") and not is_correct(None, "3")
    assert normalize_number("42.0") == "42"
    assert duz_metin("Q1", "a\n#### 3") == "Question: Q1\nAnswer: a\n#### 3"
    assert duz_metin("Q2", shots=[("Q1", "#### 3")]) == "Question: Q1\nAnswer: #### 3\n\nQuestion: Q2\nAnswer:"
    assert duz_kes(" 2+2=4\n#### 4\n\nQuestion: next") == " 2+2=4\n#### 4\n\n"
    print("ortak.py testleri geçti.")
