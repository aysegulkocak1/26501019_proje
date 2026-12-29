"""Üretilen örnekleri doğrular, filtreler ve eğitim dosyasını yazar.

Kullanım:
    python sentetik/dogrula.py --yontem 1
Çıktılar:
    data/sentetik_{y}.jsonl   (tam N_HEDEF örnek, ortak formatta)
    data/elenen_{y}.txt       (geçerli örneği olmayan tohumlar)
    data/rapor_{y}.json       (eleme nedenleri ve istatistikler)

GÜVENLİK NOTU: Öğretmen modelin yazdığı `python_code` ayrı bir Python sürecinde, zaman aşımıyla
çalıştırılır. Kod üretim promptu gereği yalnızca aritmetik içerir; yine de bu dosyayı yalnızca
kendi ürettiğin ham verilerle çalıştır.
"""
from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from hazirla import embed, embed_onbellekli  # noqa: E402
from ortak import (extract_strict, is_correct, normalize_number, read_jsonl,  # noqa: E402
                   solution_steps, write_jsonl)

_SARMALAYICI = (
    "import sys\n"
    "g = {}\n"
    "exec(sys.stdin.read(), g)\n"
    "print(repr(g.get('answer')))\n"
)
_YASAK = re.compile(r"\b(import|open|exec|eval|__\w+__|os\.|sys\.|subprocess|input)\b")


def kodu_calistir(kod: str) -> str | None:
    if not kod or _YASAK.search(kod):
        return None
    try:
        # Windows'ta varsayılan kodlama cp1254: kodda '→' gibi karakter olunca çöküyordu -> UTF-8'e zorla
        p = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", _SARMALAYICI], input=kod,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=C.KOD_ZAMAN_ASIMI)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    return normalize_number(p.stdout.strip().strip("'\""))


def cozum_temizle(sol: str, gold: str) -> str:
    sol = re.sub(r"<<[^>]*>>", "", sol).replace("**", "")
    govde = sol.rsplit("####", 1)[0]
    satirlar = [re.sub(r"[ \t]+", " ", l).strip() for l in govde.splitlines()]
    satirlar = [l for l in satirlar if l]
    return "\n".join(satirlar + [f"#### {gold}"])


_TEREDDUT = re.compile(r"\b(wait|actually|let me (re)?check|re-?evaluate|we adjust|adjust(ing)? (the|to)|"
                       r"this (does not|doesn't) (make sense|work)|mistake|can(no|')t (be )?split|is impossible)\b", re.I)
_ISLEM = re.compile(r"(?<=[\d)%])\s*([+\-*/x×÷])\s*(?=[\d($.])")


# 1'li için daha geniş işlem yakalama: işaretin iki yanında kelime olabilir
# ("3 packs + 2 packs"); "8-foot" gibi tireli kelimeler hariç tutulur.
_ISLEM_GENIS = re.compile(r"(?:(?<=[\d)%])|(?<=\s))([+\-*/x×÷–−])(?=\s|[\d($.])")


def islem_dizisi(cozum: str) -> list[str]:
    """Çözümdeki işlemlerin SIRALI listesi (satır satır, '=' sonrası hariç).
    Ör. ['+', '*', '/', '-']. Aynı dizi = aynı hesap yolu (yeniden boyama)."""
    norm = {"x": "*", "×": "*", "÷": "/", "–": "-", "−": "-"}
    dizi = []
    for satir in cozum.split("####")[0].splitlines():
        sol_taraf = satir.rsplit("=", 1)[0] if "=" in satir else satir
        dizi += [norm.get(o, o) for o in _ISLEM_GENIS.findall(sol_taraf)]
    return dizi


def islem_imzasi(cozum: str) -> Counter:
    """Çözümde sayılar arasındaki işlem işaretlerinin sayımı (ör. {'+': 2, '*': 1})."""
    norm = {"x": "*", "×": "*", "÷": "/"}
    return Counter(norm.get(o, o) for o in _ISLEM.findall(cozum.split("####")[0]))


_ORTAK_BUYUK = {"If", "The", "A", "An", "He", "She", "They", "It", "In", "On", "At", "How", "What",
                "Each", "Every", "There", "This", "That", "After", "Before", "Then", "When", "His",
                "Her", "Their", "For", "Of", "And", "But", "So", "Mr", "Mrs", "Ms", "Dr", "I", "We",
                "You", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
                "January", "February", "March", "April", "May", "June", "July", "August",
                "September", "October", "November", "December"}


def ozel_isimler(metin: str) -> set[str]:
    """Kaba özel isim çıkarımı: büyük harfle başlayan, yaygın kelime olmayan sözcükler."""
    return {w for w in re.findall(r"\b[A-Z][a-z]{2,}\b", metin) if w not in _ORTAK_BUYUK}


def yapistirma_mi(q: str, kaynaklar: list[dict]) -> bool:
    """Yeni soruda birden fazla kaynağın özel isimleri geçiyorsa metinler yapıştırılmıştır."""
    yeni = ozel_isimler(q)
    return sum(bool(yeni & ozel_isimler(k["question"])) for k in kaynaklar) >= 2


def kullanilmayan_ara_sonuc(cozum: str) -> int:
    """'=' ile hesaplanıp sonraki satırlarda ve cevapta hiç kullanılmayan ara sonuç sayısı.
    Çok sayıda boşa hesap = tutarsız / yapıştırılmış soru. Orijinal GSM8K'da >=2 oranı %1.7."""
    govde, _, son = cozum.partition("####")
    satirlar = [x for x in govde.splitlines() if x.strip()]
    cevap = normalize_number(son.strip().split()[0]) if son.strip() else None
    n = 0
    for i, satir in enumerate(satirlar):
        if "=" not in satir:
            continue
        m = re.match(r"\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)", satir.rsplit("=", 1)[1])
        if not m:
            continue
        v = normalize_number(m.group(1))
        if v is None or v == cevap:
            continue
        sonraki = " ".join(satirlar[i + 1:])
        if v not in {normalize_number(x) for x in re.findall(r"\d[\d,]*(?:\.\d+)?", sonraki)}:
            n += 1
    return n


def yuvarlama_mi(cozum: str) -> bool:
    """Son satırdaki tam sayı cevap, çözümdeki son hesaplanan sayının yuvarlanmışı mı?
    (ör. '... = $196.67' sonra '#### 197'), ya da çözümde açıkça 'round' / '≈' geçiyor mu?"""
    govde = cozum.split("####")[0]
    if re.search(r"\brounded\b|\brounding\b|\bround(s)? (up|down|off|to)\b|≈|approximately", govde, re.I):
        return True
    sayilar = re.findall(r"-?\d[\d,]*\.\d+|-?\d[\d,]*", govde)
    if not sayilar:
        return False
    son = normalize_number(sayilar[-1])
    return son is not None and "." in son


def norm_soru(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", q.lower()).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yontem", type=int, choices=[1, 2, 3], required=True)
    ap.add_argument("--hedef", type=int, default=C.N_HEDEF)
    ap.add_argument("--sonek", default="", help="ör. _hizli: ham_1_hizli.jsonl okunur, çıktılar da _hizli ekiyle yazılır")
    ap.add_argument("--yargic", action="store_true", help="1'li: öğretmen-yargıcın RESKIN dediklerini de ele")
    a = ap.parse_args()
    y = a.yontem

    ham = read_jsonl(C.DATA / f"ham_{y}{a.sonek}.jsonl")
    tohumlar = read_jsonl(C.DATA / f"tohum_{y}.jsonl")
    if not ham:
        sys.exit(f"HATA: data/ham_{y}{a.sonek}.jsonl boş.")
    print(f"ham örnek: {len(ham)}")

    neden = Counter()
    adim_min, adim_max = C.ADIM_ARALIGI[y]
    havuz_d = {k["id"]: k for k in read_jsonl(C.DATA / "train_havuz.jsonl")}

    # 1) Biçim ve cevap tutarlılığı (kod çalıştırmadan önceki ucuz kontroller)
    adaylar = []
    for r in ham:
        q, sol = str(r.get("question", "")).strip(), str(r.get("solution", ""))
        st = extract_strict(sol)
        fa = normalize_number(r.get("final_answer"))
        if st is None:
            neden["#### yok"] += 1; continue
        if not is_correct(st, fa):
            neden["#### != final_answer"] += 1; continue
        x = float(st)
        if x < 0 or abs(x - round(x)) > 1e-9:
            neden["tam sayı/negatif değil"] += 1; continue
        if not (C.SORU_UZUNLUK[0] <= len(q) <= C.SORU_UZUNLUK[1]):
            neden["soru uzunluğu"] += 1; continue
        if q.count("?") > 1:
            neden["birden fazla soru"] += 1; continue
        if _TEREDDUT.search(sol):
            neden["çözümde tereddüt (wait/adjust)"] += 1; continue
        if kullanilmayan_ara_sonuc(sol) >= C.BOSA_HESAP_ESIK:
            neden[f"boşa hesaplanan ara sonuç (>={C.BOSA_HESAP_ESIK})"] += 1; continue
        if normalize_number(str(r.get("final_answer"))) == "0":
            neden["cevap 0"] += 1; continue
        if yuvarlama_mi(sol):
            neden["çözümde yuvarlama"] += 1; continue
        n_adim = solution_steps(sol)
        if not (adim_min <= n_adim <= adim_max):
            neden["adım sayısı"] += 1; continue
        if y == 1 and a.yargic and r.get("mantik_yeni") is False:   # öğretmen-yargıç (isteğe bağlı)
            neden["1'li: yargıç RESKIN dedi"] += 1; continue
        if y == 1:   # 1'li: mantık gerçekten değişmiş mi?
            o = havuz_d[r["kaynak_ids"][0]]
            if difflib.SequenceMatcher(None, o["question"].lower(), q.lower()).ratio() > C.ORIJINAL_BENZERLIK_ESIK:
                neden["1'li: orijinale çok benzer"] += 1; continue
            d_yeni, d_orij = islem_dizisi(sol), islem_dizisi(o["solution"])
            if d_yeni and d_yeni == d_orij:
                neden["1'li: işlem dizisi orijinalle aynı"] += 1; continue
            if r.get("tip") == "a" and islem_imzasi(sol) and islem_imzasi(o["solution"]) == islem_imzasi(sol):
                neden["1'li (a): işlemler değişmemiş"] += 1; continue
            if r.get("tip") in ("a", "b") and len(d_yeni) < (len(d_orij) + 1) // 2:
                neden["1'li: soru kısaltılmış (işlemlerin yarısından azı)"] += 1; continue
            if r.get("tip") == "c" and n_adim <= solution_steps(o["solution"]):
                neden["1'li (c): adım eklenmemiş"] += 1; continue
        if y in (2, 3):   # kaynak sorulardan birinin yeniden boyanması mı?
            kaynaklar = [havuz_d[i] for i in r["kaynak_ids"]]
            if max(difflib.SequenceMatcher(None, k["question"].lower(), q.lower()).ratio()
                   for k in kaynaklar) > C.KAYNAK_BENZERLIK_ESIK:
                neden[f"{y}'li: bir kaynağa çok benzer"] += 1; continue
            if yapistirma_mi(q, kaynaklar):
                neden[f"{y}'li: kaynaklar yapıştırılmış"] += 1; continue
            imza = islem_imzasi(sol)
            if imza and any(imza == islem_imzasi(k["solution"]) for k in kaynaklar):
                neden[f"{y}'li: bir kaynağın yeniden boyaması (işlemler aynı)"] += 1; continue
        adaylar.append({**r, "question": q, "gold": st})

    # 2) Python koduyla bağımsız doğrulama
    with ThreadPoolExecutor(max_workers=8) as ex:
        kod_sonuc = list(ex.map(lambda r: kodu_calistir(r.get("python_code", "")), adaylar))
    gecen = []
    for r, kc in zip(adaylar, kod_sonuc):
        if kc is None:
            neden["kod çalışmadı"] += 1
        elif not is_correct(kc, r["gold"]):
            neden["kod cevabı tutmuyor"] += 1
        elif "bagimsiz_cevap" in r and not is_correct(normalize_number(r["bagimsiz_cevap"]), r["gold"]):
            neden["bağımsız yeniden çözüm tutmuyor"] += 1
        else:
            gecen.append(r)

    # 3) Tekrarlar (aynı tohumdan tek örnek; aynı metin bir kez)
    gorulen_tohum, gorulen_metin, tekil = set(), set(), []
    for r in gecen:
        nm = norm_soru(r["question"])
        if r["seed_id"] in gorulen_tohum:
            neden["aynı tohumdan fazlası"] += 1; continue
        if nm in gorulen_metin:
            neden["metin tekrarı"] += 1; continue
        gorulen_tohum.add(r["seed_id"]); gorulen_metin.add(nm)
        tekil.append(r)

    # 4) Test sızıntısı ve train kopyası (embedding)
    if tekil:
        test = read_jsonl(C.DATA / "test.jsonl")
        havuz = read_jsonl(C.DATA / "train_havuz.jsonl")
        Et = embed_onbellekli(test, "test")
        Eh = embed_onbellekli(havuz, "havuz")
        Es = embed([r["question"] for r in tekil])
        maks_test = (Es @ Et.T).max(axis=1)
        maks_train = (Es @ Eh.T).max(axis=1)
        temiz = []
        for r, mt, mh in zip(tekil, maks_test, maks_train):
            if mt > C.TEST_SIZINTI_ESIK:
                neden["test sızıntısı"] += 1
            elif y != 1 and mh > C.TRAIN_KOPYA_ESIK:   # 1'li: kopya kontrolü orijinale karşı difflib ile yapıldı
                neden["train kopyası"] += 1
            else:
                r["maks_test_benzerlik"] = round(float(mt), 4)
                temiz.append(r)
    else:
        temiz = []

    # 5) Ortak formata çevir, hedef sayıda örnekle
    kayitlar = [{
        "id": f"sent{y}_{r['seed_id']}",
        "question": r["question"],
        "solution": cozum_temizle(r["solution"], r["gold"]),
        "gold": r["gold"],
        "adim": solution_steps(r["solution"]),
        "kaynak": f"sentetik_{y}",
        "seed_id": r["seed_id"],
        "kaynak_ids": r["kaynak_ids"],
        "tip": r.get("tip"),
        "plan": r.get("plan", ""),
    } for r in temiz]

    rng = random.Random(C.SEED)
    rng.shuffle(kayitlar)
    secilen = kayitlar[:a.hedef]
    write_jsonl(C.DATA / f"sentetik_{y}{a.sonek}.jsonl", secilen)

    gecerli_tohum = {r["seed_id"] for r in temiz}
    elenen = [t["seed_id"] for t in tohumlar if t["seed_id"] not in gecerli_tohum]
    (C.DATA / f"elenen_{y}{a.sonek}.txt").write_text("\n".join(elenen), encoding="utf-8")

    adimlar = [k["adim"] for k in secilen]
    rapor = {
        "yontem": y, "ham": len(ham), "gecerli": len(temiz), "secilen": len(secilen),
        "hedef": a.hedef, "gecme_orani": round(len(temiz) / max(len(ham), 1), 4),
        "eleme_nedenleri": dict(neden.most_common()),
        "gecerli_ornegi_olmayan_tohum": len(elenen),
        "adim_ortalama": round(float(np.mean(adimlar)), 2) if adimlar else None,
        "adim_dagilimi": dict(sorted(Counter(adimlar).items())),
        "tip_dagilimi": dict(Counter(k["tip"] for k in secilen)) if y == 1 else None,
    }
    (C.DATA / f"rapor_{y}{a.sonek}.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))
    if len(secilen) < a.hedef:
        print(f"\nUYARI: hedef {a.hedef}, elde {len(secilen)}. Daha fazla tohumla "
              f"notebooks/03_sentetik_uretim_yerel.ipynb'yi yeniden çalıştırıp tekrar doğrula.")
    else:
        print(f"\nTamam -> data/sentetik_{y}{a.sonek}.jsonl ({len(secilen)} örnek)")


if __name__ == "__main__":
    main()
