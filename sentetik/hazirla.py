"""Veri bölme ve tohum (seed) seçimi.

Kullanım:
    python sentetik/hazirla.py --adim split            # data/train_havuz, val, test .jsonl
    python sentetik/hazirla.py --adim tohum            # data/tohum_1/2/3.jsonl
    python sentetik/hazirla.py --adim tohum --yontem 2 # sadece 2'li (train_zorluk.jsonl gerekir)

Tohum satırı: {"seed_id": "y2_17", "yontem": 2, "kaynak_ids": [...], "tip": ..., "benzerlik": ...}
"""
from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ortak"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from ortak import bolme_yap, load_gsm8k_split, read_jsonl, write_jsonl  # noqa: E402

YAKIN_KOPYA = 0.95   # bu benzerliğin üstündeki komşu "aynı soru" sayılır, eşlenmez


# ---------------------------------------------------------------------------
# Embedding (yerel, önbellekli)
# ---------------------------------------------------------------------------
_MODEL = None


def embed(texts: list[str]) -> np.ndarray:
    """L2-normalize edilmiş embedding'ler (kosinüs = iç çarpım)."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    return _MODEL.encode(texts, batch_size=64, show_progress_bar=True,
                         normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def embed_onbellekli(kayitlar: list[dict], ad: str) -> np.ndarray:
    yol, id_yol = C.DATA / f"emb_{ad}.npy", C.DATA / f"emb_{ad}_ids.txt"
    ids = [k["id"] for k in kayitlar]
    if yol.exists() and id_yol.exists() and id_yol.read_text(encoding="utf-8").split("\n") == ids:
        return np.load(yol)
    print(f"Embedding hesaplanıyor: {ad} ({len(ids)} soru)")
    E = embed([k["question"] for k in kayitlar])
    np.save(yol, E)
    id_yol.write_text("\n".join(ids), encoding="utf-8")
    return E


def en_yakinlar(E: np.ndarray, k: int, parca: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Her satır için kendisi hariç en yakın k komşu (indeks, benzerlik). Parça parça hesaplar."""
    n = len(E)
    idx = np.zeros((n, k), dtype=np.int64)
    sim = np.zeros((n, k), dtype=np.float32)
    for s in range(0, n, parca):
        S = E[s:s + parca] @ E.T
        for j in range(S.shape[0]):
            S[j, s + j] = -1.0
        top = np.argpartition(-S, k, axis=1)[:, :k]
        ts = np.take_along_axis(S, top, axis=1)
        order = np.argsort(-ts, axis=1)
        idx[s:s + parca] = np.take_along_axis(top, order, axis=1)
        sim[s:s + parca] = np.take_along_axis(ts, order, axis=1)
    return idx, sim


# ---------------------------------------------------------------------------
# Adımlar
# ---------------------------------------------------------------------------
def adim_split() -> None:
    """data/bolme.json varsa (Colab'dan indirilen) onu kullanır, yoksa oluşturup kaydeder."""
    import json
    yol = C.DATA / "bolme.json"
    if yol.exists():
        bolme = json.loads(yol.read_text(encoding="utf-8"))
        print(f"Mevcut bölme kullanılıyor: {yol}")
    else:
        bolme = bolme_yap()
        yol.parent.mkdir(parents=True, exist_ok=True)
        yol.write_text(json.dumps(bolme, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Yeni bölme oluşturuldu: {yol}")
    havuz, val, test = load_gsm8k_split(bolme)
    write_jsonl(C.DATA / "train_havuz.jsonl", havuz)
    write_jsonl(C.DATA / "val.jsonl", val)
    write_jsonl(C.DATA / "test.jsonl", test)
    print(f"train_havuz={len(havuz)} val={len(val)} test={len(test)} -> {C.DATA}")


def tohum_1(havuz: list[dict], rng: random.Random) -> list[dict]:
    secim = rng.sample(havuz, C.N_TOHUM)
    tipler = "abc"
    return [{"seed_id": f"y1_{i}", "yontem": 1, "kaynak_ids": [k["id"]], "tip": tipler[i % 3]}
            for i, k in enumerate(secim)]


def tohum_2(havuz: list[dict], E: np.ndarray, rng: random.Random) -> list[dict]:
    zorluk_yol = C.DATA / "train_zorluk.jsonl"
    zorluk = {r["id"]: bool(r["dogru_flexible"]) for r in read_jsonl(zorluk_yol)}
    if not zorluk:
        sys.exit(f"HATA: {zorluk_yol} yok. Önce Colab'da 00_taban_ve_zorluk.ipynb çalıştır "
                 "ve çıktıyı data/ klasörüne koy.")
    kolay = [i for i, k in enumerate(havuz) if zorluk.get(k["id"]) is True]
    zor = [i for i, k in enumerate(havuz) if zorluk.get(k["id"]) is False]
    print(f"kolay={len(kolay)} zor={len(zor)} (ham modelin train doğruluğu "
          f"{len(kolay) / max(len(kolay) + len(zor), 1):.3f})")
    if not kolay or not zor:
        sys.exit("HATA: kolay ya da zor küme boş.")

    S = E[zor] @ E[kolay].T                      # zor x kolay benzerlik
    S[S > YAKIN_KOPYA] = -1.0
    sirali = np.argsort(-S, axis=1)[:, :50]      # her zor soru için en yakın 50 kolay aday
    kapasite = max(2, math.ceil(C.N_TOHUM / len(kolay)) + 1)
    kullanim = np.zeros(len(kolay), dtype=np.int64)
    kullanilan_cift: set[tuple[int, int]] = set()
    tohumlar: list[dict] = []
    tur = 0
    while len(tohumlar) < C.N_TOHUM and tur < 10:
        sira = list(range(len(zor)))
        rng.shuffle(sira)
        for zi in sira:
            if len(tohumlar) >= C.N_TOHUM:
                break
            for kj in sirali[zi]:
                if kullanim[kj] < kapasite and (zi, kj) not in kullanilan_cift and S[zi, kj] > 0:
                    kullanim[kj] += 1
                    kullanilan_cift.add((zi, kj))
                    tohumlar.append({
                        "seed_id": f"y2_{len(tohumlar)}", "yontem": 2,
                        "kaynak_ids": [havuz[kolay[kj]]["id"], havuz[zor[zi]]["id"]],  # [kolay, zor]
                        "benzerlik": round(float(S[zi, kj]), 4),
                    })
                    break
        tur += 1
    print(f"2'li: {len(tohumlar)} çift, ort. benzerlik "
          f"{np.mean([t['benzerlik'] for t in tohumlar]):.3f}, tur={tur}")
    return tohumlar


def tohum_3(havuz: list[dict], E: np.ndarray, rng: random.Random) -> list[dict]:
    idx, sim = en_yakinlar(E, k=15)
    kullanim = np.zeros(len(havuz), dtype=np.int64)
    capalar = rng.sample(range(len(havuz)), C.N_TOHUM)
    tohumlar = []
    for a in capalar:
        aday = [(int(j), float(s)) for j, s in zip(idx[a], sim[a]) if s <= YAKIN_KOPYA][:10]
        if len(aday) < 2:
            continue
        # Az kullanılanları tercih et (çeşitlilik), eşitlikte rastgele.
        aday.sort(key=lambda t: (kullanim[t[0]], rng.random()))
        (b, sb), (c, sc) = aday[0], aday[1]
        kullanim[[a, b, c]] += 1
        tohumlar.append({
            "seed_id": f"y3_{len(tohumlar)}", "yontem": 3,
            # roller: [bağlam, ara ilişki, son koşul]
            "kaynak_ids": [havuz[a]["id"], havuz[b]["id"], havuz[c]["id"]],
            "benzerlik": [round(sb, 4), round(sc, 4)],
        })
    print(f"3'lü: {len(tohumlar)} üçlü")
    return tohumlar


def adim_tohum(yontemler: list[int]) -> None:
    havuz = read_jsonl(C.DATA / "train_havuz.jsonl")
    if not havuz:
        sys.exit("HATA: önce --adim split çalıştır.")
    E = embed_onbellekli(havuz, "havuz") if any(y in (2, 3) for y in yontemler) else None
    for y in yontemler:
        rng = random.Random(C.SEED + y)
        if y == 1:
            t = tohum_1(havuz, rng)
        elif y == 2:
            t = tohum_2(havuz, E, rng)
        else:
            t = tohum_3(havuz, E, rng)
        yol = C.DATA / f"tohum_{y}.jsonl"
        if yol.exists() and (C.DATA / f"ham_{y}.jsonl").exists():
            print(f"UYARI: {yol} üzerine yazılıyor ama ham_{y}.jsonl zaten var; "
                  "seed_id'ler değişmiş olabilir. Gerekirse ham dosyayı sil.")
        write_jsonl(yol, t)
        print(f"-> {yol} ({len(t)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adim", choices=["split", "tohum"], required=True)
    ap.add_argument("--yontem", type=int, choices=[1, 2, 3], nargs="*", default=[1, 2, 3])
    a = ap.parse_args()
    if a.adim == "split":
        adim_split()
    else:
        adim_tohum(a.yontem)


if __name__ == "__main__":
    main()
