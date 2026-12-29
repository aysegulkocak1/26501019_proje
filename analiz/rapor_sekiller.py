"""Rapor için LaTeX tabloları ve grafikler.

Girdi : data/preds/preds_*.jsonl (Drive'dan), data/preds_M0.jsonl, data/test.jsonl, data/rapor_*.json
Çıktı : rapor_cikti/tablolar.tex, rapor_cikti/sekiller/*.pdf (+ .png önizleme)
Çalıştır: python analiz/rapor_sekiller.py

Rapordaki adlar: Deneme 1 = instruct + GSM8K/Qwen çözümleri, Deneme 2 = instruct + Llama'nın kendi çözümleri,
Deneme 3 = Deneme 2 + düşük öğrenme oranı (soru başına birden fazla çözüm), Base model = Llama-3.2-1B base.
"""
import json, math, statistics
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

KOK = Path(__file__).resolve().parents[1]
Z = KOK / "data"   # Drive'daki preds/ klasörü data/preds/ altına konur
OUT = KOK / "rapor_cikti"; FIG = OUT / "sekiller"
FIG.mkdir(parents=True, exist_ok=True)
for eski in FIG.glob("*"): eski.unlink()

# ---------- görünüm (dataviz referans paleti, açık zemin) ----------
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
GRI, METIN, METIN2 = "#9c9c9c", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": METIN, "xtick.color": METIN2, "ytick.color": METIN2, "text.color": METIN,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 2, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})
def kaydet(fig, ad): fig.savefig(FIG / f"{ad}.pdf"); fig.savefig(FIG / f"{ad}.png"); plt.close(fig)

# ---------- veri ----------
def rd(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
TEST = {r["id"]: r for r in rd(KOK / "data" / "test.jsonl")}
IDS = sorted(TEST)
P = {}
def get(ad):
    if ad not in P:
        p = KOK / "data" / "preds_M0.jsonl" if ad == "M0" else Z / "preds" / f"preds_{ad}.jsonl"
        P[ad] = {r["id"]: r for r in rd(p)}; assert len(P[ad]) == 1319, ad
    return P[ad]
def acc(ad): return 100 * sum(get(ad)[i]["dogru_flexible"] for i in IDS) / 1319

def mcnemar(a, b):
    A, B = get(a), get(b); k = "dogru_flexible"
    kaz = sum(A[i][k] and not B[i][k] for i in IDS); kay = sum(B[i][k] and not A[i][k] for i in IDS)
    n = kaz + kay
    return kaz, kay, (1.0 if n == 0 else min(1.0, 2 * sum(comb(n, j) for j in range(min(kaz, kay) + 1)) / 2 ** n))

def wilson(p, n=1319, z=1.96):
    p /= 100; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)

# ---------- deneyler ----------
SATIR = [("M1", "Orijinal", "1"), ("M2_ep2", "Orijinal (2. epoch)$^{a}$", "2"), ("M2", "Orijinal (3 epoch)", "3"),
         ("M3", "Orijinal + 1'li", "1"), ("M4", "Orijinal + 2'li", "1"), ("M5", "Orijinal + 3'lü", "1"),
         ("M6", "Orijinal + tümü", "1")]
DENEME = {"Deneme 1": "", "Deneme 2": "_L", "Deneme 3": "_L2", "Base model": "_B"}
TABAN = {"Deneme 1": "M0", "Deneme 2": "M0", "Deneme 3": "M0", "Base model": "M0_B_8shot"}
def ad(m, ek):
    if "_ep" in m: b, e = m.split("_ep"); return f"{b}{ek}_ep{e}"
    return m + ek
SENT_D1 = {"M1": "--", "M2_ep2": "--", "M2": "--", "M3": "3000", "M4": "3000", "M5": "3000", "M6": "9000"}
# eğitimde görülen soru sayısı (Deneme 1 ve Base: orijinal 6973 soru)
GORULEN = {"M1": 6973, "M2_ep2": 13946, "M2": 20919, "M3": 9973, "M4": 9973, "M5": 9973, "M6": 15973}

def hucre(m, den):
    a = ad(m, DENEME[den]); v = acc(a); p = mcnemar(a, TABAN[den])[2]
    return f"{v:.1f}" + ("$^{*}$" if p < 0.05 else "")

TEX = []
def tablo(baslik, etiket, kolon, govde, not_=None, genis=False):
    r"""IEEEtran stili: \hline, dikey çizgiler, başlık üstte (raporun kendi tablolarıyla aynı)."""
    env = "table*" if genis else "table"
    kolon = "|" + "|".join(c for c in kolon if c != "|") + "|"
    satir = [g.replace(r"\midrule", r"\hline") for g in govde]
    t = [f"\\begin{{{env}}}[htbp]", f"\\caption{{{baslik}}}", r"\begin{center}",
         f"\\begin{{tabular}}{{{kolon}}}", r"\hline", *satir, r"\hline", r"\end{tabular}", f"\\label{{{etiket}}}",
         r"\end{center}"]
    if not_: t.append(f"{{\\footnotesize {not_}\\par}}")
    t.append(f"\\end{{{env}}}"); TEX.append("\n".join(t))

# Tablo 2: instruct, üç deneme yan yana
g = [r"\textbf{Model} & \textbf{Sentetik soru} & \textbf{Epoch} & \textbf{Deneme 1} & \textbf{Deneme 2} & \textbf{Deneme 3} \\ \midrule",
     f"Eğitimsiz model & -- & -- & {acc('M0'):.1f} & {acc('M0'):.1f} & {acc('M0'):.1f} \\\\"]
for m, et, ep in SATIR:
    g.append(f"{et} & {SENT_D1[m]} & {ep} & " + " & ".join(hucre(m, d) for d in ("Deneme 1", "Deneme 2", "Deneme 3")) + r" \\")
tablo("Instruct Model Test Doğruluğu (\\%)", "tab:instruct", "lcc|ccc", g, genis=True, not_=
      "Deneme 1: GSM8K/Qwen çözümleri. Deneme 2: modelin kendi doğru çözümleri. "
      "Deneme 3: Deneme 2 + düşük öğrenme oranı ve soru başına birden fazla çözüm. "
      "Deneme 2--3'te yalnızca modelin çözebildiği sorular kullanıldı. "
      "$^{*}$Eğitimsiz modelden anlamlı fark (McNemar, $p<0.05$). "
      "$^{a}$3 epoch'luk eğitimin 2. epoch sonundaki hali.")

# Tablo 3: base
g = [r"\textbf{Model} & \textbf{Sentetik soru} & \textbf{Epoch} & \textbf{Doğruluk} \\ \midrule",
     f"Eğitimsiz model (0-shot) & -- & -- & {acc('M0_B'):.1f} \\\\",
     f"Eğitimsiz model (8-shot) & -- & -- & {acc('M0_B_8shot'):.1f} \\\\"]
for m, et, ep in SATIR:
    a = ad(m, "_B"); p = mcnemar(a, "M1_B")[2] if m != "M1" else 1
    g.append(f"{et} & {SENT_D1[m]} & {ep} & {acc(a):.1f}" + ("$^{\\dagger}$" if m != "M1" and p < 0.05 else "") + r" \\")
k6, k2, p62 = mcnemar("M6_B", "M2_B_ep2")
tablo("Base Model Test Doğruluğu (\\%)", "tab:base", "lccc", g, not_=
      "Eğitilmiş modeller 0-shot ölçüldü. $^{\\dagger}$Orijinal (1 epoch) modelinden anlamlı fark (McNemar, $p<0.05$). "
      f"Orijinal + tümü ile Orijinal (2. epoch) arasındaki fark anlamlı değil ($p={p62:.2f}$). "
      "$^{a}$3 epoch'luk eğitimin 2. epoch sonundaki hali.")

# Tablo 4: zorluk
def kova(a): return "1--2" if a <= 2 else ("6+" if a >= 6 else str(a))
KOVA = ["1--2", "3", "4", "5", "6+"]
def zor(a):
    out = {}
    for kv in KOVA:
        ii = [i for i in IDS if kova(TEST[i]["adim"]) == kv]
        out[kv] = (100 * sum(get(a)[i]["dogru_flexible"] for i in ii) / len(ii), len(ii))
    return out
ZM = [("M0", "Instruct, eğitimsiz"), ("M6", "Instruct, Orijinal + tümü (Deneme 1)"),
      ("M0_B_8shot", "Base, eğitimsiz (8-shot)"), ("M1_B", "Base, Orijinal"), ("M2_B_ep2", "Base, Orijinal (2. epoch)"),
      ("M6_B", "Base, Orijinal + tümü")]
ZD = {m: zor(m) for m, _ in ZM}
g = [r"\textbf{Model} & " + " & ".join(f"\\textbf{{{kv}}}" for kv in KOVA) + r" \\",
     r" & " + " & ".join(f"({ZD['M0'][kv][1]})" for kv in KOVA) + r" \\ \midrule"]
for m, et in ZM:
    if m == "M0_B_8shot": g.append(r"\midrule")
    g.append(f"{et} & " + " & ".join(f"{ZD[m][kv][0]:.1f}" for kv in KOVA) + r" \\")
tablo("Çözüm Adım Sayısına Göre Test Doğruluğu (\\%)", "tab:zorluk", "lccccc", g, genis=True, not_="Parantez içinde o gruptaki test sorusu sayısı. Adım sayısı GSM8K referans çözümündeki hesap sayısıdır.")


(OUT / "tablolar.tex").write_text(
    "% IEEEtran raporuna doğrudan eklenebilir (ek paket gerekmez).\n\n"
    + "\n\n".join(TEX) + "\n", encoding="utf-8")

# ================= GRAFİKLER =================
ETK = ["Orijinal", "Orijinal\n2. ep.", "Orijinal\n3 ep.", "+1'li", "+2'li", "+3'lü", "+tümü"]
SIRA = [s[0] for s in SATIR]

# Şekil 1: dört deneme
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.2))
for ax, den in zip(axs.flat, DENEME):
    v = [acc(ad(m, DENEME[den])) for m in SIRA]; ci = [wilson(x) for x in v]; t = acc(TABAN[den])
    ax.bar(range(7), v, width=0.7, color=[C1, C1, C1, C2, C2, C2, C2], edgecolor="white", linewidth=1,
           yerr=[[x - c[0] for x, c in zip(v, ci)], [c[1] - x for x, c in zip(v, ci)]],
           error_kw=dict(ecolor="#555555", elinewidth=0.8, capsize=2))
    ax.axhline(t, color=GRI, ls="--", lw=1.2)
    ax.set_xticks(range(7)); ax.set_xticklabels(ETK, fontsize=7)
    ax.set_title(den); ax.set_ylabel("Doğruluk (%)"); ax.grid(axis="x", visible=False)
    ax.set_ylim(max(0, min(min(c[0] for c in ci), t) - 3), max(max(c[1] for c in ci), t) + 2)
fig.legend(handles=[Patch(color=C1, label="Orijinal veri"), Patch(color=C2, label="Orijinal + sentetik"),
                    Line2D([], [], color=GRI, ls="--", lw=1.2, label="Eğitimsiz model")],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.04, 1, 1)); kaydet(fig, "sekil1_denemeler")

# Şekil 2: görülen soru sayısına göre (Deneme 1 ve Base)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, den in zip(axs, ["Deneme 1", "Base model"]):
    ek = DENEME[den]
    ax.plot([GORULEN[m] / 1000 for m in ("M1", "M2_ep2", "M2")], [acc(ad(m, ek)) for m in ("M1", "M2_ep2", "M2")],
            color=C1, marker="o", ms=6)
    for m, lab in [("M3", "1'li"), ("M4", "2'li"), ("M5", "3'lü"), ("M6", "tümü")]:
        x, y = GORULEN[m] / 1000, acc(ad(m, ek))
        ax.plot(x, y, "s", color=C2, ms=7, mec="white", mew=1)
        ofs = {("Deneme 1", "M3"): (6, 3), ("Deneme 1", "M5"): (6, -9), ("Base model", "M4"): (6, -8), ("Base model", "M5"): (6, 2)}
        ax.annotate(lab, (x, y), xytext=ofs.get((den, m), (6, -3)), textcoords="offset points", fontsize=7.5, color=METIN2)
    for m, lab in [("M1", "1 ep."), ("M2_ep2", "2 ep."), ("M2", "3 ep.")]:
        ax.annotate(lab, (GORULEN[m] / 1000, acc(ad(m, ek))), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=7.5, color=METIN2)
    ax.axhline(acc(TABAN[den]), color=GRI, ls="--", lw=1.2)
    ax.set_xlabel("Eğitimde görülen soru sayısı (bin)"); ax.set_ylabel("Doğruluk (%)"); ax.set_title(den)
    ax.set_xlim(5, 23); ax.margins(y=0.14)
fig.legend(handles=[Line2D([], [], color=C1, marker="o", label="Orijinal veri (1, 2, 3 epoch)"),
                    Line2D([], [], color=C2, marker="s", ls="", label="Orijinal + sentetik (1 epoch)"),
                    Line2D([], [], color=GRI, ls="--", lw=1.2, label="Eğitimsiz model")],
           loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1)); kaydet(fig, "sekil2_veri_miktari")

# Şekil 3: zorluk
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, grup, bas in [(axs[0], ZM[:2], "Instruct"), (axs[1], ZM[2:], "Base model")]:
    for (m, et), c in zip(grup, [GRI, C1, C2, C3] if bas == "Base model" else [GRI, C2]):
        ax.plot(range(5), [ZD[m][kv][0] for kv in KOVA], color=c, marker="o", ms=4,
                ls="--" if "eğitimsiz" in et else "-", label=et.split(", ")[1].replace(" (Deneme 1)", ""))
    ax.set_xticks(range(5)); ax.set_xticklabels(KOVA); ax.set_xlabel("Çözüm adım sayısı")
    ax.set_title(bas); ax.legend(frameon=False, fontsize=7.5)
axs[0].set_ylabel("Doğruluk (%)")
fig.tight_layout(); kaydet(fig, "sekil3_zorluk")


print("tablolar:", len(TEX), "| şekiller:", sorted(p.name for p in FIG.glob("*.pdf")))

# ---------- şekiller için LaTeX ----------
SEK = [("sekil1_denemeler", "Dört denemede test doğruluğu. Hata çubukları \\%95 güven aralığı, kesikli çizgi eğitimsiz model "
        "(base için 8 örnekli test).", "fig:denemeler"),
       ("sekil2_veri_miktari", "Eğitimde görülen soru sayısına göre test doğruluğu. Mavi: yalnızca orijinal veri "
        "(1, 2 ve 3 epoch); turuncu: orijinal + sentetik veri (1 epoch).", "fig:veri_miktari"),
       ("sekil3_zorluk", "Çözüm adım sayısına göre test doğruluğu.", "fig:zorluk")]
(OUT / "sekiller.tex").write_text("% \\usepackage{graphicx} gerekir (raporda var). PDF'leri sekiller/ klasörüne koy.\n\n" + "\n\n".join(
    f"\\begin{{figure*}}[htbp]\n\\centering\n\\includegraphics[width=0.85\\textwidth]{{sekiller/{d}.pdf}}\n"
    f"\\caption{{{c}}}\n\\label{{{l}}}\n\\end{{figure*}}" for d, c, l in SEK) + "\n", encoding="utf-8")
