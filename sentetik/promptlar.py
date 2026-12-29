"""Öğretmen model için prompt şablonları ve JSON çıktı şeması.

Bir istekte PAKET kadar 'görev' gönderilir; model her görev için tam olarak bir
yeni problem döndürür. Görevler 'task_id' ile eşlenir.
"""
from __future__ import annotations

import json

from pydantic import BaseModel


class Ornek(BaseModel):
    task_id: str
    question: str
    solution: str
    final_answer: float
    python_code: str


ORTAK_KURALLAR = """\
GENERAL RULES (apply to every task):
- Write each new problem in natural English, in the style of grade-school math word problems (GSM8K).
- The problem must be self-contained, unambiguous and have exactly one numeric answer.
- Keep it realistic: the answer and all intermediate quantities must make sense in the story
  (no negative counts, no fractional people/animals/objects, no impossible times or prices).
- The final answer MUST be a non-negative integer.
- Do NOT copy the original problem(s); names, objects and numbers should change.
- "solution": a step-by-step solution, ONE short calculation per line, written like
  "She has 5 - 2 = 3 apples left." No <<...>> annotations, no markdown, no LaTeX.
  The LAST line must be exactly "#### <integer answer>".
- "final_answer": the same integer as in the #### line.
- "python_code": plain Python (no imports, no input/print) that recomputes the answer from
  the numbers in the problem and stores it in a variable named `answer`.
- "plan": write it FIRST, before the problem: one or two sentences saying exactly what you take
  from the given problem(s) and what you change or combine (see the task instructions).
- Return a JSON list with exactly one object per task, using the same task_id.

OUTPUT FORMAT (return ONLY this JSON, no other text; use \\n for line breaks inside strings):
[{"task_id": "<task_id>", "plan": "<what you take / change / combine>", "question": "<new problem text>", "solution": "<step 1>\\n<step 2>\\n#### <answer>", "final_answer": <answer>, "python_code": "a = 5\\nb = 2\\nanswer = a - b"}]
"""

YONTEM1_TIPLERI = {
    "a": ("REVERSE THE OPERATIONS: keep a similar setting but REVERSE the direction of at least one "
          "relation so the solution uses DIFFERENT operations than the original: receiving <-> giving "
          "away, buying <-> selling, more than <-> fewer than, times as many <-> a fraction of, "
          "adding <-> removing. Example: 'Ayse has 3 apples. Ali gives her 2 more. How many does she "
          "have?' (3 + 2) -> 'Seyma has 5 apples. She gives 2 apples to Ahmet. How many does she have "
          "left?' (5 - 2)."),
    "b": ("INVERSION: make a quantity that was GIVEN in the original become the UNKNOWN, and give "
          "the original's answer (or a new value playing that role) as known information, so the "
          "problem must be solved backwards. Example: 'Ayse has 3 apples, Ali gives her 2, how many "
          "now?' -> 'Ayse had some apples. Ali gave her 2 and now she has 5. How many did she have at "
          "first?' Use new names and new numbers."),
    "c": ("ADD A LOGICAL STEP: keep a similar setting but add ONE new condition or event that changes "
          "the calculation and requires at least one EXTRA reasoning step (e.g. some items break, a "
          "discount is applied, a second person joins, part is shared or returned). The new condition "
          "must be used in the solution. Example: 'Ayse has 3 apples, Ali gives her 2 more' -> 'Ayse "
          "has 3 apples, Ali gives her 2 more, then she eats half of all her apples. How many are left?'"),
}

YONTEM1_SABLON = """\
You are an expert creator of grade-school math word problems.
For each task below you are given ONE original problem with its solution and a TRANSFORMATION
type. Create ONE new problem by applying that transformation to the original.

IMPORTANT: the transformation must change the LOGIC of the problem. Only changing names,
objects or numbers (a "re-skin") is NOT acceptable. The new solution must follow a different
reasoning path from the original solution.
In "plan", name the logical change (e.g. "original adds the gift; new version subtracts the gift").

{kurallar}
TASKS:
{gorevler}
"""

YONTEM2_SABLON = """\
You are an expert creator of grade-school math word problems.
For each task below you are given TWO related problems: an EASY one and a HARD one.
A small student model solves the EASY one but FAILS the HARD one. Your new problem must be a
stepping stone between them, so the student can learn what makes the HARD one hard.

How to build it:
1. Identify the KEY IDEA of the HARD problem that the EASY problem does not have
   (e.g. a percentage of a remainder, a rate over time, a two-stage change, working backwards,
   comparing two groups, a unit conversion).
2. Start from the simple structure / skill of the EASY problem and add ONLY that one key idea.
   Leave out the other complications of the HARD problem.
3. Write ONE coherent new story (the setting may come from either problem, with new names and
   numbers). The solution must need the number of steps given as TARGET in the task.

In "plan", write: the key idea taken from the HARD problem, and the skill kept from the EASY problem.
The new problem must NOT be a re-skin of either problem: do not just rewrite the HARD problem with
new names/numbers, and do not just rewrite the EASY problem. It must contain BOTH the easy skill AND
the hard key idea, so its calculation steps differ from both originals.

{kurallar}
TASKS:
{gorevler}
"""

YONTEM3_SABLON = """\
You are an expert creator of grade-school math word problems.
For each task below you are given THREE related problems with assigned ROLES.
Create ONE new problem that synthesizes them as follows:
- Problem 1 (CONTEXT): take its story/setting and its STARTING quantities.
- Problem 2 (RELATION): take its middle mathematical relationship (e.g. a rate, percentage,
  ratio, "times as many", sharing rule) and APPLY IT to the quantities of the new story.
- Problem 3 (FINAL CONDITION): take the kind of its LAST step / question (e.g. a comparison
  "how many more", a remainder "how many are left", a total, a cost, a constraint) and use it
  as the LAST step of the new problem.

Rules for the synthesis:
- ONE story, ONE set of characters, ONE question at the end. Do NOT write three separate
  mini-problems and do NOT glue the original texts together.
- The three parts must be chained: the result of the relation step is used by the final step.
- Typical GSM8K length (3-6 sentences), solution of 4 to 8 calculation steps.
- New names and numbers; it must NOT be a re-skin of any one of the three problems.

In "plan", write three short parts: "from 1: ...; from 2: ...; from 3: ...".

{kurallar}
TASKS:
{gorevler}
"""


YARGIC_SABLON = """\
You are checking whether a new math word problem is a real LOGICAL transformation of an original one.

ORIGINAL PROBLEM:
{orij_q}
ORIGINAL SOLUTION:
{orij_s}

NEW PROBLEM:
{yeni_q}
NEW SOLUTION:
{yeni_s}

Answer RESKIN if the new solution performs essentially the same calculations as the original
(the same operations playing the same roles, in the same order), even if names, objects, numbers
or wording are different, or if the new problem is just a shortened / simplified piece of the original.
Answer NEW_LOGIC if the reasoning is genuinely different: an operation is reversed (e.g. adding
becomes subtracting, multiplying becomes dividing), the problem must be solved backwards, or a
real extra reasoning step is required.

Reply with exactly one word: RESKIN or NEW_LOGIC."""


def yargic_promptu(orij: dict, yeni_q: str, yeni_s: str) -> str:
    return YARGIC_SABLON.format(orij_q=orij["question"], orij_s=orij["solution"],
                                yeni_q=yeni_q, yeni_s=yeni_s)


def yargic_ayikla(metin: str) -> bool | None:
    """True = gerçek mantık değişimi, False = yeniden boyama, None = anlaşılamadı."""
    import re
    m = re.sub(r"<think>.*?</think>", "", metin or "", flags=re.S).upper()
    a, b = m.find("NEW_LOGIC"), m.find("RESKIN")
    if a < 0 and b < 0:
        return None
    if a < 0:
        return False
    if b < 0:
        return True
    return a < b   # ikisi de geçiyorsa ilk söyleneni al


def dusunceyi_ayir(metin: str) -> str | None:
    """Qwen3 düşünme modu çıktısından düşünce kısmını atar, cevabı döndürür.
    '<think>' açılıp '</think>' ile kapanmadıysa (token sınırında kesilmiş) None döner:
    düşünce içindeki taslaklar yanlışlıkla cevap sanılmasın."""
    metin = metin or ""
    if "</think>" in metin:
        return metin.rsplit("</think>", 1)[1].strip()
    if "<think>" in metin:
        return None
    return metin.strip()


def _problem(etiket: str, kayit: dict) -> str:
    return f"{etiket}:\n{kayit['question']}\nSolution:\n{kayit['solution']}"


def hedef_adim_2(kolay: int, zor: int) -> tuple[int, int]:
    """2'li için hedef adım aralığı. 'Zor' = 1B modelin çözemediği soru; adım sayısı kolaydan az
    olabilir. Bu yüzden: en az kısa olanın 1 fazlası, en çok uzun olanın 1 fazlası."""
    lo = max(2, min(kolay, zor) + 1)
    return lo, max(kolay, zor, lo) + 1


def gorev_metni(yontem: int, tohum: dict, havuz: dict[str, dict]) -> str:
    """Tek bir görevin metni. tohum: tohum_{yontem}.jsonl satırı."""
    k = [havuz[i] for i in tohum["kaynak_ids"]]
    bas = f"### task_id: {tohum['seed_id']}\n"
    if yontem == 1:
        return (bas + f"TRANSFORMATION: {YONTEM1_TIPLERI[tohum['tip']]}\n"
                + _problem("ORIGINAL PROBLEM", k[0]))
    if yontem == 2:
        lo, hi = hedef_adim_2(k[0]["adim"], k[1]["adim"])
        return (bas + _problem("EASY PROBLEM", k[0]) + "\n\n" + _problem("HARD PROBLEM", k[1])
                + f"\n\nTARGET: the new solution should have {lo} to {hi} calculation steps "
                  f"(easy has {k[0]['adim']}, hard has {k[1]['adim']}).")
    if yontem == 3:
        return (bas + _problem("Problem 1 (CONTEXT)", k[0]) + "\n\n"
                + _problem("Problem 2 (RELATION)", k[1]) + "\n\n"
                + _problem("Problem 3 (FINAL CONDITION)", k[2]))
    raise ValueError(yontem)


def istek_promptu(yontem: int, tohumlar: list[dict], havuz: dict[str, dict]) -> str:
    sablon = {1: YONTEM1_SABLON, 2: YONTEM2_SABLON, 3: YONTEM3_SABLON}[yontem]
    gorevler = "\n\n".join(gorev_metni(yontem, t, havuz) for t in tohumlar)
    return sablon.format(kurallar=ORTAK_KURALLAR, gorevler=gorevler)


_ANAHTAR = {
    "question": ("question", "new_question", "problem", "new_problem", "question_text", "problem_text"),
    "solution": ("solution", "new_solution", "answer_solution", "steps", "reasoning"),
    "final_answer": ("final_answer", "answer", "final", "result"),
    "python_code": ("python_code", "code", "python"),
    "plan": ("plan", "reasoning_plan", "approach"),
}


def _al(d: dict, alan: str):
    alt = {k.lower().strip(): v for k, v in d.items()}
    for k in _ANAHTAR[alan]:
        if alt.get(k) not in (None, ""):
            return alt[k]
    return None


def _ornek_bul(obj, derinlik: int = 0):
    """İç içe yapı içinde question+solution içeren ilk dict'i bulur ({"tasks": [...]} gibi sarmalar dahil)."""
    if derinlik > 4:
        return None
    if isinstance(obj, dict):
        if _al(obj, "question") and _al(obj, "solution"):
            return obj
        obj = list(obj.values())
    if isinstance(obj, list):
        for o in obj:
            if isinstance(o, (dict, list)):
                r = _ornek_bul(o, derinlik + 1)
                if r is not None:
                    return r
    return None


def json_ayikla(metin: str) -> dict | None:
    """Yerel modelin serbest metin çıktısından ilk geçerli örnek nesnesini çıkarır.
    <think> blokları, ```json çitleri, baştaki/sondaki açıklamalar, string içinde ham satır sonu
    (strict=False) ve farklı alan adları (problem/new_question/code...) tolere edilir."""
    import re
    metin = re.sub(r"<think>.*?</think>", "", metin or "", flags=re.S)
    metin = re.sub(r"```(?:json)?", "", metin)
    dec = json.JSONDecoder(strict=False)
    for i, ch in enumerate(metin):
        if ch not in "[{":
            continue
        try:
            obj, _ = dec.raw_decode(metin[i:])
        except json.JSONDecodeError:
            continue
        o = _ornek_bul(obj)
        if o is not None:
            sol = _al(o, "solution")
            if isinstance(sol, list):
                sol = "\n".join(map(str, sol))
            return {
                "question": str(_al(o, "question")),
                "solution": str(sol),
                "final_answer": _al(o, "final_answer"),
                "python_code": str(_al(o, "python_code") or ""),
                "plan": str(_al(o, "plan") or ""),
            }
    return None


if __name__ == "__main__":
    # Örnek bir promptu görmek için: python sentetik/promptlar.py
    havuz = {"train_0": {"question": "Ayse has 3 apples. Ali gives her 2 more. How many now?",
                         "solution": "3 + 2 = 5\n#### 5"}}
    print(istek_promptu(1, [{"seed_id": "y1_0", "tip": "b", "kaynak_ids": ["train_0"]}], havuz))
    print(json.dumps(Ornek.model_json_schema(), indent=1))
