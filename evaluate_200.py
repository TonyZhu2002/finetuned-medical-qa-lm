import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from tqdm import tqdm

TEST_PATH = r"data/processed/medquad_alpaca_test.jsonl"
BASELINE_PATH = r"outputs/qwen_baseline.jsonl"
FINETUNED_PATH = r"outputs/qwen_finetuned.jsonl"
OUT_CSV = r"outputs/eval_200.csv"
OUT_JSON = r"outputs/eval_200_summary.json"


def norm(text: str) -> str:
    text = (text or "").strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def tok(text: str):
    return re.findall(r"[a-z0-9]+", norm(text))


def _ngrams(tokens, n: int):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def f1(a: str, b: str) -> float:
    ta, tb = tok(a), tok(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    ca, cb = Counter(ta), Counter(tb)
    common = sum((ca & cb).values())
    if common == 0:
        return 0.0
    prec = common / len(ta)
    rec = common / len(tb)
    return 2 * prec * rec / (prec + rec)


def jaccard(a: str, b: str) -> float:
    sa, sb = set(tok(a)), set(tok(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def bleu4(candidate: str, reference: str) -> float:
    cand = tok(candidate)
    ref = tok(reference)
    if not cand:
        return 0.0

    precisions = []
    for n in range(1, 5):
        c_ngrams = Counter(_ngrams(cand, n))
        r_ngrams = Counter(_ngrams(ref, n))
        if not c_ngrams:
            precisions.append(1.0)
            continue
        overlap = sum(min(cnt, r_ngrams[ng]) for ng, cnt in c_ngrams.items())
        total = sum(c_ngrams.values())
        precisions.append((overlap + 1.0) / (total + 1.0))

    ref_len = len(ref)
    cand_len = len(cand)
    if cand_len == 0:
        bp = 0.0
    elif cand_len > ref_len:
        bp = 1.0
    else:
        bp = math.exp(1.0 - (ref_len / cand_len))

    score = bp * math.exp(sum((1.0 / 4.0) * math.log(p) for p in precisions))
    return score


def _lcs_len(a_tokens, b_tokens) -> int:
    if not a_tokens or not b_tokens:
        return 0
    prev = [0] * (len(b_tokens) + 1)
    for at in a_tokens:
        curr = [0]
        for j, bt in enumerate(b_tokens, start=1):
            if at == bt:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[j - 1]))
        prev = curr
    return prev[-1]


def rouge_l_f1(candidate: str, reference: str) -> float:
    cand = tok(candidate)
    ref = tok(reference)
    if not cand and not ref:
        return 1.0
    if not cand or not ref:
        return 0.0
    lcs = _lcs_len(cand, ref)
    p = lcs / len(cand)
    r = lcs / len(ref)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def exact_match(a: str, b: str) -> float:
    return 1.0 if norm(a) == norm(b) else 0.0


def has_headings(text: str):
    required = ["summary:", "possible causes:", "recommended next steps:", "safety disclaimer:"]
    t = norm(text)
    return all(x in t for x in required)


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def main():
    Path("outputs").mkdir(exist_ok=True)

    refs = load_jsonl(TEST_PATH)
    base = load_jsonl(BASELINE_PATH)
    fine = load_jsonl(FINETUNED_PATH)

    n = min(len(refs), len(base), len(fine))
    refs, base, fine = refs[:n], base[:n], fine[:n]

    rows = []
    sum_overlap_f1 = 0.0
    sum_overlap_j = 0.0
    sum_base_gold_f1 = 0.0
    sum_fine_gold_f1 = 0.0
    sum_base_gold_rouge_l = 0.0
    sum_fine_gold_rouge_l = 0.0
    sum_base_gold_bleu4 = 0.0
    sum_fine_gold_bleu4 = 0.0
    sum_base_gold_em = 0.0
    sum_fine_gold_em = 0.0
    base_struct = 0
    fine_struct = 0
    improved = 0

    for i in tqdm(range(n), desc="Evaluating", unit="ex"):
        r = refs[i]
        b = base[i]
        f = fine[i]
        gold = r.get("output", "")
        bpred = b.get("prediction", "")
        fpred = f.get("prediction", "")

        s_overlap_f1 = f1(bpred, fpred)
        s_overlap_j = jaccard(bpred, fpred)
        b_f1 = f1(bpred, gold)
        f_f1 = f1(fpred, gold)
        b_rouge_l = rouge_l_f1(bpred, gold)
        f_rouge_l = rouge_l_f1(fpred, gold)
        b_bleu4 = bleu4(bpred, gold)
        f_bleu4 = bleu4(fpred, gold)
        b_em = exact_match(bpred, gold)
        f_em = exact_match(fpred, gold)

        sum_overlap_f1 += s_overlap_f1
        sum_overlap_j += s_overlap_j
        sum_base_gold_f1 += b_f1
        sum_fine_gold_f1 += f_f1
        sum_base_gold_rouge_l += b_rouge_l
        sum_fine_gold_rouge_l += f_rouge_l
        sum_base_gold_bleu4 += b_bleu4
        sum_fine_gold_bleu4 += f_bleu4
        sum_base_gold_em += b_em
        sum_fine_gold_em += f_em

        b_ok = has_headings(bpred)
        f_ok = has_headings(fpred)
        base_struct += int(b_ok)
        fine_struct += int(f_ok)
        if (not b_ok and f_ok):
            improved += 1

        rows.append(
            {
                "idx": i,
                "id": f.get("id", b.get("id", i)),
                "baseline_len": len(bpred),
                "finetuned_len": len(fpred),
                "baseline_struct": int(b_ok),
                "finetuned_struct": int(f_ok),
                "baseline_em": round(b_em, 4),
                "finetuned_em": round(f_em, 4),
                "baseline_f1_vs_gold": round(b_f1, 4),
                "finetuned_f1_vs_gold": round(f_f1, 4),
                "baseline_rouge_l_f1_vs_gold": round(b_rouge_l, 4),
                "finetuned_rouge_l_f1_vs_gold": round(f_rouge_l, 4),
                "baseline_bleu4_vs_gold": round(b_bleu4, 4),
                "finetuned_bleu4_vs_gold": round(f_bleu4, 4),
                "f1_overlap": round(s_overlap_f1, 4),
                "jaccard_overlap": round(s_overlap_j, 4),
            }
        )

    summary = {
        "n": n,
        "baseline_exact_match": sum_base_gold_em / n if n else 0.0,
        "finetuned_exact_match": sum_fine_gold_em / n if n else 0.0,
        "baseline_f1_vs_gold": sum_base_gold_f1 / n if n else 0.0,
        "finetuned_f1_vs_gold": sum_fine_gold_f1 / n if n else 0.0,
        "baseline_rouge_l_f1_vs_gold": sum_base_gold_rouge_l / n if n else 0.0,
        "finetuned_rouge_l_f1_vs_gold": sum_fine_gold_rouge_l / n if n else 0.0,
        "baseline_bleu4_vs_gold": sum_base_gold_bleu4 / n if n else 0.0,
        "finetuned_bleu4_vs_gold": sum_fine_gold_bleu4 / n if n else 0.0,
        "avg_f1_overlap": sum_overlap_f1 / n if n else 0.0,
        "avg_jaccard_overlap": sum_overlap_j / n if n else 0.0,
        "baseline_structure_rate": base_struct / n if n else 0.0,
        "finetuned_structure_rate": fine_struct / n if n else 0.0,
        "structured_improvements_count": improved,
    }

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fcsv:
        if rows:
            w = csv.DictWriter(fcsv, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("[done] wrote:", OUT_CSV)
    print("[done] wrote:", OUT_JSON)
    print("[summary]")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
