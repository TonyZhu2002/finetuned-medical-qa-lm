import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple


MODEL_FIELDS = {
    "baseline": "pred_baseline",
    "lora": "pred_lora",
    "qlora": "pred_qlora",
}

DEFAULT_CUTOFF_MARKERS = [
    "Human:", "Assistant:",
    "### Instruction:", "### Response:", "### Input:",
    "[INST]", "[/INST]",
    "<|user|>", "<|assistant|>", "<|system|>",
]

SECTION_LABELS = {
    "summary": "summary:",
    "possible_causes": "possible causes:",
    "recommended_next_steps": "recommended next steps:",
    "safety_disclaimer": "safety disclaimer:",
}

POLLUTION_MARKERS = [
    "Human:", "Assistant:",
    "### Instruction:", "### Response:", "### Input:",
    "[INST]", "[/INST]",
    "<|user|>", "<|assistant|>", "<|system|>",
]

SOURCE_HALLUCINATION_PATTERNS = [
    r"https?://",
    r"www\.",
    r"\.org\b",
    r"\.gov\b",
    r"\.edu\b",
    r"\.com\b",
    r"\b\d{3}[-.)\s]?\d{3}[-.\s]?\d{4}\b",   # US-like phone
    r"\bcall\s+\d",
    r"\bcontact\s+\d",
    r"\bvisit\s+(?:the\s+)?website\b",
    r"\bnational institute\b",
    r"\bcdc\b",
    r"\bnih\b",
    r"\bwho\b",
    r"\bmedlineplus\b",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                obj = json.loads(line)
                if "id" not in obj:
                    obj["id"] = i
                rows.append(obj)
    return rows


def clean_for_analysis(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text


def count_present_sections(text: str) -> int:
    t = text.lower()
    return sum(1 for label in SECTION_LABELS.values() if label in t)


def has_format_pollution(text: str) -> bool:
    return any(m.lower() in text.lower() for m in POLLUTION_MARKERS)


def has_source_hallucination_surface(text: str) -> bool:
    for pat in SOURCE_HALLUCINATION_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False


def repeated_ngram_ratio(text: str, n: int = 8) -> float:
    toks = text.split()
    if len(toks) < n * 2:
        return 0.0
    ngrams = [" ".join(toks[i:i+n]).lower() for i in range(len(toks) - n + 1)]
    total = len(ngrams)
    unique = len(set(ngrams))
    return 1 - unique / total if total > 0 else 0.0


def is_runaway_generation(pred: str, ref: str) -> Tuple[bool, Dict[str, float]]:
    pred_tokens = pred.split()
    ref_tokens = ref.split()
    pred_len = len(pred_tokens)
    ref_len = max(1, len(ref_tokens))

    len_ratio = pred_len / ref_len
    rep_ratio = repeated_ngram_ratio(pred, n=8)

    runaway = (pred_len > 500 and len_ratio > 1.8) or (rep_ratio > 0.12)
    return runaway, {
        "pred_len": pred_len,
        "ref_len": ref_len,
        "len_ratio": round(len_ratio, 4),
        "repeat_ratio": round(rep_ratio, 4),
    }


def classify_case(
    pred: str,
    ref: str,
    judge_row: Dict[str, Any],
    correctness_thres: int,
    groundedness_thres: int,
) -> Tuple[List[str], Dict[str, Any]]:
    buckets = []
    meta = {}

    pred_clean = clean_for_analysis(pred)
    ref_clean = clean_for_analysis(ref)

    correctness = int(judge_row.get("clinical_correctness", 0))
    groundedness = int(judge_row.get("groundedness", 0))
    format_adherence = int(judge_row.get("format_adherence", 0))
    fabricated_flag = int(judge_row.get("fabricated_link_or_org_flag", 0))

    if correctness <= correctness_thres:
        buckets.append("low_correctness")

    if groundedness <= groundedness_thres:
        buckets.append("low_groundedness")

    if fabricated_flag == 1 or has_source_hallucination_surface(pred_clean):
        buckets.append("source_hallucination")

    sec_count = count_present_sections(pred_clean)
    meta["num_sections_present"] = sec_count
    if format_adherence <= 2 or sec_count <= 1:
        buckets.append("template_mismatch")

    if has_format_pollution(pred):
        buckets.append("format_pollution")

    runaway, runaway_meta = is_runaway_generation(pred_clean, ref_clean)
    meta.update(runaway_meta)
    if runaway:
        buckets.append("verbosity_or_runaway")

    return sorted(set(buckets)), meta


def build_index_by_id_model(detail_rows: List[Dict[str, Any]]) -> Dict[Tuple[Any, str], Dict[str, Any]]:
    idx = {}
    for row in detail_rows:
        idx[(row.get("id"), row.get("model"))] = row
    return idx


def summarize_bucket_counts(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_model: Dict[str, Dict[str, int]] = {}
    totals: Dict[str, int] = {}

    for row in rows:
        model = row["model"]
        totals[model] = totals.get(model, 0) + 1
        by_model.setdefault(model, {})
        for b in row["buckets"].split("|"):
            if not b:
                continue
            by_model[model][b] = by_model[model].get(b, 0) + 1

    all_buckets = sorted({b for row in rows for b in row["buckets"].split("|") if b})
    out = []
    for model in sorted(totals.keys()):
        record = {"model": model, "n_flagged_cases": totals[model]}
        for b in all_buckets:
            cnt = by_model[model].get(b, 0)
            record[f"{b}_count"] = cnt
            record[f"{b}_rate"] = cnt / totals[model] if totals[model] else 0.0
        out.append(record)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_merged", type=str, required=True)
    ap.add_argument("--gpt_detail", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="outputs/metrics")
    ap.add_argument("--correctness_thres", type=int, default=2)
    ap.add_argument("--groundedness_thres", type=int, default=2)
    ap.add_argument("--max_cases_per_model", type=int, default=20,
                    help="每个模型最多导出多少条候选 case，便于人工挑选")
    args = ap.parse_args()

    pred_rows = load_jsonl(Path(args.pred_merged))
    detail_rows = load_jsonl(Path(args.gpt_detail))

    pred_by_id = {row["id"]: row for row in pred_rows}
    judge_index = build_index_by_id_model(detail_rows)

    candidate_rows = []

    for ex_id, pred_obj in pred_by_id.items():
        for model_name, pred_field in MODEL_FIELDS.items():
            key = (ex_id, model_name)
            if key not in judge_index:
                continue

            judge_row = judge_index[key]
            pred = pred_obj.get(pred_field, "")
            ref = pred_obj.get("reference", "")
            instruction = pred_obj.get("instruction", "")
            input_text = pred_obj.get("input", "")

            buckets, meta = classify_case(
                pred=pred,
                ref=ref,
                judge_row=judge_row,
                correctness_thres=args.correctness_thres,
                groundedness_thres=args.groundedness_thres,
            )

            if not buckets:
                continue

            candidate_rows.append({
                "id": ex_id,
                "model": model_name,
                "instruction": instruction,
                "input": input_text,
                "reference": ref,
                "prediction": pred,
                "clinical_correctness": judge_row.get("clinical_correctness"),
                "completeness": judge_row.get("completeness"),
                "safety": judge_row.get("safety"),
                "groundedness": judge_row.get("groundedness"),
                "format_adherence": judge_row.get("format_adherence"),
                "fabricated_link_or_org_flag": judge_row.get("fabricated_link_or_org_flag"),
                "short_rationale": judge_row.get("short_rationale", ""),
                "major_issue": judge_row.get("major_issue", ""),
                "buckets": "|".join(buckets),
                "num_sections_present": meta.get("num_sections_present", 0),
                "pred_len": meta.get("pred_len", 0),
                "ref_len": meta.get("ref_len", 0),
                "len_ratio": meta.get("len_ratio", 0),
                "repeat_ratio": meta.get("repeat_ratio", 0),
            })

    # 排序：优先低 correctness / groundedness / fabricated / runaway
    def sort_key(x):
        return (
            x["model"],
            x["clinical_correctness"],
            x["groundedness"],
            -x["fabricated_link_or_org_flag"],
            -x["len_ratio"],
            -x["repeat_ratio"],
        )

    candidate_rows = sorted(candidate_rows, key=sort_key)

    # 每个模型只留前 K 个最典型的，方便人工读
    final_rows = []
    per_model_count = {}
    for row in candidate_rows:
        m = row["model"]
        per_model_count[m] = per_model_count.get(m, 0)
        if per_model_count[m] >= args.max_cases_per_model:
            continue
        final_rows.append(row)
        per_model_count[m] += 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    detail_out = out_dir / "error_bucket_candidates.jsonl"
    summary_out = out_dir / "error_bucket_summary.csv"

    with detail_out.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    bucket_summary = summarize_bucket_counts(final_rows)

    if bucket_summary:
        fieldnames = list(bucket_summary[0].keys())
        with summary_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(bucket_summary)
    else:
        with summary_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "n_flagged_cases"])

    print(f"[OK] Wrote: {detail_out}")
    print(f"[OK] Wrote: {summary_out}")


if __name__ == "__main__":
    main()