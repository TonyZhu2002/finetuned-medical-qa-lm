import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

# 依赖：bert-score
# pip install bert-score
from bert_score import score as bertscore_score


DEFAULT_CUTOFF_MARKERS = [
    "Human:", "Assistant:",
    "### Instruction:", "### Response:", "### Input:",
    "[INST]", "[/INST]",
    "<|user|>", "<|assistant|>", "<|system|>",
]

_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!。！？])\s+")


def truncate_at_markers(text: str, markers: List[str]) -> str:
    if not text:
        return ""
    cut_pos = None
    for m in markers:
        idx = text.find(m)
        if idx != -1:
            if cut_pos is None or idx < cut_pos:
                cut_pos = idx
    if cut_pos is not None:
        text = text[:cut_pos]
    return text.strip()


def limit_tokens_whitespace(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return text
    toks = text.split()
    if len(toks) <= max_tokens:
        return text
    return " ".join(toks[:max_tokens]).strip()


def limit_sentences(text: str, max_sents: int) -> str:
    if max_sents <= 0:
        return text
    sents = _SENT_SPLIT_RE.split(text.strip())
    if len(sents) <= max_sents:
        return text.strip()
    return " ".join(sents[:max_sents]).strip()


def clean_output(text: str, markers: List[str], max_tokens: int, max_sents: int, max_chars: int) -> str:
    """
    清洗策略（与 ROUGE/BLEU 保持一致）：
    1) marker 截断（强烈建议）
    2) 可选句子截断
    3) 可选 token 截断
    4) 字符硬截断（防极端广告/重复导致BERTScore变慢&变差）
    """
    text = (text or "").strip()
    text = truncate_at_markers(text, markers)

    if max_sents > 0:
        text = limit_sentences(text, max_sents)
    if max_tokens > 0:
        text = limit_tokens_whitespace(text, max_tokens)

    text = re.sub(r"\s+", " ", text).strip()

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip()

    return text


def mean(xs: List[float]) -> float:
    return sum(xs) / max(1, len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_merged", type=str, required=True, help="pred_merged.jsonl 路径")
    ap.add_argument("--out_dir", type=str, default="outputs/metrics", help="输出目录")
    ap.add_argument("--model", type=str, default="roberta-large",
                    help="BERTScore backbone，例如 roberta-large / microsoft/deberta-xlarge-mnli")
    ap.add_argument("--batch_size", type=int, default=32, help="BERTScore batch size（显存不够就调小）")
    ap.add_argument("--device", type=str, default=None, help="cuda / cpu / None(自动)")
    ap.add_argument("--max_tokens", type=int, default=250, help="清洗后最多保留多少 whitespace tokens（0 不截断）")
    ap.add_argument("--max_sents", type=int, default=0, help="清洗后最多保留多少句（0 不截断）")
    ap.add_argument("--max_chars", type=int, default=4000, help="清洗后最多保留多少字符（0 不截断）")
    ap.add_argument("--per_example", action="store_true", help="是否输出 per-example 的 P/R/F1")
    ap.add_argument("--no_idf", action="store_true", help="关闭 idf（默认不开启idf，保持更快更稳定）")
    args = ap.parse_args()

    pred_path = Path(args.pred_merged)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_fields = {
        "baseline": "pred_baseline",
        "lora": "pred_lora",
        "qlora": "pred_qlora",
    }

    # 收集文本（BERTScore 更适合批量跑）
    refs: List[str] = []
    hyps_by_model: Dict[str, List[str]] = {m: [] for m in model_fields}

    ids: List[str] = []

    with pred_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            ex_id = obj.get("id", line_idx)
            ids.append(str(ex_id))

            # 为保证可比 & 避免 ref 极长拖慢：reference 也做同样截断
            ref = clean_output(obj.get("reference", ""), DEFAULT_CUTOFF_MARKERS,
                               max_tokens=args.max_tokens, max_sents=args.max_sents, max_chars=args.max_chars)
            refs.append(ref)

            for model_name, field in model_fields.items():
                pred = clean_output(obj.get(field, ""), DEFAULT_CUTOFF_MARKERS,
                                    max_tokens=args.max_tokens, max_sents=args.max_sents, max_chars=args.max_chars)
                hyps_by_model[model_name].append(pred)

    # 逐模型计算 BERTScore（P/R/F1）
    summary_rows = []
    per_rows = []

    for model_name in model_fields.keys():
        cands = hyps_by_model[model_name]

        P, R, F1 = bertscore_score(
            cands=cands,
            refs=refs,
            model_type=args.model,
            lang="en",                 # 你的数据是英文医疗问答；如果你混中文就要改
            verbose=True,              # 有进度输出，防止“像卡住”
            batch_size=args.batch_size,
            device=args.device,
            idf=not args.no_idf,       # 可选：idf（更慢一点，可能更鲁棒）
            rescale_with_baseline=False
        )

        P_list = P.tolist()
        R_list = R.tolist()
        F1_list = F1.tolist()

        summary_rows.append({
            "model": model_name,
            "bertscore_precision_mean": mean(P_list),
            "bertscore_recall_mean": mean(R_list),
            "bertscore_f1_mean": mean(F1_list),
        })

        if args.per_example:
            for i in range(len(ids)):
                per_rows.append({
                    "id": ids[i],
                    "model": model_name,
                    "bertscore_precision": P_list[i],
                    "bertscore_recall": R_list[i],
                    "bertscore_f1": F1_list[i],
                })

    # 写总体 CSV
    out_csv = out_dir / "metrics_bertscore.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as wf:
        writer = csv.DictWriter(
            wf,
            fieldnames=["model", "bertscore_precision_mean", "bertscore_recall_mean", "bertscore_f1_mean"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # 可选：写 per-example
    if args.per_example:
        out_per = out_dir / "metrics_bertscore_per_example.csv"
        with out_per.open("w", newline="", encoding="utf-8") as wf:
            writer = csv.DictWriter(
                wf,
                fieldnames=["id", "model", "bertscore_precision", "bertscore_recall", "bertscore_f1"]
            )
            writer.writeheader()
            writer.writerows(per_rows)

    print(f"[OK] Wrote: {out_csv}")
    if args.per_example:
        print(f"[OK] Wrote: {out_dir / 'metrics_bertscore_per_example.csv'}")


if __name__ == "__main__":
    main()