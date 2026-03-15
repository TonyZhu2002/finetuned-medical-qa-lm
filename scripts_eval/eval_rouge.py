import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple
from tqdm import tqdm
# 依赖：rouge-score
# 安装：pip install rouge-score
from rouge_score import rouge_scorer


# -----------------------
# 文本清洗 / 截断
# -----------------------
DEFAULT_CUTOFF_MARKERS = [
    "Human:", "Assistant:",
    "### Instruction:", "### Response:", "### Input:",
    "[INST]", "[/INST]",
    "<|user|>", "<|assistant|>", "<|system|>",
]

_SENT_SPLIT_RE = re.compile(r"(?<=[\.\?\!。！？])\s+")


def truncate_at_markers(text: str, markers: List[str]) -> str:
    """如果出现 marker（如 Human:/Assistant:），只保留其前内容。"""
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
    """简单 whitespace token 截断（足够用于避免长广告/重复段落主导）。"""
    if max_tokens <= 0:
        return text
    toks = text.split()
    if len(toks) <= max_tokens:
        return text
    return " ".join(toks[:max_tokens]).strip()


def limit_sentences(text: str, max_sents: int) -> str:
    """按句号/问号/感叹号（中英文）粗略切句截断。"""
    if max_sents <= 0:
        return text
    sents = _SENT_SPLIT_RE.split(text.strip())
    if len(sents) <= max_sents:
        return text.strip()
    return " ".join(sents[:max_sents]).strip()


def clean_output(
    text: str,
    markers: List[str],
    max_tokens: int,
    max_sents: int,
) -> str:
    """组合清洗：marker 截断 + token/句子截断（两者都可用）。"""
    text = (text or "").strip()

    # 1) marker 截断（强烈建议）
    text = truncate_at_markers(text, markers)

    # 2) 可选：句子截断（先做句子再做 token，避免句子断裂太严重）
    if max_sents > 0:
        text = limit_sentences(text, max_sents)

    # 3) 可选：token 截断
    if max_tokens > 0:
        text = limit_tokens_whitespace(text, max_tokens)

    # 4) 额外小清洗：去掉多余空白
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------
# ROUGE 计算
# -----------------------
def rouge_scores(pred: str, ref: str, scorer: rouge_scorer.RougeScorer) -> Dict[str, float]:
    """
    返回 ROUGE-1/2/L 的 F1（fmeasure）。
    """
    s = scorer.score(ref, pred)  # rouge_score 的接口：score(target, prediction)
    return {
        "rouge1": s["rouge1"].fmeasure,
        "rouge2": s["rouge2"].fmeasure,
        "rougeL": s["rougeL"].fmeasure,
    }


def mean_dict(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    if not dicts:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    keys = dicts[0].keys()
    out = {}
    for k in keys:
        out[k] = sum(d[k] for d in dicts) / len(dicts)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_merged", type=str, required=True,
                    help="pred_merged.jsonl 路径（每行含 reference + 三路预测）")
    ap.add_argument("--out_dir", type=str, default="outputs/metrics",
                    help="输出目录（写 metrics_rouge.csv 等）")
    ap.add_argument("--max_tokens", type=int, default=250,
                    help="预测输出最多保留多少 whitespace tokens（0 表示不截断）")
    ap.add_argument("--max_sents", type=int, default=0,
                    help="预测输出最多保留多少句（0 表示不截断）")
    ap.add_argument("--no_stemmer", action="store_true",
                    help="关闭 stemming（默认开启）")
    ap.add_argument("--per_example", action="store_true",
                    help="是否输出每条样本的 per-example 分数 CSV")
    args = ap.parse_args()

    pred_path = Path(args.pred_merged)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=(not args.no_stemmer))

    model_fields = {
        "baseline": "pred_baseline",
        "lora": "pred_lora",
        "qlora": "pred_qlora",
    }

    # 聚合容器
    agg_scores: Dict[str, List[Dict[str, float]]] = {m: [] for m in model_fields}
    per_example_rows = []  # 可选：每条样本的分数

    with pred_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(tqdm(f, desc="ROUGE")):
            if not line.strip():
                continue
            obj = json.loads(line)

            ex_id = obj.get("id", line_idx)
            ref_raw = obj.get("reference", "")
            ref = clean_output(ref_raw, DEFAULT_CUTOFF_MARKERS, max_tokens=0, max_sents=0)  # reference 一般不截断

            for model_name, field in model_fields.items():
                pred_raw = obj.get(field, "")
                pred = clean_output(
                    pred_raw,
                    DEFAULT_CUTOFF_MARKERS,
                    max_tokens=args.max_tokens,
                    max_sents=args.max_sents,
                )

                scores = rouge_scores(pred=pred, ref=ref, scorer=scorer)
                agg_scores[model_name].append(scores)

                if args.per_example:
                    per_example_rows.append({
                        "id": ex_id,
                        "model": model_name,
                        "rouge1": scores["rouge1"],
                        "rouge2": scores["rouge2"],
                        "rougeL": scores["rougeL"],
                    })

    # 写总体 mean
    out_csv = out_dir / "metrics_rouge.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as wf:
        writer = csv.DictWriter(wf, fieldnames=["model", "rouge1", "rouge2", "rougeL", "overall_mean"])
        writer.writeheader()
        for model_name, scores_list in agg_scores.items():
            m = mean_dict(scores_list)
            overall = (m["rouge1"] + m["rouge2"] + m["rougeL"]) / 3.0
            writer.writerow({
                "model": model_name,
                "rouge1": m["rouge1"],
                "rouge2": m["rouge2"],
                "rougeL": m["rougeL"],
                "overall_mean": overall,
            })

    # 可选：写 per-example
    if args.per_example:
        out_per = out_dir / "metrics_rouge_per_example.csv"
        with out_per.open("w", newline="", encoding="utf-8") as wf:
            writer = csv.DictWriter(wf, fieldnames=["id", "model", "rouge1", "rouge2", "rougeL"])
            writer.writeheader()
            for r in per_example_rows:
                writer.writerow(r)

    print(f"[OK] Wrote: {out_csv}")
    if args.per_example:
        print(f"[OK] Wrote: {out_dir / 'metrics_rouge_per_example.csv'}")


if __name__ == "__main__":
    main()