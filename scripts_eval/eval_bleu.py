import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

# 依赖：nltk
# pip install nltk
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction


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


def clean_output(text: str, markers: List[str], max_tokens: int, max_sents: int) -> str:
    text = (text or "").strip()
    text = truncate_at_markers(text, markers)
    if max_sents > 0:
        text = limit_sentences(text, max_sents)
    if max_tokens > 0:
        text = limit_tokens_whitespace(text, max_tokens)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_ws(text: str) -> List[str]:
    # BLEU 的 tokenization：这里用 whitespace token，和你 ROUGE 的截断保持一致/可比
    # 如果你之后想更严格（如 nltk.word_tokenize），要确保 ref/pred 一致。
    return text.split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_merged", type=str, required=True, help="pred_merged.jsonl 路径")
    ap.add_argument("--out_dir", type=str, default="outputs/metrics", help="输出目录")
    ap.add_argument("--max_tokens", type=int, default=250, help="最多保留多少 whitespace tokens（0 不截断）")
    ap.add_argument("--max_sents", type=int, default=0, help="最多保留多少句（0 不截断）")
    ap.add_argument("--per_example", action="store_true", help="是否输出每条样本的 sentence BLEU")
    args = ap.parse_args()

    pred_path = Path(args.pred_merged)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # smoothing：强烈建议（否则一堆 0）
    smoothie = SmoothingFunction().method4

    model_fields = {
        "baseline": "pred_baseline",
        "lora": "pred_lora",
        "qlora": "pred_qlora",
    }

    # corpus_bleu 需要：list_of_references（每个样本可多个 ref，这里只有一个 ref）
    #   references: List[List[List[str]]]  (outer=examples, mid=ref_list, inner=tokens)
    #   hypotheses: List[List[str]]        (outer=examples, inner=tokens)
    refs_tok: List[List[List[str]]] = []
    hyps_tok_by_model: Dict[str, List[List[str]]] = {m: [] for m in model_fields}

    # sentence bleu per-example
    sent_bleu_by_model: Dict[str, List[float]] = {m: [] for m in model_fields}
    per_rows = []

    with pred_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            ex_id = obj.get("id", line_idx)

            # 为保证可比 & 防止极长 ref 让计算/对齐崩掉：ref 也做同样截断
            ref = clean_output(obj.get("reference", ""), DEFAULT_CUTOFF_MARKERS, args.max_tokens, args.max_sents)
            ref_toks = tokenize_ws(ref)
            refs_tok.append([ref_toks])  # 单 reference -> [ref_toks]

            for model_name, field in model_fields.items():
                pred = clean_output(obj.get(field, ""), DEFAULT_CUTOFF_MARKERS, args.max_tokens, args.max_sents)
                pred_toks = tokenize_ws(pred)

                hyps_tok_by_model[model_name].append(pred_toks)

                # sentence BLEU（单条）
                sb = sentence_bleu(
                    references=[ref_toks],
                    hypothesis=pred_toks,
                    smoothing_function=smoothie,
                    weights=(0.25, 0.25, 0.25, 0.25),  # BLEU-4
                )
                sent_bleu_by_model[model_name].append(sb)

                if args.per_example:
                    per_rows.append({"id": ex_id, "model": model_name, "sentence_bleu": sb})

    # corpus BLEU（整体）
    out_csv = out_dir / "metrics_bleu.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as wf:
        writer = csv.DictWriter(wf, fieldnames=["model", "corpus_bleu", "sentence_bleu_mean"])
        writer.writeheader()

        for model_name in model_fields.keys():
            hyps = hyps_tok_by_model[model_name]
            cb = corpus_bleu(
                list_of_references=refs_tok,
                hypotheses=hyps,
                smoothing_function=smoothie,
                weights=(0.25, 0.25, 0.25, 0.25),
            )
            sb_mean = sum(sent_bleu_by_model[model_name]) / max(1, len(sent_bleu_by_model[model_name]))
            writer.writerow({"model": model_name, "corpus_bleu": cb, "sentence_bleu_mean": sb_mean})

    if args.per_example:
        out_per = out_dir / "metrics_bleu_per_example.csv"
        with out_per.open("w", newline="", encoding="utf-8") as wf:
            writer = csv.DictWriter(wf, fieldnames=["id", "model", "sentence_bleu"])
            writer.writeheader()
            writer.writerows(per_rows)

    print(f"[OK] Wrote: {out_csv}")
    if args.per_example:
        print(f"[OK] Wrote: {out_dir / 'metrics_bleu_per_example.csv'}")


if __name__ == "__main__":
    main()