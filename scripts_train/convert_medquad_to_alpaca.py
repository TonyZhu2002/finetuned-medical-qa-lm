import json
from pathlib import Path

IN_DIR = Path("data/processed")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SYSTEM_PROMPT = (
    "You are a cautious medical assistant. Follow these rules:\n"
    "1) Do not provide a diagnosis.\n"
    "2) Use uncertainty and avoid overconfident language.\n"
    "3) Recommend seeking professional care when appropriate.\n"
    "4) Use the exact output structure below.\n\n"
    "Output structure (exact headings):\n"
    "Summary:\n"
    "Possible Causes:\n"
    "Recommended Next Steps:\n"
    "Safety Disclaimer:\n"
)

DISCLAIMER_LINE = (
    "Safety Disclaimer: This information is for educational purposes only and is not medical advice or a diagnosis. "
    "If symptoms are severe, worsening, or you are unsure, seek professional medical care."
)

MAX_NEXT_STEPS_CHARS = 1200  # 先保守，后面看生成质量再调大

def is_text(x):
    return isinstance(x, str) and x.strip()

def clamp(x: str, max_chars: int) -> str:
    x = x.strip().replace("\r\n", "\n").replace("\r", "\n")
    if len(x) <= max_chars:
        return x
    return x[:max_chars].rsplit(" ", 1)[0] + "..."

def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def build_instruction(ex):
    q = ex["question"].strip()
    qt = ex.get("question_type") or "unknown"
    src = ex.get("document_source") or "unknown"
    # instruction 是用户提示内容（会和 input 拼接），这里尽量短
    return f"Question type: {qt}\nSource: {src}\n\nQuestion: {q}"

def build_output(ex):
    q = ex["question"].strip()
    a = ex["answer"].strip()

    summary = f"Summary: The user is asking about: {q}"
    causes = "Possible Causes: Not enough information to determine exact causes. Consider multiple possibilities."
    next_steps = "Recommended Next Steps: " + clamp(a, MAX_NEXT_STEPS_CHARS)
    return "\n".join([summary, causes, next_steps, DISCLAIMER_LINE])

def convert(split_name: str):
    in_path = IN_DIR / f"medquad_filtered_{split_name}.jsonl"
    out_path = OUT_DIR / f"medquad_alpaca_{split_name}.jsonl"

    raw = load_jsonl(in_path)
    kept = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ex in raw:
            if not (is_text(ex.get("question")) and is_text(ex.get("answer"))):
                continue
            item = {
                "instruction": build_instruction(ex),
                "input": "",
                "output": build_output(ex),
                "system": SYSTEM_PROMPT
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            kept += 1

    print(f"{split_name}: wrote {kept} -> {out_path}")

def main():
    for s in ["train", "dev", "test"]:
        convert(s)

if __name__ == "__main__":
    main()
