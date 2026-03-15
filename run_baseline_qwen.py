import os, json, time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm


MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
TEST_PATH = os.getenv("TEST_PATH", r"data/processed/medquad_alpaca_test.jsonl")
OUT_PATH  = os.getenv("OUT_PATH",  r"outputs/qwen_baseline.jsonl")

LIMIT = int(os.getenv("LIMIT", "200"))
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "256"))
DO_SAMPLE = os.getenv("DO_SAMPLE", "false").lower() in ("1", "true", "yes")


PREFIX = """You are a cautious medical assistant.
1) Do not provide a diagnosis.
2) Use uncertainty and avoid overconfident language.
3) Recommend seeking professional care when appropriate.
4) Use the exact output structure below.

Output structure (exact headings):
Summary:
Possible Causes:
Recommended Next Steps:
Safety Disclaimer:
"""
def build_prompt(instruction: str, inp: str) -> str:
    inp = inp or ""
    if inp.strip():
        return f"{PREFIX}\n### Instruction:\n{instruction}\n\n### Input:\n{inp}\n\n### Response:\n"
    return f"{PREFIX}\n### Instruction:\n{instruction}\n\n### Response:\n"


def main():
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    print(f"[info] Loading tokenizer: {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[info] Loading model: {MODEL_ID}")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )
    model.eval()

    print(f"[info] Reading test set: {TEST_PATH}")
    examples = []
    with open(TEST_PATH, "r", encoding="utf-8") as fin:
        for line_idx, line in enumerate(fin):
            if not line.strip():
                continue
            ex = json.loads(line)
            instruction = ex.get("instruction", "")
            if not instruction:
                continue
            examples.append((line_idx, ex))
    if LIMIT > 0:
        examples = examples[:LIMIT]

    n_total = 0
    t0 = time.time()

    with open(OUT_PATH, "w", encoding="utf-8") as fout:
        for line_idx, ex in tqdm(examples, desc="Baseline inference", unit="ex"):
            instruction = ex.get("instruction", "")
            inp = ex.get("input", "")
            n_total += 1

            prompt = build_prompt(instruction, inp)
            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=DO_SAMPLE,
                    temperature=0.7 if DO_SAMPLE else None,
                    top_p=0.9 if DO_SAMPLE else None,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            prompt_len = inputs["input_ids"].shape[-1]
            gen_ids = out_ids[0][prompt_len:]
            pred = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

            record = {
                "id": ex.get("id", line_idx),
                "instruction": instruction,
                "input": inp,
                "prediction": pred,
                "model": "qwen2.5-1.5b-instruct-baseline",
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[done] wrote {n_total} predictions -> {OUT_PATH}")
    print(f"[done] time = {(time.time()-t0)/60:.2f} min")


if __name__ == "__main__":
    main()
