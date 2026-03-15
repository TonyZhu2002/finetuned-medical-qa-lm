# run_baseline.py
# Baseline inference script
# - Runs base model (no LoRA) on a JSONL test set
# - Saves outputs to outputs/baseline_A.jsonl
# - Defaults are tuned to FINISH FAST (good for midterm)
#
# Expected input JSONL format (one per line):
# {"instruction": "...", "input": "", "output": "..."}   # output can exist or be empty
#
# Usage:
#   (venv) PS ...\LLaMA-Factory> python .\run_baseline.py
#
# Optional env overrides:
#   $env:TEST_PATH="data\medquad\test.jsonl"
#   $env:OUT_PATH="outputs\baseline_A.jsonl"
#   $env:LIMIT="300"
#   $env:MAX_NEW_TOKENS="128"
#   $env:MODEL_DIR="models\mistral-7b"
#   $env:PROMPT_PATH="baseline_prompt.txt"

import os
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def getenv_int(name: str, default: int | None) -> int | None:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return int(v)


def main() -> None:
    model_dir = os.getenv("MODEL_DIR", r"models\mistral-7b")
    test_path = os.getenv("TEST_PATH", r"data\medquad\test.jsonl")
    prompt_path = os.getenv("PROMPT_PATH", r"baseline_prompt.txt")
    out_path = os.getenv("OUT_PATH", r"outputs\baseline_A.jsonl")
 
    limit = getenv_int("LIMIT", 50)
    max_new_tokens = getenv_int("MAX_NEW_TOKENS", 128)

    do_sample = os.getenv("DO_SAMPLE", "false").lower() in ("1", "true", "yes")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    if not Path(prompt_path).exists():
        raise FileNotFoundError(
            f"Missing {prompt_path}. Create it (baseline_prompt.txt) with your structured template."
        )
    system_prompt = Path(prompt_path).read_text(encoding="utf-8").strip()

    print(f"[info] Loading tokenizer from: {model_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"[info] Loading model from: {model_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    def build_prompt(question: str) -> str:
        return (
            f"{system_prompt}\n\n"
            f"Patient question:\n{question}\n\n"
            f"Answer:\n"
        )

    print(f"[info] Reading test set: {test_path}")
    if not Path(test_path).exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    t0 = time.time()
    n_done = 0

    with open(test_path, "r", encoding="utf-8") as f_in, open(out_path, "w", encoding="utf-8") as f_out:
        for i, line in enumerate(f_in):
            if limit is not None and i >= limit:
                break

            line = line.strip()
            if not line:
                continue

            ex = json.loads(line)
            question = ex.get("instruction") or ex.get("question")
            if not question:
                continue

            prompt = build_prompt(str(question).strip())

            inputs = tokenizer(prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=float(os.getenv("TEMPERATURE", "0.7")) if do_sample else None,
                    top_p=float(os.getenv("TOP_P", "0.9")) if do_sample else None,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            decoded = tokenizer.decode(out_ids[0], skip_special_tokens=True)
            pred = decoded.split("Answer:", 1)[-1].strip()

            record = {
                "instruction": question,
                "model": "baseline_A",
                "prediction": pred,
            }
            f_out.write(json.dumps(record, ensure_ascii=False) + "\n")

            n_done += 1
            if n_done % 10 == 0:
                elapsed = time.time() - t0
                print(f"[progress] {n_done} done | elapsed {elapsed:.1f}s")

    elapsed = time.time() - t0
    print(f"[done] Wrote {n_done} predictions to: {out_path}")
    print(f"[done] Total time: {elapsed/60:.2f} minutes")


if __name__ == "__main__":
    main()
