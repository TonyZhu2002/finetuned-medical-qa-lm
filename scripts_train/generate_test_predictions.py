#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gc
import json
import os
import platform
import time
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# ----------------------------
# JSONL helpers
# ----------------------------
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_json(path: str, obj: Dict[str, Any], indent: int = 2) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def append_jsonl(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_jsonl_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for _ in f:
            n += 1
    return n


# ----------------------------
# Prompt
# ----------------------------
def format_alpaca_prompt(ex: Dict[str, Any]) -> str:
    inst = (ex.get("instruction") or "").strip()
    inp = (ex.get("input") or "").strip()
    if inp:
        return f"### Instruction:\n{inst}\n\n### Input:\n{inp}\n\n### Response:\n"
    return f"### Instruction:\n{inst}\n\n### Response:\n"


# ----------------------------
# Tokenization + Generation
# ----------------------------
def build_inputs(tokenizer, prompt: str) -> Dict[str, torch.Tensor]:
    # IMPORTANT: No chat_template; pure Alpaca prompt for consistency.
    # Also IMPORTANT: do NOT pass return_dict=True (your tokenizer doesn't accept it).
    enc = tokenizer(prompt, return_tensors="pt")
    return enc


@torch.inference_mode()
def generate_one(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    enc = build_inputs(tokenizer, prompt)

    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        pad_token_id=pad_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    if do_sample:
        gen_kwargs.update(dict(temperature=temperature, top_p=top_p, top_k=top_k))

    out = model.generate(input_ids=enc["input_ids"], attention_mask=enc.get("attention_mask"), **gen_kwargs)
    gen_tokens = out[0][enc["input_ids"].shape[-1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return text.strip()


# ----------------------------
# Model loading
# ----------------------------
def load_tokenizer(model_name_or_path: str):
    tok = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _make_bnb_4bit_config(compute_dtype: torch.dtype):
    try:
        from transformers import BitsAndBytesConfig  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Requested --qlora_4bit but BitsAndBytesConfig import failed. "
            "Install/enable bitsandbytes-compatible environment or run without --qlora_4bit."
        ) from e

    # Common QLoRA config (nf4 + double quant)
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(
    model_name_or_path: str,
    dtype: str,
    device_map: str = "auto",
    qlora_4bit: bool = False,
):
    torch_dtype = torch.float16 if dtype == "float16" else torch.bfloat16

    kwargs = dict(
        device_map=device_map,
        trust_remote_code=True,
        dtype=torch_dtype,  # per your environment: dtype (NOT torch_dtype)
    )

    if qlora_4bit:
        # Force real 4-bit quantized base
        # Hard requirement: bitsandbytes must work
        try:
            import bitsandbytes as _bnb  # noqa: F401
        except Exception as e:
            raise RuntimeError(
                "Requested --qlora_4bit but cannot import bitsandbytes."
            ) from e

        kwargs["quantization_config"] = _make_bnb_4bit_config(compute_dtype=torch_dtype)

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)
    model.eval()
    return model


def load_lora_model(base_model, adapter_path: str):
    m = PeftModel.from_pretrained(base_model, adapter_path)
    m.eval()
    return m


def cleanup_model(model) -> None:
    try:
        del model
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


# ----------------------------
# Logging / self-check
# ----------------------------
def get_env_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch_version": getattr(torch, "__version__", "unknown"),
    }
    try:
        import transformers  # type: ignore
        info["transformers_version"] = getattr(transformers, "__version__", "unknown")
    except Exception:
        info["transformers_version"] = "unknown"

    try:
        import peft  # type: ignore
        info["peft_version"] = getattr(peft, "__version__", "unknown")
    except Exception:
        info["peft_version"] = "unknown"

    if torch.cuda.is_available():
        info["cuda_available"] = True
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["cuda_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
    else:
        info["cuda_available"] = False
    return info


def model_selfcheck(model) -> Dict[str, Any]:
    d: Dict[str, Any] = {}
    try:
        d["model_dtype_attr"] = str(getattr(model, "dtype", "unknown"))
    except Exception:
        d["model_dtype_attr"] = "unknown"
    try:
        p = next(model.parameters())
        d["first_param_dtype"] = str(p.dtype)
        d["first_param_device"] = str(p.device)
    except Exception:
        d["first_param_dtype"] = "unknown"
        d["first_param_device"] = "unknown"

    d["is_loaded_in_4bit"] = bool(getattr(model, "is_loaded_in_4bit", False))

    if hasattr(model, "hf_device_map"):
        try:
            d["hf_device_map"] = model.hf_device_map
        except Exception:
            d["hf_device_map"] = "unavailable"
    else:
        d["hf_device_map"] = None
    return d


def assert_4bit_loaded(model) -> None:
    # Hard guard to avoid "thought it was 4-bit but actually wasn't"
    if not bool(getattr(model, "is_loaded_in_4bit", False)):
        raise RuntimeError(
            "QLoRA 4-bit was requested but model.is_loaded_in_4bit is False. "
            "Refusing to continue (to avoid invalid '4-bit' claims)."
        )


# ----------------------------
# Stage runner
# ----------------------------
def run_stage(
    stage_name: str,
    model,
    tokenizer,
    data: List[Dict[str, Any]],
    out_path: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    resume: bool,
    log_every: int,
) -> Tuple[int, float]:
    already = count_jsonl_lines(out_path) if resume else 0
    if already > len(data):
        raise RuntimeError(
            f"[{stage_name}] Existing {out_path} has {already} lines but dataset has {len(data)} rows. "
            "Refusing to resume due to mismatch."
        )

    start_idx = already
    if start_idx > 0:
        print(f"[{stage_name}] resume: found {already} lines, continue from idx={start_idx}")

    t0 = time.time()
    processed = 0

    for i in range(start_idx, len(data)):
        ex = data[i]
        prompt = format_alpaca_prompt(ex)
        ref = ex.get("output")

        pred = generate_one(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

        row = {
            "id": ex.get("id", i),
            "instruction": ex.get("instruction"),
            "input": ex.get("input"),
            "reference": ref,
            "prediction": pred,
        }
        append_jsonl(out_path, row)
        processed += 1

        if (i + 1) % log_every == 0:
            elapsed_min = (time.time() - t0) / 60.0
            print(f"[{stage_name} {i+1}/{len(data)}] elapsed={elapsed_min:.1f} min")

    return processed, time.time() - t0


def build_merged(
    baseline_path: str,
    lora_path: str,
    qlora_path: str,
    merged_path: str,
    strict_id_match: bool = True,
) -> None:
    def _iter(path: str):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)

    n_b = count_jsonl_lines(baseline_path)
    n_l = count_jsonl_lines(lora_path)
    n_q = count_jsonl_lines(qlora_path)
    if not (n_b == n_l == n_q):
        raise RuntimeError(
            f"Cannot merge: line counts differ baseline={n_b}, lora={n_l}, qlora={n_q}. "
            "Finish/resume stages until they match."
        )

    os.makedirs(os.path.dirname(merged_path), exist_ok=True)
    with open(merged_path, "w", encoding="utf-8") as out:
        for idx, (rb, rl, rq) in enumerate(zip(_iter(baseline_path), _iter(lora_path), _iter(qlora_path))):
            if strict_id_match and not (rb.get("id") == rl.get("id") == rq.get("id")):
                raise RuntimeError(
                    f"ID mismatch at line {idx}: baseline={rb.get('id')} lora={rl.get('id')} qlora={rq.get('id')}"
                )
            merged = {
                "id": rb.get("id"),
                "instruction": rb.get("instruction"),
                "input": rb.get("input"),
                "reference": rb.get("reference"),
                "pred_baseline": rb.get("prediction"),
                "pred_lora": rl.get("prediction"),
                "pred_qlora": rq.get("prediction"),
            }
            out.write(json.dumps(merged, ensure_ascii=False) + "\n")


# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--test_file", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="outputs/predictions")
    ap.add_argument("--lora_adapter", type=str, required=True)
    ap.add_argument("--qlora_adapter", type=str, required=True)

    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--top_k", type=int, default=50)

    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--limit", type=int, default=0)

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--qlora_4bit", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--strict_id_match", action="store_true")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data = read_jsonl(args.test_file)
    if args.limit and args.limit > 0:
        data = data[: args.limit]

    tokenizer = load_tokenizer(args.base_model)

    path_meta = os.path.join(args.out_dir, "pred_meta.json")
    path_speed = os.path.join(args.out_dir, "pred_speed.json")
    path_baseline = os.path.join(args.out_dir, "pred_baseline.jsonl")
    path_lora = os.path.join(args.out_dir, "pred_lora.jsonl")
    path_qlora = os.path.join(args.out_dir, "pred_qlora.jsonl")
    path_merged = os.path.join(args.out_dir, "pred_merged.jsonl")

    # Write meta first (overwrites)
    meta: Dict[str, Any] = {
        "base_model": args.base_model,
        "test_file": args.test_file,
        "num_examples": len(data),
        "dtype_arg": args.dtype,
        "decoding": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.do_sample,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
        },
        "prompt_format": "alpaca",
        "resume": bool(args.resume),
        "lora_adapter": args.lora_adapter,
        "qlora_adapter": args.qlora_adapter,
        "qlora_4bit_enabled": bool(args.qlora_4bit),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "env": get_env_info(),
    }
    write_json(path_meta, meta, indent=2)

    speed: Dict[str, Any] = {
        "timestamp": meta["timestamp"],
        "num_examples": len(data),
        "stages": {},
    }

    # ---------------- Baseline ----------------
    print("=== Stage 1/3: Baseline ===")
    base_model = load_base_model(args.base_model, dtype=args.dtype, device_map="auto", qlora_4bit=False)
    speed["stages"]["baseline"] = {"selfcheck": model_selfcheck(base_model)}

    n_proc, elapsed = run_stage(
        stage_name="baseline",
        model=base_model,
        tokenizer=tokenizer,
        data=data,
        out_path=path_baseline,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        resume=args.resume,
        log_every=args.log_every,
    )
    speed["stages"]["baseline"].update(
        {
            "processed_this_run": n_proc,
            "elapsed_seconds_this_run": elapsed,
            "sec_per_sample_this_run": (elapsed / n_proc) if n_proc > 0 else 0.0,
            "total_lines_after": count_jsonl_lines(path_baseline),
        }
    )
    cleanup_model(base_model)
    write_json(path_speed, speed, indent=2)

    # ---------------- LoRA ----------------
    print("=== Stage 2/3: LoRA ===")
    base_for_lora = load_base_model(args.base_model, dtype=args.dtype, device_map="auto", qlora_4bit=False)
    lora_model = load_lora_model(base_for_lora, args.lora_adapter)
    speed["stages"]["lora"] = {"selfcheck": model_selfcheck(lora_model)}

    n_proc, elapsed = run_stage(
        stage_name="lora",
        model=lora_model,
        tokenizer=tokenizer,
        data=data,
        out_path=path_lora,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        resume=args.resume,
        log_every=args.log_every,
    )
    speed["stages"]["lora"].update(
        {
            "processed_this_run": n_proc,
            "elapsed_seconds_this_run": elapsed,
            "sec_per_sample_this_run": (elapsed / n_proc) if n_proc > 0 else 0.0,
            "total_lines_after": count_jsonl_lines(path_lora),
        }
    )
    cleanup_model(lora_model)
    cleanup_model(base_for_lora)
    write_json(path_speed, speed, indent=2)

    # ---------------- QLoRA ----------------
    print("=== Stage 3/3: QLoRA ===")
    base_for_qlora = load_base_model(
        args.base_model,
        dtype=args.dtype,
        device_map="auto",
        qlora_4bit=bool(args.qlora_4bit),
    )
    if args.qlora_4bit:
        assert_4bit_loaded(base_for_qlora)

    qlora_model = load_lora_model(base_for_qlora, args.qlora_adapter)
    speed["stages"]["qlora"] = {
        "qlora_4bit_enabled": bool(args.qlora_4bit),
        "selfcheck": model_selfcheck(qlora_model),
    }

    n_proc, elapsed = run_stage(
        stage_name="qlora",
        model=qlora_model,
        tokenizer=tokenizer,
        data=data,
        out_path=path_qlora,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        resume=args.resume,
        log_every=args.log_every,
    )
    speed["stages"]["qlora"].update(
        {
            "processed_this_run": n_proc,
            "elapsed_seconds_this_run": elapsed,
            "sec_per_sample_this_run": (elapsed / n_proc) if n_proc > 0 else 0.0,
            "total_lines_after": count_jsonl_lines(path_qlora),
        }
    )
    cleanup_model(qlora_model)
    cleanup_model(base_for_qlora)
    write_json(path_speed, speed, indent=2)

    # ---------------- merged ----------------
    print("=== Building merged file ===")
    build_merged(
        baseline_path=path_baseline,
        lora_path=path_lora,
        qlora_path=path_qlora,
        merged_path=path_merged,
        strict_id_match=bool(args.strict_id_match),
    )

    print("Done.")
    print("Wrote / updated:")
    print(" - pred_meta.json")
    print(" - pred_speed.json")
    print(" - pred_baseline.jsonl")
    print(" - pred_lora.jsonl")
    print(" - pred_qlora.jsonl")
    print(" - pred_merged.jsonl")


if __name__ == "__main__":
    main()