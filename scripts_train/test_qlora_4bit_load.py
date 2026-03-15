import argparse
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--device_map", type=str, default="auto")
    ap.add_argument("--max_new_tokens", type=int, default=8)
    args = ap.parse_args()

    # 0) Import BitsAndBytesConfig (hard requirement)
    try:
        from transformers import BitsAndBytesConfig
    except Exception as e:
        raise SystemExit(
            "FAIL: cannot import BitsAndBytesConfig. "
            "This usually means transformers version mismatch or environment issue."
        ) from e

    # 1) Ensure bitsandbytes is importable
    try:
        import bitsandbytes as bnb  # noqa: F401
    except Exception as e:
        raise SystemExit(
            "FAIL: cannot import bitsandbytes. 4-bit load won't work without it."
        ) from e

    torch_dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    print("=== 4-bit load smoke test ===")
    print(f"base_model: {args.base_model}")
    print(f"dtype: {args.dtype}")
    print(f"device_map: {args.device_map}")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.base_model, use_fast=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=qconf,
        device_map=args.device_map,
        trust_remote_code=True,
        dtype=torch_dtype,  # keep your env's convention
    )
    model.eval()
    load_s = time.time() - t0

    loaded_flag = getattr(model, "is_loaded_in_4bit", None)
    print(f"load_time_sec: {load_s:.1f}")
    print(f"model.is_loaded_in_4bit: {loaded_flag}")

    linear4bit_count = 0
    try:
        import bitsandbytes as bnb
        Linear4bit = getattr(bnb.nn, "Linear4bit", None)
        if Linear4bit is not None:
            for m in model.modules():
                if isinstance(m, Linear4bit):
                    linear4bit_count += 1
    except Exception:
        pass
    print(f"bnb.nn.Linear4bit layers: {linear4bit_count}")

    if loaded_flag is not True and linear4bit_count == 0:
        raise SystemExit(
            "FAIL: Model does not appear to be 4-bit loaded "
            "(is_loaded_in_4bit != True and no Linear4bit layers found)."
        )

    # 3) Minimal generation smoke test
    prompt = "### Instruction:\nSay 'ok'.\n\n### Response:\n"
    enc = tok(prompt, return_tensors="pt")  # <-- FIX: no return_dict
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.inference_mode():
        out = model.generate(
            **enc,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
    gen = out[0][enc["input_ids"].shape[-1]:]
    text = tok.decode(gen, skip_special_tokens=True)
    print("=== generation output ===")
    print(text.strip())

    print("PASS: 4-bit load + generate succeeded.")


if __name__ == "__main__":
    main()