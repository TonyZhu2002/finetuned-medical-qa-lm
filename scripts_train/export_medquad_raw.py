from datasets import load_dataset
from pathlib import Path
import json

DATASET = "lavita/MedQuAD"
OUT = Path("data/raw/medquad_hf_train.jsonl")
OUT.parent.mkdir(parents=True, exist_ok=True)

def main():
    ds = load_dataset(DATASET)["train"]
    with OUT.open("w", encoding="utf-8") as f:
        for ex in ds:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print("saved:", OUT, "rows:", ds.num_rows)

if __name__ == "__main__":
    main()
