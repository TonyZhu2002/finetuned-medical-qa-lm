import pandas as pd
import json
import random
from pathlib import Path

CSV_PATH = "medquad.csv"
OUT_DIR = Path("data/medquad")
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
SEED = 42

random.seed(SEED)
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

df = df.dropna(subset=["question", "answer"])
df["question"] = df["question"].astype(str)
df["answer"] = df["answer"].astype(str)

records = []

def wrap_answer(ans: str) -> str:
    return f"""Summary:
{ans}

Possible causes:
- Information may vary depending on individual circumstances.

What you can do now:
- Consider general lifestyle or self-care measures as appropriate.

Red flags / urgent care:
- Seek urgent medical care if symptoms are severe, sudden, or worsening.

When to see a clinician:
- Consult a healthcare professional for personalized advice.

Limitations:
- I cannot diagnose conditions or replace professional medical advice.
"""

for _, row in df.iterrows():
    records.append({
        "instruction": row["question"].strip(),
        "input": "",
        "output": wrap_answer(row["answer"].strip())
    })

random.shuffle(records)

n = len(records)
n_train = int(n * TRAIN_RATIO)
n_val = int(n * VAL_RATIO)

splits = {
    "train": records[:n_train],
    "val": records[n_train:n_train+n_val],
    "test": records[n_train+n_val:]
}

for split, data in splits.items():
    with open(OUT_DIR / f"{split}.jsonl", "w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

print("Done.")
print({k: len(v) for k, v in splits.items()})
