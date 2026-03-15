import json
import random
from pathlib import Path
from datasets import load_dataset

DATASET = "lavita/MedQuAD"
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_DOC_RATIO = 0.8
DEV_DOC_RATIO = 0.1

MAX_ANSWER_CHARS = 5000  # 先控制长尾；后面需要更长再调到 8000/12000

def is_valid_text(x):
    return isinstance(x, str) and x.strip()

def main():
    ds = load_dataset(DATASET)["train"]

    # 1) filter: keep only rows with non-empty answers + reasonable length
    filtered = []
    for ex in ds:
        q = ex.get("question")
        a = ex.get("answer")
        if not (is_valid_text(q) and is_valid_text(a)):
            continue
        if len(a) > MAX_ANSWER_CHARS:
            continue
        filtered.append(ex)

    print("raw rows:", ds.num_rows)
    print("filtered rows:", len(filtered))

    # 2) group by document_id
    doc2rows = {}
    for ex in filtered:
        doc_id = ex.get("document_id", "UNKNOWN")
        doc2rows.setdefault(doc_id, []).append(ex)

    doc_ids = list(doc2rows.keys())
    random.seed(SEED)
    random.shuffle(doc_ids)

    n_docs = len(doc_ids)
    n_train_docs = int(n_docs * TRAIN_DOC_RATIO)
    n_dev_docs = int(n_docs * DEV_DOC_RATIO)

    train_docs = set(doc_ids[:n_train_docs])
    dev_docs = set(doc_ids[n_train_docs:n_train_docs + n_dev_docs])
    test_docs = set(doc_ids[n_train_docs + n_dev_docs:])

    train, dev, test = [], [], []
    for d, rows in doc2rows.items():
        if d in train_docs:
            train.extend(rows)
        elif d in dev_docs:
            dev.extend(rows)
        else:
            test.extend(rows)

    print("docs:", n_docs, "train/dev/test docs:", len(train_docs), len(dev_docs), len(test_docs))
    print("rows train/dev/test:", len(train), len(dev), len(test))

    # 3) save jsonl (raw examples for reproducibility; not yet formatted into instruction pairs)
    def dump_jsonl(path, rows):
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dump_jsonl(OUT_DIR / "medquad_filtered_train.jsonl", train)
    dump_jsonl(OUT_DIR / "medquad_filtered_dev.jsonl", dev)
    dump_jsonl(OUT_DIR / "medquad_filtered_test.jsonl", test)

    print("saved to:", OUT_DIR)

if __name__ == "__main__":
    main()
