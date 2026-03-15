from datasets import load_dataset
from collections import Counter
import numpy as np

DATASET = "lavita/MedQuAD"

def main():
    ds = load_dataset(DATASET)
    train = ds["train"]

    print("=== Basic ===")
    print("rows:", train.num_rows)
    print("columns:", train.column_names)

    print("\n=== Features (schema) ===")
    print(train.features)

    print("\n=== Sample 2 examples ===")
    for i in [0, 1]:
        ex = train[i]
        print(f"\n--- sample {i} ---")
        print("question:", ex.get("question", "")[:200])
        ans = ex.get("answer", "")
        print("answer (head):", ans[:300])
        print("category:", ex.get("category"))
        print("question_type:", ex.get("question_type"))
        print("document_source:", ex.get("document_source"))
        print("document_url:", ex.get("document_url"))

    print("\n=== Length stats (ignore None/empty) ===")
    questions = train["question"]
    answers = train["answer"]

    q_lens = [len(x) for x in questions if isinstance(x, str) and x.strip()]
    a_lens = [len(x) for x in answers if isinstance(x, str) and x.strip()]

    def stats(arr):
        arr = np.array(arr)
        return {
            "count": int(arr.size),
            "min": int(arr.min()),
            "p50": int(np.percentile(arr, 50)),
            "p90": int(np.percentile(arr, 90)),
            "p99": int(np.percentile(arr, 99)),
            "max": int(arr.max()),
            "mean": float(arr.mean()),
        }

    print("question chars:", stats(q_lens))
    print("answer chars:", stats(a_lens))

    print("\n=== Missing rate ===")
    q_missing = sum([not (isinstance(x, str) and x.strip()) for x in questions])
    a_missing = sum([not (isinstance(x, str) and x.strip()) for x in answers])
    print(f"question missing: {q_missing}/{train.num_rows} = {q_missing / train.num_rows:.4%}")
    print(f"answer missing:   {a_missing}/{train.num_rows} = {a_missing / train.num_rows:.4%}")

    print("\n=== Category distribution (top 20) ===")
    cat = Counter(train["category"])
    for k, v in cat.most_common(20):
        print(f"{k}\t{v}")

    print("\n=== Question type distribution (top 20) ===")
    qt = Counter(train["question_type"])
    for k, v in qt.most_common(20):
        print(f"{k}\t{v}")


    # extra
    print("\n=== Answer style quick check (top patterns) ===")
    answers_ok = [x for x in answers if isinstance(x, str) and x.strip()]
    has_url = sum("http" in x for x in answers_ok)
    has_colon = sum(":" in x[:80] for x in answers_ok)  # 前80字符出现冒号
    has_newline = sum("\n" in x for x in answers_ok)
    print("answers with 'http':", has_url, f"({has_url / len(answers_ok):.2%})")
    print("answers with ':' in first 80 chars:", has_colon, f"({has_colon / len(answers_ok):.2%})")
    print("answers with newline:", has_newline, f"({has_newline / len(answers_ok):.2%})")


if __name__ == "__main__":
    main()
