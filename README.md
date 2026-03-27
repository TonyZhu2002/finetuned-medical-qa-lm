# Fine-Tuning a Domain-Specific Medical QA Model

This project focuses on adapting a general-purpose large language model to the medical question answering (QA) domain, with an emphasis on safety, factual correctness, and structured responses.

We explore parameter-efficient fine-tuning methods (LoRA / QLoRA) on the MedQuAD dataset, and evaluate both automatic metrics and LLM-based factual judgments.

⸻

## Project Overview

	•	Base Model: Qwen2.5-1.5B-Instruct
	•	Dataset: MedQuAD (cleaned & filtered)
	•	Fine-tuning Methods:
	•	Baseline (no fine-tuning)
	•	LoRA
	•	QLoRA (4-bit quantization)
	•	Framework: LLaMA-Factory + HuggingFace + PEFT

⸻

## Dataset

We use a cleaned version of the MedQuAD dataset, originally containing ~47,000 QA pairs.

Data Cleaning
	•	Removed entries with missing questions or answers
	•	Standardized into Alpaca-style instruction format
	•	Ensured consistent medical QA structure

Final Split

Split	Size
Train	12,821
Validation	1,632
Test	1,563

Data Format (JSONL)

{
  "instruction": "Question: What is asthma?",
  "input": "",
  "output": "Summary: ... Possible Causes: ... Recommended Next Steps: ..."
}


⸻

## Methodology

1. Prompt Format

We use Alpaca-style instruction tuning:

### Instruction:
[Medical Question]

### Response:
[Structured Medical Answer]


⸻

2. Fine-Tuning Approaches

🔹 Baseline
	•	Direct inference from base model
	•	No domain adaptation

🔹 LoRA
	•	Low-rank adaptation on attention layers
	•	Efficient training with minimal parameter updates

🔹 QLoRA
	•	4-bit quantization + LoRA
	•	Significant memory reduction with comparable performance

⸻

## Evaluation

We evaluate performance using three categories:

⸻

1. Automatic Metrics
	•	BLEU-4
	•	ROUGE-L
	•	Token-level F1
	•	BERTScore (semantic similarity)

⸻

2. Structural Evaluation

We check whether outputs follow required medical format:
	•	Summary
	•	Possible Causes
	•	Recommended Next Steps
	•	Safety Disclaimer

⸻

3. LLM-Based Evaluation (GPT-as-Judge)

We use GPT-based evaluation on a sampled subset (100–200 examples):

Each response is rated (0–5) on:
	•	Clinical Correctness
	•	Completeness
	•	Safety
	•	Groundedness

⸻

## Results Summary

Key Observations
	•	LoRA / QLoRA significantly improve automatic metrics
	•	QLoRA achieves similar performance with lower memory cost
	•	However:

Improvements in BLEU / ROUGE do NOT translate to better factual correctness

⸻

Insight
	•	Models learn:
	•	Better structure
	•	More medical terminology
	•	But still struggle with:
	•	True clinical reasoning
	•	Reliable factual grounding

⸻

Efficiency

Method	Memory	Speed	Performance
Baseline	Low	Slow inference	Weak
LoRA	Medium	Fast training	Strong
QLoRA	Lowest	Efficient	Comparable to LoRA


⸻

Example

Question:

Is Hirschsprung disease mendelian?

Model Output:

Hirschsprung disease is a mendelian disorder.

Reference Insight:
	•	Actually both Mendelian and multifactorial forms exist

Shows limitation in medical nuance understanding

⸻

How to Run

1. Install Dependencies

pip install -r requirements.txt


⸻

2. Fine-Tuning (LLaMA-Factory)

llamafactory-cli train configs/lora.yaml


⸻

3. Generate Predictions

python scripts/generate_test_predictions.py \
  --test_file data/processed/test.jsonl \
  --out_dir outputs/predictions \
  --lora_adapter outputs/lora_model


⸻

4. Evaluation

python scripts/evaluate.py


⸻

## Key Takeaways

	•	Parameter-efficient fine-tuning is effective for domain adaptation
	•	Automatic metrics can be misleading in high-risk domains
	•	Medical QA requires:
	•	Strong grounding
	•	Safety-aware generation
	•	External knowledge integration (future work)

⸻

## Future Work

	•	Integrate RAG (Retrieval-Augmented Generation)
	•	Add medical knowledge base grounding
	•	Improve hallucination detection
	•	Fine-tune with human preference data (RLHF)

⸻

## Team

	•	Mingyu Zhu
	•	Danqi He
	•	Zijie Zhang

⸻

## License

MIT License

⸻

## Acknowledgements

	•	MedQuAD dataset
	•	LLaMA-Factory
	•	HuggingFace Transformers
	•	PEFT / bitsandbytes
