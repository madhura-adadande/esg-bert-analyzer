# 🏦 ESG-BERT Analyzer

An end-to-end pipeline that classifies corporate disclosure text into
**Environmental**, **Social**, **Governance**, or **None (financial)**
categories, built around a FinBERT-family financial LLM and served through a
Gradio web app. Inspired by
[sahilk710/esg-bert-analyzer](https://github.com/sahilk710/esg-bert-analyzer).

## What's included

* **`app.py`** — a Gradio web app for live ESG classification (the running
  demo; see *Run it* below).
* **`src/esg_analyzer/classifier.py`** — an `ESGClassifier` wrapper around the
  pretrained [`yiyanghkust/finbert-esg`](https://huggingface.co/yiyanghkust/finbert-esg)
  model, so you get working ESG predictions immediately, with no training
  required.
* **`src/esg_analyzer/train_lora.py`** — a **LoRA (Low-Rank Adaptation)**
  fine-tuning script (via 🤗 `peft`) that trains <2% of the model's
  parameters on labeled ESG sentences, then saves an adapter that
  `classifier.py` automatically picks up and merges at inference time.
* **`src/esg_analyzer/data.py`** — a small hand-labeled sample dataset used
  by the fine-tuning demo. Swap it for a full dataset (e.g. a HuggingFace
  ESG dataset) for a production run.
* **`tests/`** — unit tests for the sample dataset and label mappings.

## Tech stack

* Python 3.10+
* `transformers`, `peft`, `datasets`, `torch`, `scikit-learn`, `pandas`
* `gradio` for the web interface

## Project structure

```
├── app.py                        # Gradio web app (entry point)
├── requirements.txt
├── src/
│   └── esg_analyzer/
│       ├── classifier.py         # Inference wrapper (pretrained or LoRA-adapted)
│       ├── data.py               # Sample labeled ESG sentences
│       └── train_lora.py         # LoRA fine-tuning script
└── tests/
    └── test_data.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the web app

```bash
python app.py
```

This starts a local Gradio server (by default at `http://127.0.0.1:7891`)
where you can type or pick an example sentence and see the ESG classification
scores. The first run downloads the `yiyanghkust/finbert-esg` weights from
the Hugging Face Hub (~400 MB), so it needs internet access.

## Fine-tune with LoRA (optional)

```bash
python -m src.esg_analyzer.train_lora --epochs 3 --output checkpoints/esg_lora_adapter
```

This fine-tunes the base model on the bundled sample dataset with a LoRA
adapter and saves it to `checkpoints/esg_lora_adapter/`. The next time you
run `app.py` or instantiate `ESGClassifier()`, the adapter is detected
automatically and merged into the model before inference.

## Run the tests

```bash
pip install pytest
pytest
```

## Notes

* The original project fine-tuned `ProsusAI/finbert` from scratch on the
  FinanceMTEB benchmark, reaching 90.3% accuracy via hyperparameter search.
  This version starts from an already ESG-specialized checkpoint
  (`yiyanghkust/finbert-esg`) so the web app is useful immediately, and
  demonstrates the same LoRA fine-tuning workflow on a small sample dataset
  for further specialization.
* No GPU is required; both inference and the LoRA demo run on CPU (Apple
  Metal/MPS and CUDA are used automatically when available).
