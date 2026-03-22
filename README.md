# Product Classification with Mistral Classifier Factory

Classify food products into categories and countries using Mistral's Classifier Factory.

Based on the [Mistral cookbook](https://github.com/mistralai/cookbook).

## Setup

```bash
uv sync
cp .env.example .env.local
# Edit .env.local with your Mistral API key
```

## Notebooks

Run in order:

1. `notebooks/01_data_preparation.ipynb` - Download and convert the dataset to JSONL
2. `notebooks/02_training.ipynb` - Upload data and fine-tune a classifier
3. `notebooks/03_evaluation.ipynb` - Benchmark the classifier against LLMs
