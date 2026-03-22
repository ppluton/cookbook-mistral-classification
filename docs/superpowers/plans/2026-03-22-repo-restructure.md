# Repo Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the Mistral classification cookbook repo into 3 notebooks + utils module with updated SDK, model IDs, and proper dependency management.

**Architecture:** Split monolithic notebook into 3 sequential notebooks (data prep, training, evaluation) sharing state via JSONL files. Extract reusable functions into `src/utils.py`. All globals become parameters.

**Tech Stack:** Python 3.12+, mistralai SDK, datasets, pandas, matplotlib, numpy, pydantic, python-dotenv, uv

**Spec:** `docs/superpowers/specs/2026-03-22-repo-restructure-design.md`

---

### Task 1: Config files and repo scaffolding

**Files:**
- Modify: `pyproject.toml`
- Modify: `.gitignore`
- Create: `.env.example`
- Create: `README.md`
- Delete: `main.py`

- [ ] **Step 1: Update pyproject.toml with all dependencies**

```toml
[project]
name = "classification"
version = "0.1.0"
description = "Product classification with Mistral Classifier Factory"
readme = "README.md"
requires-python = ">=3.12"
dependencies = [
    "mistralai>=2.1.0",
    "datasets",
    "numpy",
    "pandas",
    "matplotlib",
    "tqdm",
    "pydantic",
    "python-dotenv",
    "ipykernel",
]
```

- [ ] **Step 2: Update .gitignore**

Add to existing `.gitignore`:
```
*.jsonl
.env
.env.local
```

- [ ] **Step 3: Create .env.example**

```
MISTRAL_API_KEY=your_api_key_here
```

- [ ] **Step 4: Create README.md**

```markdown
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

1. `notebooks/01_data_preparation.ipynb` — Download and convert the dataset to JSONL
2. `notebooks/02_training.ipynb` — Upload data and fine-tune a classifier
3. `notebooks/03_evaluation.ipynb` — Benchmark the classifier against LLMs
```

- [ ] **Step 5: Delete main.py**

Remove the placeholder file.

- [ ] **Step 6: Create directories**

```bash
mkdir -p notebooks src
```

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml .gitignore .env.example README.md notebooks/ src/
git rm main.py
git commit -m "chore: scaffold repo structure with deps and config"
```

---

### Task 2: Create src/utils.py

**Files:**
- Create: `src/__init__.py`
- Create: `src/utils.py`

All functions extracted from the original notebook. All global dependencies become parameters.

- [ ] **Step 1: Create src/__init__.py**

Empty file.

- [ ] **Step 2: Create src/utils.py**

```python
import json
import random

import numpy as np
from tqdm import tqdm


def dataset_to_jsonl(dataset, split: str) -> tuple[list[dict], list[str], list[str]]:
    jsonl_data = []
    all_category_labels = set()
    all_countries = set()

    for example in dataset[split]:
        all_category_labels.update(example["category_labels"].keys())
        all_countries.add(example["country_label"])

    all_category_labels = sorted(all_category_labels)
    all_countries = sorted(all_countries)

    for example in tqdm(dataset[split]):
        labels = {
            "food": [
                tag
                for tag in all_category_labels
                if example["category_labels"][tag] == "true"
            ]
        }
        labels["country_label"] = example["country_label"]
        jsonl_data.append({"text": example["name"], "labels": labels})

    return jsonl_data, all_category_labels, all_countries


def classify(text: str, model: dict, client, all_category_labels: list, all_country_labels: list, food_model=None) -> tuple:
    try:
        if model["type"] == "random":
            predicted_categories = random.sample(
                list(all_category_labels), random.randint(0, len(all_category_labels))
            )
            predicted_country = random.choice(list(all_country_labels))
            return predicted_categories, predicted_country
        elif model["type"] == "classifier":
            classifier_response = client.classifiers.classify(
                model=model["model_id"],
                inputs=[text],
            )
            results = classifier_response.results[0]
            labels_with_scores = {
                label: results["food"].scores[label]
                for label in results["food"].scores.keys()
            }
            country_scores = results["country_label"].scores
            country_with_highest_score = max(country_scores, key=country_scores.get)
            return labels_with_scores, country_with_highest_score
        else:
            chat_response = client.chat.parse(
                model=model["model_id"],
                messages=[
                    {
                        "role": "user",
                        "content": f"Classify the following food product, you need to classify the country of the dish and the food categories it belongs to.\n\nProduct Name: {text}",
                    },
                ],
                response_format=food_model,
                max_tokens=512,
                temperature=0,
            )
            return [
                c.value for c in chat_response.choices[0].message.parsed.categories
            ], chat_response.choices[0].message.parsed.country.value
    except Exception:
        return {}, None


def calculate_score(actual: list, predicted: list) -> float:
    correct = 0
    total = 0
    for actual_labels, predicted_labels in zip(actual, predicted):
        if actual_labels or predicted_labels:
            total += 1
            if actual_labels and predicted_labels:
                correct += 1
    return correct / total if total > 0 else 0


def calculate_country_score(actual: list, predicted: list) -> float:
    correct = sum(a == p for a, p in zip(actual, predicted))
    total = len(actual)
    return correct / total if total > 0 else 0


def evaluate_classifier(
    dataset: list,
    model: dict,
    client,
    all_category_labels: list,
    all_country_labels: list,
    n_samples: int,
    food_model=None,
) -> tuple[dict, float, float, float | None]:
    category_scores = {
        label: {"actual": [], "predicted": []} for label in all_category_labels
    }
    all_actual_countries = []
    all_predicted_countries = []
    raw_scores = []

    for entry in tqdm(dataset[:n_samples]):
        text = entry["text"]
        actual_categories = [cat for cat in entry["labels"]["food"]]
        actual_country = entry["labels"]["country_label"]

        predicted_categories, predicted_country = classify(
            text, model, client, all_category_labels, all_country_labels, food_model
        )

        if model["type"] == "classifier":
            raw_scores.append((predicted_categories, predicted_country))

        all_actual_countries.append(actual_country)
        all_predicted_countries.append(predicted_country)

        for label in all_category_labels:
            actual_label = [label] if label in actual_categories else []
            predicted_label = [label] if label in predicted_categories else []
            category_scores[label]["actual"].append(actual_label)
            category_scores[label]["predicted"].append(predicted_label)

    if model["type"] == "classifier":
        best_threshold = None
        best_average_category_score = 0

        for threshold in model["thresholds"]:
            actual_labels_per_category = {
                label: data["actual"] for label, data in category_scores.items()
            }
            predicted_labels_per_category = {label: [] for label in all_category_labels}

            for raw_score in raw_scores:
                predicted_categories, _ = raw_score
                predicted_labels = [
                    label
                    for label, score in predicted_categories.items()
                    if score > threshold
                ]
                for label in all_category_labels:
                    predicted_labels_per_category[label].append(
                        [label] if label in predicted_labels else []
                    )

            category_score_results = {
                label: calculate_score(
                    actual_labels_per_category[label],
                    predicted_labels_per_category[label],
                )
                for label in all_category_labels
            }
            average_category_score = np.mean(list(category_score_results.values()))

            if average_category_score > best_average_category_score:
                best_average_category_score = average_category_score
                best_threshold = threshold

        predicted_labels_per_category = {label: [] for label in all_category_labels}
        for raw_score in raw_scores:
            predicted_categories, _ = raw_score
            predicted_labels = [
                label
                for label, score in predicted_categories.items()
                if score > best_threshold
            ]
            for label in all_category_labels:
                predicted_labels_per_category[label].append(
                    [label] if label in predicted_labels else []
                )

        actual_labels_per_category = {
            label: data["actual"] for label, data in category_scores.items()
        }
        category_score_results = {
            label: calculate_score(
                actual_labels_per_category[label], predicted_labels_per_category[label]
            )
            for label in all_category_labels
        }
        country_score = calculate_country_score(
            all_actual_countries, all_predicted_countries
        )
        return category_score_results, country_score, best_average_category_score, best_threshold
    else:
        actual_labels_per_category = {
            label: data["actual"] for label, data in category_scores.items()
        }
        predicted_labels_per_category = {
            label: data["predicted"] for label, data in category_scores.items()
        }
        category_score_results = {
            label: calculate_score(
                actual_labels_per_category[label], predicted_labels_per_category[label]
            )
            for label in all_category_labels
        }
        country_score = calculate_country_score(
            all_actual_countries, all_predicted_countries
        )
        average_category_score = np.mean(list(category_score_results.values()))
        return category_score_results, country_score, average_category_score, None


def plot_bar_chart(ax, data, labels, title, xlabel, ylabel, colors, bar_width, best_model=None):
    index = np.arange(len(labels))
    group_spacing = 0.4
    group_width = bar_width * len(data)
    random_scores = data.get("Random", [0] * len(labels))
    best_model_scores = (
        data.get(best_model, [0] * len(labels)) if best_model else [0] * len(labels)
    )

    for i, (model, metrics) in enumerate(data.items()):
        positions = index + i * bar_width - group_width / 2 + group_spacing / 2
        color = "red" if model == "Random" else colors[i]
        bars = ax.bar(
            positions, metrics, width=bar_width, label=model, color=color, zorder=2
        )
        if model == best_model:
            for bar in bars:
                bar.set_hatch("//")
                bar.set_edgecolor("#FF8C00")
                height = bar.get_height()
                ax.annotate(
                    f"{int(100 * height)}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center", va="bottom", color="orange", fontsize=10,
                )
        if model == "Random":
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{int(100 * height)}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center", va="bottom", color="red", fontsize=10,
                )

    for idx, score in enumerate(random_scores):
        ax.hlines(
            y=score,
            xmin=index[idx] - group_width / 2 + bar_width,
            xmax=index[idx] + group_width / 2 + bar_width,
            color="red", linestyle=":", linewidth=0.8, zorder=3,
        )
    for idx, score in enumerate(best_model_scores):
        ax.hlines(
            y=score,
            xmin=index[idx] - group_width / 2 + bar_width,
            xmax=index[idx] + group_width / 2 + bar_width,
            color="orange", linestyle=":", linewidth=0.8, zorder=3,
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(index + group_spacing / 2)
    ax.set_xticklabels(labels, rotation=0, ha="center", fontsize=6)
    ax.set_ylim(0, 1.19)
    ax.legend(title="Model", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, zorder=1)


def plot_score_metrics(model_results: dict, n_samples: int):
    from matplotlib import cm
    import matplotlib.pyplot as plt

    best_model = max(
        model_results.keys(),
        key=lambda m: model_results[m]["average_category_score"],
        default=None,
    )

    models = list(model_results.keys())
    colors = cm.YlOrBr(np.linspace(0.4, 0.6, len(models)))

    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(24, 16))
    fig.suptitle(f"Scores (n_samples = {n_samples})")

    categories_score = {
        model: [
            model_results[model]["category_scores"][cat]
            for cat in model_results[model]["category_scores"]
        ]
        for model in models
    }
    plot_bar_chart(
        axes[0], categories_score,
        list(model_results[models[0]]["category_scores"].keys()),
        "Category Scores", "Category", "Score", colors, 0.14, best_model,
    )

    average_category_score = {
        model: [model_results[model]["average_category_score"]] for model in models
    }
    countries_score = {
        model: [model_results[model]["country_score"]] for model in models
    }
    combined_metrics = {
        model: average_category_score[model] + countries_score[model]
        for model in models
    }
    plot_bar_chart(
        axes[1], combined_metrics,
        ["Average Category Scores", "Country Scores"],
        "Average Category and Country Scores", "Metric", "Score",
        colors, 0.14, best_model,
    )
    plt.show()
```

- [ ] **Step 3: Commit**

```bash
git add src/
git commit -m "feat: extract shared utils from notebook"
```

---

### Task 3: Create 01_data_preparation.ipynb

**Files:**
- Create: `notebooks/01_data_preparation.ipynb`

Cells:

1. **(markdown)** Title + intro (adapted from cell 0, scoped to data prep)
2. **(markdown)** "### Data Preparation"
3. **(code)** Load dataset
```python
from datasets import load_dataset

dataset = load_dataset("pandora-s/openfood-classification")
dataset
```
4. **(markdown)** "Explore the test set:"
5. **(code)** Explore
```python
df = dataset["test"].to_pandas()
df
```
6. **(markdown)** JSONL format explanation (from cell 6)
7. **(code)** Convert and save
```python
import sys
sys.path.insert(0, "..")

from src.utils import dataset_to_jsonl
import json

train_jsonl, _, _ = dataset_to_jsonl(dataset, "train")
validation_jsonl, _, _ = dataset_to_jsonl(dataset, "validation")
test_jsonl, all_category_labels, all_country_labels = dataset_to_jsonl(dataset, "test")

for split, data in zip(
    ["train", "validation", "test"], [train_jsonl, validation_jsonl, test_jsonl]
):
    with open(f"{split}_openfood_classification.jsonl", "w") as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")

print("JSONL files saved.")
print(f"Categories: {all_category_labels}")
print(f"Countries: {all_country_labels}")
```

- [ ] **Step 1: Create the notebook with all cells above**
- [ ] **Step 2: Commit**

```bash
git add notebooks/01_data_preparation.ipynb
git commit -m "feat: add data preparation notebook"
```

---

### Task 4: Create 02_training.ipynb

**Files:**
- Create: `notebooks/02_training.ipynb`

Cells:

1. **(markdown)** "# Training\n\nUpload data and fine-tune a classifier with Mistral Classifier Factory."
2. **(code)** Setup client
```python
import os
import json
from dotenv import load_dotenv
from mistralai import Mistral

load_dotenv("../.env.local")

client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
```
3. **(markdown)** "Upload training and validation files:"
4. **(code)** Upload files
```python
training_data = client.files.upload(
    file={
        "file_name": "train_openfood_classification.jsonl",
        "content": open("train_openfood_classification.jsonl", "rb"),
    }
)

validation_data = client.files.upload(
    file={
        "file_name": "validation_openfood_classification.jsonl",
        "content": open("validation_openfood_classification.jsonl", "rb"),
    }
)
```
5. **(markdown)** "Create the fine-tuning job:"
6. **(code)** Create job
```python
created_job = client.fine_tuning.jobs.create(
    model="ministral-3b-latest",
    job_type="classifier",
    training_files=[{"file_id": training_data.id, "weight": 1}],
    validation_files=[validation_data.id],
    hyperparameters={"training_steps": 250, "learning_rate": 0.00007},
    auto_start=False,
)
print(json.dumps(created_job.model_dump(), indent=4))
```
7. **(markdown)** "Wait for validation, then start:"
8. **(code)** Validate and start
```python
import time
from IPython.display import clear_output

retrieved_job = client.fine_tuning.jobs.get(job_id=created_job.id)

while retrieved_job.status not in ["VALIDATED"]:
    retrieved_job = client.fine_tuning.jobs.get(job_id=created_job.id)
    clear_output(wait=True)
    print(json.dumps(retrieved_job.model_dump(), indent=4))
    time.sleep(1)

client.fine_tuning.jobs.start(job_id=created_job.id)
retrieved_job = client.fine_tuning.jobs.get(job_id=created_job.id)
print(json.dumps(retrieved_job.model_dump(), indent=4))
```
9. **(markdown)** "Monitor training loss:"
10. **(code)** Loss plot (cell 20 code, identical — uses `retrieved_job` and `created_job` from cells above)
```python
import pandas as pd
import matplotlib.pyplot as plt

train_metrics_df = pd.DataFrame(columns=["Step Number", "Train Loss"])
valid_metrics_df = pd.DataFrame(columns=["Step Number", "Valid Loss"])

total_training_steps = retrieved_job.hyperparameters.training_steps

while retrieved_job.status in ["QUEUED", "RUNNING"]:
    retrieved_job = client.fine_tuning.jobs.get(job_id=created_job.id)

    if retrieved_job.status == "QUEUED":
        time.sleep(5)
        continue

    clear_output(wait=True)
    print(retrieved_job.status)

    for checkpoint in retrieved_job.checkpoints[::-1]:
        metrics = checkpoint.metrics
        step_number = checkpoint.step_number

        if step_number not in train_metrics_df["Step Number"].values:
            train_row = {"Step Number": step_number, "Train Loss": metrics.train_loss}
            train_metrics_df = pd.concat(
                [train_metrics_df, pd.DataFrame([train_row])], ignore_index=True
            )
            if metrics.valid_loss != 0:
                valid_row = {"Step Number": step_number, "Valid Loss": metrics.valid_loss}
                valid_metrics_df = pd.concat(
                    [valid_metrics_df, pd.DataFrame([valid_row])], ignore_index=True
                )

    if len(retrieved_job.checkpoints) > 0:
        train_metrics_df = train_metrics_df.sort_values(by="Step Number")
        valid_metrics_df = valid_metrics_df.sort_values(by="Step Number")

        plt.figure(figsize=(10, 6))
        plt.plot(train_metrics_df["Step Number"], train_metrics_df["Train Loss"], label="Train Loss", linestyle="-")
        plt.scatter(train_metrics_df.iloc[[0, -1]]["Step Number"], train_metrics_df.iloc[[0, -1]]["Train Loss"], color="blue", zorder=5)

        if not valid_metrics_df.empty:
            plt.plot(valid_metrics_df["Step Number"], valid_metrics_df["Valid Loss"], label="Valid Loss", linestyle="--")
            plt.scatter(valid_metrics_df.iloc[[0, -1]]["Step Number"], valid_metrics_df.iloc[[0, -1]]["Valid Loss"], color="orange", zorder=5)

        plt.xlabel("Step Number")
        plt.ylabel("Loss")
        plt.title("Train Loss and Valid Loss")
        plt.legend()
        plt.grid(True)
        plt.show()

    time.sleep(1)
```
11. **(markdown)** "Training complete. Note your fine-tuned model ID:"
12. **(code)** Print model ID
```python
retrieved_job = client.fine_tuning.jobs.get(job_id=created_job.id)
print(f"Fine-tuned model: {retrieved_job.fine_tuned_model}")
```

- [ ] **Step 1: Create the notebook with all cells above**
- [ ] **Step 2: Commit**

```bash
git add notebooks/02_training.ipynb
git commit -m "feat: add training notebook"
```

---

### Task 5: Create 03_evaluation.ipynb

**Files:**
- Create: `notebooks/03_evaluation.ipynb`

Cells:

1. **(markdown)** "# Evaluation\n\nBenchmark the fine-tuned classifier against LLMs on the test set."
2. **(code)** Setup
```python
import os
import sys
import json
from dotenv import load_dotenv
from mistralai import Mistral

sys.path.insert(0, "..")
from src.utils import classify, evaluate_classifier, plot_score_metrics

load_dotenv("../.env.local")
client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
```
3. **(markdown)** "## Config\n\nSet your fine-tuned model ID below:"
4. **(code)** Config cell
```python
FINE_TUNED_MODEL_ID = "ft:classifier:ministral-3b-latest:XXXXXXXX:XXXXXXXX:XXXXXXXX"  # Replace with your model ID
N_SAMPLES = 300
```
5. **(markdown)** "## Load test data and labels"
6. **(code)** Load test data
```python
from enum import Enum
from typing import List
from pydantic import BaseModel

file_path = "test_openfood_classification.jsonl"
test_dataset = []
with open(file_path, "r") as file:
    for line in file:
        test_dataset.append(json.loads(line))

all_category_labels = sorted({
    cat for entry in test_dataset for cat in entry["labels"]["food"]
})
all_country_labels = sorted({
    entry["labels"]["country_label"] for entry in test_dataset
})

Category = Enum(
    "Category",
    {category.replace("-", "_"): category for category in all_category_labels},
)
Country = Enum(
    "Country",
    {country.replace("-", "_"): country for country in all_country_labels},
)

class Food(BaseModel):
    categories: List[Category]
    country: Country

print(f"Loaded {len(test_dataset)} samples")
print(f"Categories: {len(all_category_labels)}, Countries: {len(all_country_labels)}")
```
7. **(markdown)** "## Quick inference test"
8. **(code)** Single inference
```python
classifier_response = client.classifiers.classify(
    model=FINE_TUNED_MODEL_ID,
    inputs=[test_dataset[0]["text"]],
)
print("Text:", test_dataset[0]["text"])
print("Response:", json.dumps(classifier_response.model_dump(), indent=4))
```
9. **(markdown)** "## Full benchmark\n\nCompare the classifier against random baseline and instruction-following LLMs."
10. **(code)** Run evaluation
```python
models = [
    {"type": "random", "model_name": "Random"},
    {
        "type": "classifier",
        "model_name": "Finetuned Classifier 3B",
        "model_id": FINE_TUNED_MODEL_ID,
        "thresholds": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9],
    },
    {"type": "instruction", "model_name": "Ministral 3B", "model_id": "ministral-3b-latest"},
    {"type": "instruction", "model_name": "Ministral 8B", "model_id": "ministral-8b-latest"},
    {"type": "instruction", "model_name": "Ministral 14B", "model_id": "ministral-3-14b-25-12"},
    {"type": "instruction", "model_name": "Mistral Small", "model_id": "mistral-small-latest"},
    {"type": "instruction", "model_name": "Mistral Large", "model_id": "mistral-large-latest"},
]

model_results = {}

for model in models:
    print(f"\nRunning {model['model_name']}...")
    category_scores, country_score, average_category_score, best_threshold = (
        evaluate_classifier(
            test_dataset, model, client,
            all_category_labels, all_country_labels, N_SAMPLES, Food,
        )
    )

    result = {
        "category_scores": category_scores,
        "average_category_score": average_category_score,
        "country_score": country_score,
    }

    model_name = model["model_name"]
    if model["type"] == "classifier":
        model_name = f"{model['model_name']} Threshold: {best_threshold}"

    model_results[model_name] = result

    print(f"Average Category Score: {average_category_score:.3f}")
    print(f"Country Score: {country_score:.3f}")
    if best_threshold is not None:
        print(f"Best Threshold: {best_threshold}")
```
11. **(markdown)** "## Results"
12. **(code)** Plot
```python
plot_score_metrics(model_results, N_SAMPLES)
```
13. **(markdown)** Conclusion (from cell 28)

- [ ] **Step 1: Create the notebook with all cells above**
- [ ] **Step 2: Commit**

```bash
git add notebooks/03_evaluation.ipynb
git commit -m "feat: add evaluation notebook"
```

---

### Task 6: Remove original notebook and final cleanup

**Files:**
- Delete: `product_classification.ipynb`

- [ ] **Step 1: Remove original notebook**

```bash
git rm product_classification.ipynb
```

- [ ] **Step 2: Run uv sync to verify deps resolve**

```bash
uv sync
```

- [ ] **Step 3: Verify all notebooks can be loaded (syntax check)**

```bash
uv run python -c "import json; [json.load(open(f'notebooks/{n}')) for n in ['01_data_preparation.ipynb', '02_training.ipynb', '03_evaluation.ipynb']]; print('All notebooks valid JSON')"
```

- [ ] **Step 4: Verify utils module imports**

```bash
uv run python -c "from src.utils import dataset_to_jsonl, classify, evaluate_classifier, plot_score_metrics; print('All imports OK')"
```

- [ ] **Step 5: Final commit**

```bash
git add -A
git commit -m "chore: remove original notebook, verify structure"
```
