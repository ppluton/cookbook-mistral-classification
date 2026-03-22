# Restructuration du repo classification

## Contexte

Fork perso du cookbook Mistral pour expérimentation. Le notebook `product_classification.ipynb` est outdated (modèles, imports, clé API hardcodée, pas de deps). L'utilisateur veut une restructuration complète avec notebooks séparés, module utilitaire, et un repo prêt à re-exécuter.

## Structure cible

```
classification/
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_training.ipynb
│   └── 03_evaluation.ipynb
├── src/
│   └── utils.py
├── pyproject.toml
├── .gitignore
├── .env.example
└── README.md
```

Note : `.env.local` est créé par l'utilisateur via `cp .env.example .env.local` et est gitignored.

## Découpage des notebooks

### 01_data_preparation.ipynb (cellules 0-7)

- Introduction markdown
- Chargement du dataset HF `pandora-s/openfood-classification`
- Exploration via pandas
- Conversion vers JSONL via `dataset_to_jsonl()` importée depuis `src/utils.py`
- Pas de `pip install` inline — les deps sont gérées via `pyproject.toml` + `uv sync`

### 02_training.ipynb (cellules 8-20)

- Import de `mistralai`
- Chargement de la clé API via `dotenv` + `os.environ["MISTRAL_API_KEY"]`
- Upload des fichiers d'entraînement et validation
- Création du job de fine-tuning avec `ministral-3b-latest` (alias requis par Classifier Factory)
- Monitoring du job et plot de la loss
- Note : l'intégration W&B du notebook original est supprimée (simplification)

### 03_evaluation.ipynb (cellules 21-28)

- Chargement du modèle fine-tuné (l'utilisateur doit renseigner son model ID)
- Test d'inférence sur un sample
- Définition du schema Pydantic (Enums `Category`, `Country` construits dynamiquement depuis les labels)
- Benchmark comparatif : Random, Classifier FT, Ministral 3B, 8B, 14B (nouveau), Small 24B, Large 123B
- Fonctions d'évaluation et de visualisation importées depuis `src/utils.py`

## État partagé entre notebooks

Les notebooks sont indépendants. Le chaînage se fait via les fichiers JSONL générés :
- Notebook 01 produit `train_openfood_classification.jsonl`, `eval_openfood_classification.jsonl`, `test_openfood_classification.jsonl`
- Notebook 02 lit les fichiers train/eval, produit un model ID fine-tuné (affiché dans l'output)
- Notebook 03 lit le fichier test et le model ID (saisi par l'utilisateur dans une cellule de config)

Les labels (`all_category_labels`, `all_country_labels`) sont recalculés dans chaque notebook qui en a besoin à partir des fichiers JSONL.

## Module src/utils.py

Fonctions extraites des cellules du notebook. Toutes les dépendances globales sont passées en paramètre.

### Data

- `dataset_to_jsonl(dataset, split: str) -> tuple[list[dict], list[str], list[str]]` — conversion dataset HF vers format JSONL classifier factory. Retourne (jsonl_data, all_category_labels, all_countries). Le dataset HF est passé en paramètre.

### Classification

- `classify(text: str, model: dict, client: Mistral) -> tuple` — classification via classifier API ou instruction prompting. `model` est un dict avec clés `type`, `model_id`, `thresholds`.

### Évaluation

- `calculate_score(predicted: list, actual: list) -> float` — score de matching catégories
- `calculate_country_score(predicted: str, actual: str) -> float` — score pays
- `evaluate_classifier(dataset, model: dict, client: Mistral, all_category_labels: list, all_country_labels: list, n_samples: int) -> tuple[dict, float, float, float | None]` — retourne (category_score_results, country_score, average_category_score, best_threshold)

### Visualisation

- `plot_bar_chart(ax, data, labels, title, xlabel, ylabel, colors, bar_width, best_model=None)` — bar chart comparatif
- `plot_score_metrics(model_results: dict, n_samples: int)` — visualisation globale des résultats

## Corrections

1. **Import** : `from mistralai import Mistral` (pattern simplifié)
2. **Clé API** : suppression du hardcode, utilisation de `python-dotenv` + `os.environ["MISTRAL_API_KEY"]`
3. **Modèles** :
   - Fine-tuning : `ministral-3b-latest` (alias requis par Classifier Factory)
   - Benchmark instruction : aliases `-latest` conservés (ils pointent vers les dernières versions)
   - Ajout de `ministral-8b-latest` remplacé par `ministral-3-14b-25-12` dans le benchmark (le 14B est nouveau dans la série Ministral 3)
4. **Outputs nettoyés** : tous les outputs supprimés
5. **W&B supprimé** : simplification, pas nécessaire pour un fork perso
6. **Deps** dans `pyproject.toml`

## Fichiers de config

### .env.example

```
MISTRAL_API_KEY=your_api_key_here
```

### .gitignore (ajouts)

```
*.jsonl
.env
.env.local
```

### pyproject.toml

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
]
```

### README.md

Contenu minimal :
- Description du projet (1-2 lignes)
- Instructions de setup (`uv sync`, `cp .env.example .env.local`, remplir la clé)
- Description des 3 notebooks et leur ordre d'exécution

## Suppressions

- `main.py` (placeholder vide)
- `product_classification.ipynb` (remplacé par les 3 notebooks)
