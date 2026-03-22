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


def classify(
    text: str,
    model: dict,
    client,
    all_category_labels: list,
    all_country_labels: list,
    food_model=None,
) -> tuple:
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
        return (
            category_score_results,
            country_score,
            best_average_category_score,
            best_threshold,
        )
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


def plot_bar_chart(
    ax, data, labels, title, xlabel, ylabel, colors, bar_width, best_model=None
):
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
                    ha="center",
                    va="bottom",
                    color="orange",
                    fontsize=10,
                )
        if model == "Random":
            for bar in bars:
                height = bar.get_height()
                ax.annotate(
                    f"{int(100 * height)}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    color="red",
                    fontsize=10,
                )

    for idx, score in enumerate(random_scores):
        ax.hlines(
            y=score,
            xmin=index[idx] - group_width / 2 + bar_width,
            xmax=index[idx] + group_width / 2 + bar_width,
            color="red",
            linestyle=":",
            linewidth=0.8,
            zorder=3,
        )
    for idx, score in enumerate(best_model_scores):
        ax.hlines(
            y=score,
            xmin=index[idx] - group_width / 2 + bar_width,
            xmax=index[idx] + group_width / 2 + bar_width,
            color="orange",
            linestyle=":",
            linewidth=0.8,
            zorder=3,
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
        axes[0],
        categories_score,
        list(model_results[models[0]]["category_scores"].keys()),
        "Category Scores",
        "Category",
        "Score",
        colors,
        0.14,
        best_model,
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
        axes[1],
        combined_metrics,
        ["Average Category Scores", "Country Scores"],
        "Average Category and Country Scores",
        "Metric",
        "Score",
        colors,
        0.14,
        best_model,
    )
    plt.show()
