import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from baselines import fit_baselines
from finetune import LABELS, fit_distilbert, make_loader
from prepare import sample_training, split_tickets
from share import copy_model_card

ROOT = Path(__file__).resolve().parent
TRAINING_SIZE = 300
SEED = 1
EPOCHS = 3
LEARNING_RATE = 0.00002
MODEL_NAME = "DistilBERT full"


def load_own_messages():
    messages = pd.read_csv(ROOT / "data" / "own_messages.csv")
    if list(messages.columns) != ["text", "label"]:
        raise ValueError("Expected CSV columns: text,label")

    if Counter(messages["label"]) != {label: 10 for label in LABELS}:
        raise ValueError("Expected exactly 10 messages per queue.")

    text = messages["text"].fillna("").str.strip()
    if text.eq("").any() or text.str.casefold().duplicated().any():
        raise ValueError("All 40 messages must be nonempty and distinct.")

    return messages.assign(text=text)


def predict_distilbert(model, tokenizer, rows):
    predictions = []
    model.eval()
    with torch.inference_mode():
        for batch in make_loader(rows, tokenizer):
            batch.pop("labels")
            indices = model(**batch).logits.argmax(dim=1).tolist()
            predictions.extend(LABELS[index] for index in indices)
    return predictions


def score(actual, predicted):
    return {
        "accuracy": accuracy_score(actual, predicted),
        "macro_f1": f1_score(
            actual, predicted, labels=LABELS, average="macro", zero_division=0
        ),
    }


def main():
    own_messages = load_own_messages()
    train, validation, test = split_tickets()
    sample = sample_training(train, n=TRAINING_SIZE, seed=SEED)

    baselines = fit_baselines(sample)
    model, tokenizer, history = fit_distilbert(
        sample,
        validation,
        head_only=False,
        seed=SEED,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
    )

    results = {
        "settings": {
            "selected_method": MODEL_NAME,
            "training_size": TRAINING_SIZE,
            "seed": SEED,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
        },
        "validation_history": history,
    }

    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)

    for dataset, rows in (("test", test), ("own_messages", own_messages)):
        predicted = {
            name: baseline.predict(rows["text"]) for name, baseline in baselines.items()
        }
        predicted[MODEL_NAME] = predict_distilbert(model, tokenizer, rows)
        results[dataset] = {
            name: score(rows["label"], labels) for name, labels in predicted.items()
        }

        if dataset == "test":
            fig, ax = plt.subplots(figsize=(7, 6))
            ConfusionMatrixDisplay.from_predictions(
                rows["label"],
                predicted[MODEL_NAME],
                labels=LABELS,
                xticks_rotation=25,
                cmap="Blues",
                ax=ax,
            )
            ax.set_title("Full DistilBERT on held-out test tickets")
            fig.tight_layout()
            fig.savefig(reports / "confusion_matrix.png", dpi=180)
            plt.close(fig)

    model.save_pretrained(ROOT / "model")
    tokenizer.save_pretrained(ROOT / "model")
    copy_model_card(ROOT / "model")
    (reports / "final.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )

    for dataset in ("test", "own_messages"):
        print(f"\n{dataset}:")
        for name, metrics in results[dataset].items():
            print(
                f"{name}: accuracy {metrics['accuracy']:.2%}, "
                f"macro F1 {metrics['macro_f1']:.4f}"
            )
    print("\nSaved reports/final.json, reports/confusion_matrix.png, and model/")


if __name__ == "__main__":
    main()
