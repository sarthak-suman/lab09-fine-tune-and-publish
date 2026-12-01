from pathlib import Path

import pandas as pd

from baselines import fit_baselines
from finetune import fit_distilbert
from prepare import sample_training, split_tickets

SAMPLE_SIZES = (50, 100, 300)
SEEDS = (1, 2, 3)
EPOCHS = 3
DISTILBERT_SETTINGS = (
    ("DistilBERT head-only", True, 0.001),
    ("DistilBERT full", False, 0.00002),
)
RESULTS_PATH = Path(__file__).resolve().parent / "reports" / "results.csv"


def run_experiments():
    train, validation, _ = split_tickets()
    results = []
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    for size in SAMPLE_SIZES:
        for seed in SEEDS:
            print(f"\n=== {size} training tickets | Seed {seed} ===", flush=True)
            sample = sample_training(train, n=size, seed=seed)
            run_details = {"training_size": size, "seed": seed}

            for name, model in fit_baselines(sample).items():
                accuracy = model.score(validation["text"], validation["label"])
                results.append(
                    {
                        **run_details,
                        "method": name,
                        "learning_rate": None,
                        "epoch": None,
                        "training_loss": None,
                        "validation_accuracy": accuracy,
                    }
                )
                print(f"{name}: {accuracy:.1%}", flush=True)

            pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)

            for name, head_only, learning_rate in DISTILBERT_SETTINGS:
                model, tokenizer, history = fit_distilbert(
                    sample,
                    validation,
                    head_only=head_only,
                    seed=seed,
                    epochs=EPOCHS,
                    learning_rate=learning_rate,
                )
                for epoch_result in history:
                    results.append(
                        {
                            **run_details,
                            "method": name,
                            "learning_rate": learning_rate,
                            **epoch_result,
                        }
                    )
                pd.DataFrame(results).to_csv(RESULTS_PATH, index=False)
                del model, tokenizer

    print(f"\nSaved {len(results)} result rows to {RESULTS_PATH}")


if __name__ == "__main__":
    run_experiments()
