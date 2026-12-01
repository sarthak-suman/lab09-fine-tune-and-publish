# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: [Lakeshore Bike Share Ticket Sorter](https://huggingface.co/Sarthak-suman/lakeshore-bike-share-ticket-sorter)

Space: none, fallback used. Hugging Face required a paid plan to create a Gradio Space on my account.

Demo: [Watch the 73-second screen recording](reports/demo.mp4)

## What it does

The Gradio app classifies English bike-share support tickets into four queues: `billing`, `bike_fault`, `station`, and `account`. It displays a score for every queue.

## How to run it

From the project root in PowerShell, with the lab's Python 3.12 Conda environment active:

```powershell
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
$env:MODEL = "Sarthak-suman/lakeshore-bike-share-ticket-sorter"
python app.py
```

Open the local URL printed in the terminal. To reproduce the validation experiment and learning curve, run:

```powershell
python run_experiments.py
python evaluate.py
```

After preparing the 40 original messages, `python final_evaluation.py` regenerates the final metrics, confusion matrix, and local model.

## Data and split

The supplied generator creates 1,200 synthetic tickets. A fixed stratified split with seed 42 allocates 720 to training, 240 to validation, and 240 to testing. The validation experiment uses stratified samples of 50, 100, and 300 training tickets with seeds 1, 2, and 3.

## Methods

The experiment compares a majority-label baseline, TF-IDF with logistic regression, head-only DistilBERT, and full DistilBERT fine-tuning. At each size and seed, all four methods use the same training sample and validation rows.

The head-only learning rate was 0.001 and the full fine-tuning rate was 0.00002. Validation results supported choosing full fine-tuning at 300 tickets and three epochs. The final run used seed 1, with both baselines fitted on the same 300 tickets.

## Results

Validation accuracy across three seeds is shown as mean (minimum–maximum). The DistilBERT columns use epoch 3.

| Tickets | Majority label | TF-IDF | Head-only DistilBERT | Full DistilBERT |
|---|---:|---:|---:|---:|
| 50 | 28.75% (28.75–28.75%) | 67.22% (65.83–69.58%) | 53.19% (47.08–56.25%) | 64.72% (57.50–72.50%) |
| 100 | 28.75% (28.75–28.75%) | 80.00% (79.17–80.83%) | 63.06% (56.67–70.42%) | 79.58% (77.50–82.08%) |
| 300 | 28.75% (28.75–28.75%) | 86.25% (82.50–90.00%) | 79.44% (77.08–80.83%) | 91.39% (90.00–93.33%) |

| Method | Held-out test accuracy | Held-out test macro F1 |
|---|---:|---:|
| Majority label | 29.17% | 0.1129 |
| TF-IDF + logistic regression | 85.83% | 0.8540 |
| Full DistilBERT | 88.75% | 0.8856 |

[Validation runs](reports/results.csv) · [Learning curve](reports/learning_curve.png) · [Test confusion matrix](reports/confusion_matrix.png) · [Final metrics](reports/final.json)

## Own 40 messages

The [40-message evaluation set](data/own_messages.csv) contains 10 tickets per queue. These messages were held out from training and validation.

| Method | Accuracy | Macro F1 |
|---|---:|---:|
| Majority label | 25.00% | 0.1000 |
| TF-IDF + logistic regression | 65.00% | 0.6596 |
| Full DistilBERT | 95.00% | 0.9499 |

Full DistilBERT correctly classified 38 of the 40 tickets. Its accuracy on this set was 6.25 percentage points higher than on the 240-ticket held-out test set.

## Publishing

To reproduce the model upload after generating `model/`, sign in with `hf auth login` and run `python publish.py YOUR_USERNAME/YOUR_MODEL`.

The fine-tuned weights, tokenizer, and model card are in the public Hugging Face model repository linked above. The fallback recording shows the Hub-backed app scoring one ticket per queue and responding to empty input.

## Tests

The tests cover the fixed split, stratified sampling, baseline performance,
tokenization, frozen and updated model weights, repeated training, model reload,
the model card, and app inputs and outputs.

```powershell
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Limitations

The generator reuses wording patterns, and some tickets are vague or mention two topics. The held-out scores measure performance on generated tickets. Performance on real customer messages remains unknown.