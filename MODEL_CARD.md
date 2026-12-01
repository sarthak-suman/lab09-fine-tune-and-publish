---
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
pipeline_tag: text-classification
language: en
---

# Lakeshore Bike Share Ticket Sorter

## Intended use

This model suggests a support queue for an English-language bike-share
message. It returns scores for billing, bike_fault, station, and account.
It was built as a classroom prototype for reviewing ticket routing.

## Training data

The lab generator produced 1,200 invented tickets. A fixed stratified
split allocated 720 to training, 240 to validation, and 240 to testing.
The published model was fully fine-tuned on a stratified sample of 300
training tickets using seed 1, three epochs, and a learning rate of 0.00002.

## Results

All three methods were fitted on the same 300 tickets for the final
comparison and evaluated on the same 240 held-out test tickets.

| Method | Test accuracy | Test macro F1 |
|---|---:|---:|
| Majority label | 29.17% | 0.1129 |
| TF-IDF + logistic regression | 85.83% | 0.8540 |
| Full DistilBERT | 88.75% | 0.8856 |

Across three validation seeds at 300 training tickets, full DistilBERT
averaged 91.39% accuracy and TF-IDF averaged 86.25%.

## Limitations

The training messages were invented and reuse wording patterns. Vague
messages and messages about two topics can be difficult to route. Scores
on these generated tickets may differ from performance on real customer
messages. The model's scores can help a support agent review a routing
suggestion.