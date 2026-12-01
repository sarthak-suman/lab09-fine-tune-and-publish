import math

import pandas as pd
import pytest
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    set_seed,
)

import app
import finetune
from baselines import fit_baselines
from finetune import LABEL_TO_ID, LABELS, make_loader
from prepare import sample_training, split_tickets
from share import copy_model_card


@pytest.fixture
def tiny_rows():
    return pd.DataFrame(
        {
            "text": [
                "My card was charged twice.",
                "The rear brake will not work.",
                "The station has no empty docks.",
                "I cannot log into my profile.",
            ],
            "label": LABELS,
        }
    )


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(finetune.MODEL_NAME)


def tiny_model():
    return DistilBertForSequenceClassification(
        DistilBertConfig(
            vocab_size=30522,
            n_layers=1,
            n_heads=2,
            dim=16,
            hidden_dim=32,
            dropout=0.0,
            attention_dropout=0.0,
            seq_classif_dropout=0.0,
            num_labels=4,
            label2id=LABEL_TO_ID,
            id2label=dict(enumerate(LABELS)),
        )
    )


@pytest.fixture
def training_run(monkeypatch, tokenizer, tiny_rows):
    def run(head_only):
        initial = {}

        def load_tiny_model(*args, **kwargs):
            model = tiny_model()
            initial.update(
                (name, value.detach().clone())
                for name, value in model.base_model.named_parameters()
            )
            return model

        monkeypatch.setattr(
            finetune.AutoModelForSequenceClassification,
            "from_pretrained",
            load_tiny_model,
        )
        monkeypatch.setattr(
            finetune.AutoTokenizer,
            "from_pretrained",
            lambda *args, **kwargs: tokenizer,
        )
        model, _, history = finetune.fit_distilbert(
            tiny_rows,
            tiny_rows,
            head_only=head_only,
            seed=7,
            epochs=1,
            learning_rate=0.01,
        )
        return model, initial, history

    return run


@pytest.mark.parametrize("seed", [1, 42, 101])
def test_split_sizes_and_disjoint_ids(seed):
    train, validation, test = split_tickets(seed)
    assert (len(train), len(validation), len(test)) == (720, 240, 240)

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])
    assert len(train_ids | validation_ids | test_ids) == 1200
    for rows in (train, validation, test):
        assert set(rows["label"]) == set(LABELS)


def test_sample_size_labels_and_membership():
    train, _, _ = split_tickets()
    sample = sample_training(train, n=50, seed=1)

    assert len(sample) == sample["ticket_id"].nunique() == 50
    assert set(sample["label"]) == set(LABELS)
    assert set(sample["ticket_id"]) <= set(train["ticket_id"])


def test_tfidf_beats_majority():
    train, validation, _ = split_tickets()
    models = fit_baselines(sample_training(train, n=100, seed=1))

    text = validation["text"]
    labels = validation["label"]
    assert models["TF-IDF + logistic regression"].score(text, labels) > models[
        "Majority label"
    ].score(text, labels)


def test_tokenization_truncates_and_keeps_labels(tokenizer, tiny_rows):
    rows = tiny_rows.copy()
    rows.loc[0, "text"] = "bike " * 200
    batch = next(iter(make_loader(rows, tokenizer)))

    assert batch["input_ids"].shape == (4, 128)
    assert batch["labels"].tolist() == [LABEL_TO_ID[label] for label in LABELS]


def test_head_only_freezes_body(training_run):
    model, initial, _ = training_run(head_only=True)

    assert all(
        parameter.requires_grad == (not name.startswith("distilbert."))
        for name, parameter in model.named_parameters()
    )
    assert any(parameter.requires_grad for parameter in model.classifier.parameters())
    for name, parameter in model.base_model.named_parameters():
        assert torch.equal(parameter, initial[name])


def test_full_training_updates_body_and_repeats(training_run):
    first, initial, first_history = training_run(head_only=False)
    second, _, second_history = training_run(head_only=False)

    assert any(
        not torch.equal(parameter, initial[name])
        for name, parameter in first.base_model.named_parameters()
    )
    assert first_history == second_history
    for first_value, second_value in zip(
        first.state_dict().values(), second.state_dict().values(), strict=True
    ):
        torch.testing.assert_close(first_value, second_value)


def test_tiny_model_can_memorize_batch(tokenizer, tiny_rows):
    set_seed(7)
    model = tiny_model()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    batch = next(iter(make_loader(tiny_rows, tokenizer)))

    for _ in range(200):
        optimizer.zero_grad()
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        if loss.item() < 0.05:
            break

    model.eval()
    with torch.inference_mode():
        predicted = model(**batch).logits.argmax(dim=1)
    assert torch.equal(predicted, batch["labels"])


def test_saved_model_reloads_and_card_has_headings(tmp_path, tokenizer, tiny_rows):
    model = tiny_model().eval()
    model.save_pretrained(tmp_path)
    tokenizer.save_pretrained(tmp_path)
    card = copy_model_card(tmp_path).read_text(encoding="utf-8")
    reloaded = AutoModelForSequenceClassification.from_pretrained(tmp_path).eval()
    restored_tokenizer = AutoTokenizer.from_pretrained(tmp_path)

    batch = next(iter(make_loader(tiny_rows, tokenizer)))
    restored_batch = next(iter(make_loader(tiny_rows, restored_tokenizer)))
    with torch.inference_mode():
        torch.testing.assert_close(
            model(**batch).logits, reloaded(**restored_batch).logits
        )

    for heading in ("Intended use", "Training data", "Results", "Limitations"):
        assert f"## {heading}" in card


def test_app_scores_all_queues(monkeypatch, tokenizer):
    model = tiny_model().eval()
    monkeypatch.setattr(app, "load_model", lambda source: (tokenizer, model))

    scores, status = app.classify("My card was charged twice.")
    assert status == ""
    assert set(scores) == set(LABELS)
    assert all(0 <= value <= 1 for value in scores.values())
    assert math.isclose(sum(scores.values()), 1.0, abs_tol=1e-6)


def test_app_handles_empty_input():
    assert app.classify("  ") == (None, "Enter a support message first.")
