import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    set_seed,
)

from prepare import sample_training, split_tickets

MODEL_NAME = "distilbert/distilbert-base-uncased"
LABELS = ["billing", "bike_fault", "station", "account"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


def make_loader(rows, tokenizer, *, shuffle=False):
    """Tokenize tickets and pad each batch to its longest message."""
    encoded = tokenizer(
        rows["text"].tolist(),
        truncation=True,
        max_length=128,
    )
    examples = [
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": LABEL_TO_ID[label],
        }
        for input_ids, attention_mask, label in zip(
            encoded["input_ids"],
            encoded["attention_mask"],
            rows["label"],
            strict=True,
        )
    ]
    return DataLoader(
        examples,
        batch_size=8,
        shuffle=shuffle,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def fit_distilbert(sample, validation, *, head_only, seed, epochs, learning_rate):
    """Train one DistilBERT variant and record validation accuracy each epoch."""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        label2id=LABEL_TO_ID,
        id2label=dict(enumerate(LABELS)),
    )

    model.base_model.requires_grad_(not head_only)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

    train_loader = make_loader(sample, tokenizer, shuffle=True)
    validation_loader = make_loader(validation, tokenizer)
    history = []

    mode = "Head-only" if head_only else "Full fine-tuning"
    print(f"Mode: {mode} | Seed: {seed} | Learning rate: {learning_rate:g}")
    print(f"Training rows: {len(sample)} | Validation rows: {len(validation)}")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch["labels"])

        model.eval()
        correct = 0
        with torch.inference_mode():
            for batch in validation_loader:
                predictions = model(**batch).logits.argmax(dim=1)
                correct += (predictions == batch["labels"]).sum().item()

        training_loss = total_loss / len(sample)
        validation_accuracy = correct / len(validation)
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"Epoch {epoch} | Training loss: {training_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.1%}",
            flush=True,
        )

    return model, tokenizer, history


if __name__ == "__main__":
    train, validation, _ = split_tickets()
    sample = sample_training(train, n=32, seed=1)
    fit_distilbert(
        sample,
        validation,
        head_only=True,
        seed=1,
        epochs=2,
        learning_rate=0.001,
    )
