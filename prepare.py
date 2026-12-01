import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

SPLIT_SEED = 42


def split_tickets(seed: int = SPLIT_SEED):
    tickets = make_tickets()
    train, holdout = train_test_split(
        tickets,
        test_size=0.40,
        stratify=tickets["label"],
        random_state=seed,
    )
    validation, test = train_test_split(
        holdout,
        test_size=0.50,
        stratify=holdout["label"],
        random_state=seed,
    )
    return train, validation, test


def sample_training(train: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if n == len(train):
        return train.sample(frac=1, random_state=seed)

    sample, _ = train_test_split(
        train,
        train_size=n,
        stratify=train["label"],
        random_state=seed,
    )
    return sample


if __name__ == "__main__":
    train, validation, test = split_tickets()
    counts = pd.DataFrame(
        {
            "train": train["label"].value_counts(),
            "validation": validation["label"].value_counts(),
            "test": test["label"].value_counts(),
        }
    )
    print(counts)
    print("\nSplit totals:", len(train), len(validation), len(test))

    train_ids = set(train["ticket_id"])
    validation_ids = set(validation["ticket_id"])
    test_ids = set(test["ticket_id"])
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    print("No ticket IDs overlap.")
