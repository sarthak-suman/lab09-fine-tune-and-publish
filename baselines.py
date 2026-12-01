from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from prepare import sample_training, split_tickets


def fit_baselines(sample):
    majority = DummyClassifier(strategy="most_frequent")
    tfidf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2)),
        LogisticRegression(max_iter=1000),
    )

    return {
        "Majority label": majority.fit(sample["text"], sample["label"]),
        "TF-IDF + logistic regression": tfidf.fit(sample["text"], sample["label"]),
    }


if __name__ == "__main__":
    train, validation, _ = split_tickets()
    sample = sample_training(train, n=100, seed=1)

    print(f"Training rows: {len(sample)}")
    print(f"Validation rows: {len(validation)}")
    for name, model in fit_baselines(sample).items():
        accuracy = model.score(validation["text"], validation["label"])
        print(f"{name}: {accuracy:.1%} validation accuracy")
