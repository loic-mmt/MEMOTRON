import json
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from .tfidf import TFIDF

SAVE = True

def load_dataset(path: Path) -> tuple[list[str], list[str]]:
    """Read the messages and their expected reactions from a JSONL file."""
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    texts = [row["text"] for row in rows]
    labels = [row["reaction"] for row in rows]
    return texts, labels


def load_chat_dataset(path: Path) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]

    # Match the input used by Memotron for short follow-ups.
    texts = [f"{row['previous_user']} {row['message']}" for row in rows]
    labels = [row["reaction"] for row in rows]
    return texts, labels

def evaluate(name, model, vectorizer, texts, labels):
    predictions = model.predict(vectorizer.transform(texts))
    order = list(model.classes_)

    print(name)
    print(classification_report(labels, predictions, labels=order, digits=3, zero_division=0))
    print("Class order", ", ".join(order))
    print(confusion_matrix(labels, predictions, labels=order))
    return predictions

def main():
    data = Path(__file__).resolve().parents[1] / "data"

    train_texts, train_labels = load_dataset(data / "train.jsonl")
    chat_texts, chat_labels = load_chat_dataset(data / "train_chat.jsonl")

    # Combine both training sets before learning the vocabulary.
    train_texts.extend(chat_texts)
    train_labels.extend(chat_labels)

    vectorizer = TFIDF().fit(train_texts)
    model = LogisticRegression(max_iter=1000)
    model.fit(vectorizer.transform(train_texts), train_labels)

    test_texts, test_labels = load_dataset(data / "test.jsonl")
    evaluate("Single messages", model, vectorizer, test_texts, test_labels)

    chat_test_texts, chat_test_labels = load_chat_dataset(data / "test_chat.jsonl")
    predictions = evaluate("Follow-ups", model, vectorizer, chat_test_texts, chat_test_labels)

    # Each pair occupies two consecutive rows in test_chat.jsonl.
    correct = predictions == chat_test_labels
    pairs = correct.reshape(-1, 2)
    print("Both correct", pairs.all(axis=1).sum(), "/", len(pairs))

    if SAVE:
        model_path = data.parent / "models" / "reaction.joblib"
        model_path.parent.mkdir(exist_ok=True)
        joblib.dump((vectorizer, model), model_path)
        print("Saved model", model_path)


if __name__ == "__main__":
    main()