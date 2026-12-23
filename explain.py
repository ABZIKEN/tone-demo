"""Show which words pushed the model to its answer.

Run: python explain.py M118
Each word is removed in turn. If the score of the model's answer drops, that word was pushing
towards the answer. The model used here never saw the topic of the message.
"""
import sys

import numpy as np

from evaluate import read_csv
from tone import embed, make_embedding_model, make_tfidf_model


def main(message_id):
    rows = read_csv("messages.csv")
    message = next((r for r in rows if r["id"] == message_id), None)
    if message is None:
        sys.exit(f"No message {message_id} in data/messages.csv")
    train = [r for r in rows if r["topic"] != message["topic"]]
    words = message["text"].split()
    variants = [message["text"]] + [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
    train_texts, train_labels = [r["text"] for r in train], [r["label"] for r in train]

    print(f"{message_id}: {message['text']}\nWritten label: {message['label']}")
    vectors = embed(train_texts + variants)
    for name, model, X, X_variants in [
        ("TF-IDF", make_tfidf_model(), train_texts, variants),
        ("Embeddings", make_embedding_model(), vectors[:len(train)], vectors[len(train):]),
    ]:
        scores = model.fit(X, train_labels).predict_proba(X_variants)
        top = scores[0].argmax()
        print(f"\n{name}: {model.classes_[top]} ({scores[0][top]:.2f})")
        effect = scores[0][top] - scores[1:, top]
        for i in np.argsort(-effect)[:4]:
            print(f"  without '{words[i]}': {scores[i + 1][top]:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
