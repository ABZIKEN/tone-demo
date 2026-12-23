"""Compare the four approaches and write results/report.md and results/predictions.json.

Run: python evaluate.py
"""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from tone import (LABELS, NEGATIVE, REVIEW, always_neutral, embed, keyword_guess, label_or_review,
                  make_embedding_model, make_tfidf_model, pick_threshold, scores_for_unseen_topics)

HERE = Path(__file__).parent


def read_csv(name):
    with open(HERE / "data" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def answers_with_review(make_model, X, labels, topics):
    """For each topic: choose the threshold on the other topics, then answer this one."""
    X, labels, topics = np.asarray(X), np.asarray(labels), np.asarray(topics)
    scores = scores_for_unseen_topics(make_model, X, labels, topics)
    answers = np.empty(len(labels), dtype=object)
    for topic in np.unique(topics):
        test = topics == topic
        inner = scores_for_unseen_topics(make_model, X[~test], labels[~test], topics[~test])
        answers[test] = label_or_review(scores[test], pick_threshold(inner))
    return scores, list(answers)


def macro_f1(truth, answers):
    return f1_score(truth, answers, labels=LABELS, average="macro", zero_division=0)


def polarity(label):
    return "Negative" if label in NEGATIVE else label


def polarity_f1(truth, answers):
    return f1_score([polarity(t) for t in truth], [polarity(a) for a in answers],
                    labels=["Negative", "Pleased", "Neutral"], average="macro", zero_division=0)


def review_metrics(truth, answers):
    """Coverage, precision of accepted labels, and missed-upset rate, as the plan defines them."""
    accepted = [(t, a) for t, a in zip(truth, answers) if a != REVIEW]
    upset = [a for t, a in zip(truth, answers) if t in NEGATIVE]
    return {
        "coverage": len(accepted) / len(truth),
        "precision": sum(t == a for t, a in accepted) / len(accepted) if accepted else 0.0,
        "missed": sum(a in ("Pleased", "Neutral") for a in upset) / len(upset),
    }


def main():
    rows, mixed = read_csv("messages.csv"), read_csv("mixed_tone.csv")
    texts, truth, topics = ([r[k] for r in rows] for k in ("text", "label", "topic"))
    mixed_texts = [r["text"] for r in mixed]

    print("Embedding the messages (the first run downloads a 220 MB model)...")
    vectors = embed(texts + mixed_texts)
    models = {
        "TF-IDF + logistic regression": (make_tfidf_model, texts, mixed_texts),
        "Embeddings + logistic regression": (make_embedding_model, vectors[:len(texts)], vectors[len(texts):]),
    }

    checked = sum(r["checked"].strip().lower() == "yes" for r in rows)
    out = ["# Results", "", "Written by `evaluate.py`. Do not edit by hand.", "",
           f"**{len(rows)} fictional messages, {len(set(topics))} topics. "
           f"Labels checked by a person: {checked} of {len(rows)}.**", "",
           "This is a small synthetic test, so the numbers are only a first look. "
           "They say nothing about real customers.", "",
           "## Every message gets a label", "",
           "Each topic is tested by a model that never saw that topic.", "",
           "| Approach | Correct | Five-label macro F1 | Three-way polarity macro F1 |", "|---|---|---|---|"]
    plain = {"Always Neutral": always_neutral(texts), "Keyword list": keyword_guess(texts)}
    with_review, predictions = {}, {r["id"]: {} for r in rows}
    review_lines, mixed_lines = [], []
    for name, (make_model, X, X_mixed) in models.items():
        scores, answers = answers_with_review(make_model, X, truth, topics)
        plain[name] = label_or_review(scores, 0)
        with_review[name] = answers
        for r, row, forced, answer in zip(rows, scores, plain[name], answers):
            predictions[r["id"]][name] = {"answer": answer, "top_label": forced, "score": round(float(row.max()), 3)}
        m = review_metrics(truth, answers)
        review_lines.append(f"| {name} | {m['coverage']:.0%} | {m['precision']:.0%} | {m['missed']:.0%} |")
        model = make_model().fit(X, truth)
        mixed_scores = np.zeros((len(mixed), len(LABELS)))
        mixed_scores[:, [LABELS.index(c) for c in model.classes_]] = model.predict_proba(X_mixed)
        sent = label_or_review(mixed_scores, pick_threshold(scores)).count(REVIEW)
        mixed_lines.append(f"| {name} | {sent} of {len(mixed)} |")
    for name, answers in plain.items():
        correct = sum(t == a for t, a in zip(truth, answers))
        out.append(f"| {name} | {correct} of {len(truth)} | {macro_f1(truth, answers):.2f} | {polarity_f1(truth, answers):.2f} |")

    out += ["", "## The model may ask for human review", "",
            "The threshold aims for 60% coverage and is chosen without looking at the tested topic. "
            "The plan proposes precision of at least 80%, coverage of at least 60% and missed upset of at most 10%.", "",
            "| Model | Coverage | Precision of accepted labels | Missed upset |", "|---|---|---|---|", *review_lines, "",
            "## Mixed-tone messages", "",
            f"{len(mixed)} messages where two labels are defensible. They are not scored; "
            "the question is how often the model steps back.", "",
            "| Model | Sent to human review |", "|---|---|", *mixed_lines]
    for name in models:
        p, r, f, _ = precision_recall_fscore_support(truth, plain[name], labels=LABELS, average=None, zero_division=0)
        out += ["", f"## Per label: {name}", "", "| Label | Precision | Recall | F1 |", "|---|---|---|---|"]
        out += [f"| {l} | {p[i]:.2f} | {r[i]:.2f} | {f[i]:.2f} |" for i, l in enumerate(LABELS)]
        out += ["", "Rows are the written label, columns are the model's guess.", "",
                "| | " + " | ".join(LABELS) + " |", "|---" * (len(LABELS) + 1) + "|"]
        out += [f"| {l} | " + " | ".join(map(str, row)) + " |"
                for l, row in zip(LABELS, confusion_matrix(truth, plain[name], labels=LABELS))]

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "report.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    (HERE / "results" / "predictions.json").write_text(json.dumps(predictions, indent=1) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
