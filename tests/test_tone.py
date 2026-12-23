import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate import review_metrics  # noqa: E402
from tone import LABELS, REVIEW, keyword_guess, label_or_review, pick_threshold, scores_for_unseen_topics  # noqa: E402

ROWS = list(csv.DictReader(open(ROOT / "data" / "messages.csv", newline="", encoding="utf-8")))


def test_every_topic_has_every_tone_equally_often():
    # otherwise the topic alone would give the label away
    counts = Counter((r["topic"], r["label"]) for r in ROWS)
    assert len(counts) == 30 and set(counts.values()) == {5}
    assert {r["label"] for r in ROWS} == set(LABELS)


def test_no_message_appears_twice():
    assert len({r["text"].lower() for r in ROWS}) == len(ROWS)


def test_keyword_guess():
    assert keyword_guess(["This is ridiculous", "Thanks a lot", "What time do you open?"]) == ["Frustrated", "Pleased", "Neutral"]


def test_low_scores_go_to_a_person():
    scores = np.array([[0.9, 0.1, 0, 0, 0], [0.3, 0.3, 0.2, 0.1, 0.1]])
    assert label_or_review(scores, 0.5) == ["Frustrated", REVIEW]


def test_threshold_lets_the_asked_share_through():
    scores = np.array([[i / 10, 0, 0, 0, 0] for i in range(1, 11)])
    assert sum(a != REVIEW for a in label_or_review(scores, pick_threshold(scores, 0.6))) == 6


def test_a_topic_is_never_in_its_own_training_data():
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append({x[0] for x in X})
            self.classes_ = np.array(LABELS)
            return self

        def predict_proba(self, X):
            assert not {x[0] for x in X} & seen[-1]
            return np.full((len(X), 5), 0.2)

    topics = ["a", "a", "b", "b"]
    scores_for_unseen_topics(Spy, [[t] for t in topics], LABELS[:4], topics)
    assert len(seen) == 2


def test_review_is_not_a_missed_upset():
    m = review_metrics(["Worried", "Frustrated", "Pleased", "Neutral"], [REVIEW, "Neutral", "Pleased", "Pleased"])
    assert m == {"coverage": 0.75, "precision": 1 / 3, "missed": 0.5}
