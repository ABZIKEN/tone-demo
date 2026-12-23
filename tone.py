"""The four ways of guessing the tone of a message, plus the rule for when to stay silent."""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

LABELS = ["Frustrated", "Disappointed", "Worried", "Pleased", "Neutral"]
NEGATIVE = {"Frustrated", "Disappointed", "Worried"}
REVIEW = "Needs human review"
SEED = 7
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Common tone words for each label. Not tuned on the messages, so this stays a simple baseline.
KEYWORDS = {
    "Frustrated": ["ridiculous", "unacceptable", "angry", "terrible", "worst", "sick of", "tired of", "fed up"],
    "Disappointed": ["disappointed", "disappointing", "hoped", "hoping", "expected", "shame", "unfortunately", "letdown"],
    "Worried": ["worried", "nervous", "concerned", "afraid", "anxious", "safe", "urgent", "normal"],
    "Pleased": ["thank", "thanks", "great", "love", "perfect", "best", "appreciate", "wonderful"],
}


def always_neutral(texts):
    """Baseline 1: the same answer for everything. Any useful model has to beat this."""
    return ["Neutral" for _ in texts]


def keyword_guess(texts):
    """Baseline 2: the label with the most keyword hits; Neutral when nothing matches."""
    answers = []
    for text in texts:
        hits = {label: sum(bool(re.search(rf"\b{word}\b", text.lower())) for word in words)
                for label, words in KEYWORDS.items()}
        best = max(hits, key=hits.get)
        answers.append(best if hits[best] else "Neutral")
    return answers


def make_tfidf_model():
    """Model 1: TF-IDF turns words and word pairs into numbers, logistic regression weighs them."""
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
        LogisticRegression(alpha=0.1, max_iter=2000, random_state=SEED))


def make_embedding_model():
    """Model 2: the same logistic regression, but on sentence embeddings (see `embed`)."""
    return LogisticRegression(alpha=0.1, max_iter=2000, random_state=SEED)


def embed(texts):
    """A pretrained model turns each message into 384 numbers; close meanings get close numbers."""
    from fastembed import TextEmbedding

    vectors = np.array(list(TextEmbedding(EMBEDDING_MODEL).embed(list(texts))))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def scores_for_unseen_topics(make_model, X, labels, topics):
    """Score every message with a model that never saw its topic.

    Returns one row per message and one column per label. The scores add up to 1, but
    nobody has checked that 0.8 means "right 80% of the time": they are not probabilities.
    """
    X, labels, topics = np.asarray(X), np.asarray(labels), np.asarray(topics)
    scores = np.zeros((len(labels), len(LABELS)))
    for topic in np.unique(topics):
        test = topics == topic
        model = make_model().fit(X[~test], labels[~test])
        columns = [LABELS.index(label) for label in model.classes_]
        scores[np.ix_(test, columns)] = model.predict_proba(X[test])
    return scores


def pick_threshold(scores, coverage=0.60):
    """The score that lets the most confident `coverage` share of messages through."""
    return float(np.quantile(scores.max(axis=1), 1 - coverage))


def label_or_review(scores, threshold):
    """The top label, or "Needs human review" when its score is below the threshold."""
    return [LABELS[row.argmax()] if row.max() >= threshold else REVIEW for row in scores]
