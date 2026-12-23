# Results

Written by `evaluate.py`. Do not edit by hand.

**150 fictional messages, 6 topics. Labels checked by a person: 10 of 150.**

This is a small synthetic test, so the numbers are only a first look. They say nothing about real customers.

## Every message gets a label

Each topic is tested by a model that never saw that topic.

| Approach | Correct | Five-label macro F1 | Three-way polarity macro F1 |
|---|---|---|---|
| Always Neutral | 30 of 150 | 0.07 | 0.11 |
| Keyword list | 59 of 150 | 0.37 | 0.44 |
| TF-IDF + logistic regression | 84 of 150 | 0.55 | 0.59 |
| Embeddings + logistic regression | 107 of 150 | 0.71 | 0.77 |

## The model may ask for human review

The threshold aims for 60% coverage and is chosen without looking at the tested topic. The plan proposes precision of at least 80%, coverage of at least 60% and missed upset of at most 10%.

| Model | Coverage | Precision of accepted labels | Missed upset |
|---|---|---|---|
| TF-IDF + logistic regression | 64% | 62% | 8% |
| Embeddings + logistic regression | 65% | 86% | 1% |

## Mixed-tone messages

10 messages where two labels are defensible. They are not scored; the question is how often the model steps back.

| Model | Sent to human review |
|---|---|
| TF-IDF + logistic regression | 3 of 10 |
| Embeddings + logistic regression | 6 of 10 |

## Per label: TF-IDF + logistic regression

| Label | Precision | Recall | F1 |
|---|---|---|---|
| Frustrated | 0.52 | 0.57 | 0.54 |
| Disappointed | 0.63 | 0.73 | 0.68 |
| Worried | 0.51 | 0.60 | 0.55 |
| Pleased | 0.53 | 0.33 | 0.41 |
| Neutral | 0.61 | 0.57 | 0.59 |

Rows are the written label, columns are the model's guess.

| | Frustrated | Disappointed | Worried | Pleased | Neutral |
|---|---|---|---|---|---|
| Frustrated | 17 | 1 | 6 | 4 | 2 |
| Disappointed | 0 | 22 | 4 | 2 | 2 |
| Worried | 5 | 2 | 18 | 1 | 4 |
| Pleased | 8 | 7 | 2 | 10 | 3 |
| Neutral | 3 | 3 | 5 | 2 | 17 |

## Per label: Embeddings + logistic regression

| Label | Precision | Recall | F1 |
|---|---|---|---|
| Frustrated | 0.72 | 0.70 | 0.71 |
| Disappointed | 0.64 | 0.77 | 0.70 |
| Worried | 0.68 | 0.77 | 0.72 |
| Pleased | 0.88 | 0.70 | 0.78 |
| Neutral | 0.70 | 0.63 | 0.67 |

Rows are the written label, columns are the model's guess.

| | Frustrated | Disappointed | Worried | Pleased | Neutral |
|---|---|---|---|---|---|
| Frustrated | 21 | 4 | 2 | 1 | 2 |
| Disappointed | 1 | 23 | 4 | 1 | 1 |
| Worried | 4 | 1 | 23 | 0 | 2 |
| Pleased | 2 | 3 | 1 | 21 | 3 |
| Neutral | 1 | 5 | 4 | 1 | 19 |
