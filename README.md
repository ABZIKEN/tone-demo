# Message tone demo

A small demo that reads a fictional customer message and suggests its tone: Frustrated, Disappointed, Worried,
Pleased or Neutral. When the model is not sure, it says "Needs human review".

![The demo page](page/screenshot.png)

**Status.** The code, the messages, the first labels and the error notes were drafted with an AI agent. So far a person has
checked 10 of the 150 labels, picked because they looked debatable: 9 matched the draft, and one was settled by
discussion. The other 140 are still drafts. The `checked` column in `data/messages.csv` tracks this.

## Results

This is a small synthetic test, so the numbers are only a first look.
Each of the 6 topics was tested by a model that never saw that topic.

| Approach | Correct, out of 150 | Five-label macro F1 |
|---|---|---|
| Always Neutral | 30 | 0.07 |
| Keyword list | 59 | 0.37 |
| TF-IDF + logistic regression | 84 | 0.55 |
| Embeddings + logistic regression | 107 | 0.71 |

When the embedding model may step back, it labels 65% of the messages and 86% of those labels are right.
The full tables are in [results/report.md](results/report.md), and [ERRORS.md](ERRORS.md) looks at three mistakes.

## Run it

You need Python 3.12 or 3.13. To look at the page only, download the repository and open `page/index.html`.

Windows:

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python evaluate.py
.venv\Scripts\python build_page.py
.venv\Scripts\python -m pytest -q
```

macOS or Linux: the same, with `.venv/bin/` instead of `.venv\Scripts\`.

The first run downloads a 220 MB embedding model. Embedding scores may differ slightly between computers.

## How it works

1. `data/messages.csv` has 6 topics × 5 tones × 5 messages. Every topic comes in every tone, so the topic does not
   give the label away. The rules are in [LABELING_GUIDE.md](LABELING_GUIDE.md).
2. `tone.py` holds two baselines and two models. Both models use logistic regression. One sees word counts (TF-IDF),
   the other sees sentence embeddings from `paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0, runs on a CPU).
3. `evaluate.py` trains on five topics, tests on the sixth, and repeats this for each topic. The threshold for
   "Needs human review" is chosen on the training topics only.
4. `build_page.py` puts the saved predictions into one HTML page. Nothing is sent anywhere.
5. `explain.py M118` shows which words pushed the model to its answer.

## Limits

- The messages were written by an AI agent, in one style. Real messages will be harder.
- 150 messages is very few. A handful of different labels would move the scores.
- The scores are not probabilities: calibration was not checked.
- Dialect, misspelling and sarcasm were not tested separately.
