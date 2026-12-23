# Three mistakes, explained

The facts below come from `python explain.py <id>`, which removes one word at a time and watches the score.
Both models had never seen the topic of the message.

## 1. M126: an angry message read as Neutral

> I've left five voicemails. Is there an actual human working there?

Written label: Frustrated. Embeddings: **Neutral, 0.64**, and it did not ask for review.
Without "working" the score falls to 0.36, without "Is" to 0.37.

This is the worst kind of mistake here: an upset customer who would not be moved up the queue.

**Why I think it happened:** TODO

## 2. M118: praise read as Disappointed

> I expected an argument about the return and got a smile instead.

Written label: Pleased. Embeddings: **Disappointed, 0.78**.
Without "expected" the score falls to 0.38.

**Why I think it happened:** In the training messages, "I expected" usually meant disappointment, so the model leaned
on that phrase. Here the customer expected something bad and got something good, and the model missed that reversal.

## 3. M004: Frustrated or Disappointed?

> this is ridiculous, the cake was supposed to be here before the party, not after everyone left

Written label: Frustrated. Embeddings: **Disappointed, 0.62**.
Without "was" the score falls to 0.38, without "ridiculous," to 0.41.

**Why I think it happened:** TODO
