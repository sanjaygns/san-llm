# Roadmap

This roadmap is designed to balance building and learning.

## Stage 1: Bigram language model

Goal: understand next-token prediction at the smallest scale.

What you learn:

- text to integers
- vocabulary creation
- logits and softmax
- cross-entropy loss
- sampling from a model

Questions to answer:

- Why does predicting one next character already produce language-like output?
- What does the loss mean?
- Why is a bigram model limited?

## Stage 2: Better representations

Goal: learn why embeddings matter.

What changes:

- each token gets a learned vector
- the model can capture more than direct lookup behavior

Questions to answer:

- Why is an embedding more useful than a one-hot vector?
- How does vector similarity help language modeling?

## Stage 3: Context windows and transformer blocks

Goal: move from "one previous token" to "many previous tokens".

What changes:

- input becomes a sequence, not just one token
- the model predicts the next token from a window of context
- token embeddings are combined with positional embeddings
- self-attention lets each token choose which earlier tokens matter most
- feed-forward layers refine each position after attention
- residual connections help training stay stable

Questions to answer:

- Why is longer context powerful?
- Why does fixed context still have limits?

## Stage 4: Self-attention

Goal: understand the key idea behind transformers.

What changes:

- each position can look at previous positions
- token interactions become dynamic

Questions to answer:

- Why is attention better than fixed hand-crafted context mixing?
- What are queries, keys, and values doing conceptually?

## Stage 5: Tiny transformer

Goal: build a small GPT-style model end to end.

What changes:

- token embeddings
- positional embeddings
- masked self-attention
- feed-forward layers
- residual connections

Questions to answer:

- Why do residual connections help?
- Why do we mask future tokens?
- Why do we need positional information?

## Stage 6: Training like a practitioner

Goal: learn the engineering side.

Topics:

- train/validation split
- overfitting
- learning rate tuning
- checkpointing
- better corpora
- tokenization choices

Suggested hands-on chapter:

- train a tiny transformer
- save the best checkpoint during training
- resume from disk
- compare generated samples across runs

## Stage 7: Tokenization beyond characters

Goal: understand how LLMs turn raw text into more efficient units.

What changes:

- start from characters
- merge frequent adjacent pairs into subword pieces
- reduce sequence length compared with raw character tokens

Questions to answer:

- Why are full words too rigid?
- Why are characters too small?
- Why are subwords a useful compromise?

## Stage 8: End-to-end subword language modeling

Goal: connect tokenization and transformer training into one pipeline.

What changes:

- learn subword merges from text
- train the language model on subword ids
- decode generated ids back into readable text

Questions to answer:

- How does vocabulary size affect sequence length?
- What changes when the model predicts subwords instead of characters?
- What tradeoffs appear when we choose too few or too many merges?

## Stage 9: Compare experiments instead of guessing

Goal: learn how to evaluate changes rather than trusting intuition alone.

What changes:

- keep the model architecture fixed
- compare character tokenization with subword tokenization
- inspect token counts, vocabulary size, train loss, val loss, and samples

Questions to answer:

- Which tokenization gives shorter sequences on this corpus?
- Which setup seems to overfit faster?
- When does a bigger vocabulary help, and when does it just make training harder?

## A good rhythm for us

For each stage:

1. run the code
2. inspect one small part
3. change one hyperparameter
4. write down what changed
5. explain the result in plain English

That loop builds intuition much faster than only reading theory.
