# Mini LLM Journey

This project is a hands-on path for learning how language models work by building them in small steps.

We start with the simplest useful language model:

1. A character-level bigram model
2. Better token representations with embeddings
3. Self-attention
4. A tiny transformer language model
5. Better training loops, evaluation, and datasets

## Why start this way?

A "mini LLM" is still made from the same core ideas as a large one:

- turn text into tokens
- predict the next token
- train with gradient descent
- sample new text from the learned probabilities

Starting tiny helps us understand each moving part before we scale complexity.

## Transformer logic

A transformer language model predicts the next token from a sequence of earlier tokens.

At a high level, the algorithm looks like this:

1. Convert text into token ids.
2. Look up a learned embedding vector for each token.
3. Add a positional embedding so the model knows where each token sits in the sequence.
4. Pass the sequence through several transformer blocks.
5. In each block, run masked self-attention so each position can look back at earlier positions.
6. Run a feed-forward network on each position.
7. Use a final linear layer to produce logits for the next-token distribution.
8. Train with cross-entropy loss against the true next token.
9. Update parameters with gradient descent.

The core idea inside self-attention is:

- each token creates a query vector
- each token creates a key vector
- each token creates a value vector
- a token compares its query to earlier keys to decide what to attend to
- the resulting attention weights are used to mix earlier value vectors

In simple words:

- queries ask: "what am I looking for?"
- keys say: "what information do I contain?"
- values carry: "what content should be passed along if I matter?"

For one attention head, the logic is roughly:

```text
Q = XWq
K = XWk
V = XWv
weights = softmax((QK^T) / sqrt(d))
output = weights V
```

For language modeling, we also apply a causal mask before softmax so a token cannot look into the future.

One transformer block is:

```text
x = x + self_attention(layer_norm(x))
x = x + feed_forward(layer_norm(x))
```

That means:

- `layer_norm` stabilizes training
- `self_attention` mixes information across positions
- `feed_forward` processes each position nonlinearly
- residual connections keep optimization easier by preserving the old representation

The final training loop is:

```text
tokens -> embeddings -> transformer blocks -> logits -> cross entropy loss -> backprop -> optimizer step
```

That is the core logic of a GPT-style decoder-only transformer. The later chapters in this repo break that pipeline into small, runnable pieces.

```mermaid
flowchart TD
    A[Raw text] --> B[Tokenization]
    B --> C[Token IDs]
    C --> D[Token Embeddings]
    C --> E[Positional Embeddings]
    D --> F[Add Token and Position Vectors]
    E --> F
    F --> G[Transformer Block 1]
    G --> H[Transformer Block 2]
    H --> I[More Transformer Blocks]
    I --> J[Final LayerNorm]
    J --> K[Linear Language Model Head]
    K --> L[Logits for Next Token]
    L --> M[Softmax During Sampling]
    L --> N[Cross-Entropy Loss During Training]
    N --> O[Backpropagation]
    O --> P[Optimizer Step]
    M --> Q[Sample Next Token]
    Q --> R[Append Token to Context]
    R --> K
```

```mermaid
flowchart TD
    A[Input Sequence X] --> B[LayerNorm]
    B --> C[Build Queries Q]
    B --> D[Build Keys K]
    B --> E[Build Values V]
    C --> F[QK^T / sqrt d]
    D --> F
    F --> G[Apply Causal Mask]
    G --> H[Softmax Attention Weights]
    E --> I[Weighted Sum of Values]
    H --> I
    I --> J[Attention Output]
    A --> K[Residual Add]
    J --> K
    K --> L[LayerNorm]
    L --> M[Feed-Forward Network]
    K --> N[Residual Add]
    M --> N
    N --> O[Output of Transformer Block]
```

## First milestone

Run the first lesson:

```bash
python3 lessons/01_bigram_lm.py
```

Try a quicker or longer run:

```bash
python3 lessons/01_bigram_lm.py --steps 200
python3 lessons/01_bigram_lm.py --steps 2000 --sample-tokens 800
```

This script:

- reads a tiny text corpus
- builds a character vocabulary
- trains a model to predict the next character
- prints train and validation loss
- generates sample text

## Second milestone

Run the next lesson:

```bash
python3 lessons/02_tiny_transformer.py
```

This chapter adds the core transformer ideas:

- token embeddings
- positional embeddings
- masked self-attention
- feed-forward layers
- residual connections and layer norm

Try a quick run:

```bash
python3 lessons/02_tiny_transformer.py --steps 300
```

The defaults in lesson 2 are intentionally CPU-friendly. If you want a stronger
model later, increase `--n-embd`, `--block-size`, `--num-layers`, or `--steps`.

## Third milestone

Run the training-workflow chapter:

```bash
python3 lessons/03_training_workflow.py
```

This chapter teaches the habits that make experiments easier to manage:

- loading text from a configurable dataset path
- saving the best checkpoint by validation loss
- resuming training from a saved checkpoint
- printing sample generations during training

Useful commands:

```bash
python3 lessons/03_training_workflow.py --steps 200
python3 lessons/03_training_workflow.py --resume --steps 200
python3 lessons/03_training_workflow.py --data-path data/tiny_corpus.txt
```

## Fourth milestone

Run the tokenizer chapter:

```bash
python3 lessons/04_subword_tokenizer.py
```

This chapter explains why real LLMs usually do not train directly on characters:

- it trains a simple BPE-style tokenizer from text
- it shows the most common merges it learned
- it demonstrates encode and decode on sample text
- it compares character-token count vs subword-token count

Try custom settings:

```bash
python3 lessons/04_subword_tokenizer.py --num-merges 40
python3 lessons/04_subword_tokenizer.py --demo-text "models learn repeated structure"
```

## Fifth milestone

Run the end-to-end subword chapter:

```bash
python3 lessons/05_subword_transformer.py
```

This chapter connects tokenization and modeling into one pipeline:

- train a small BPE-style tokenizer
- encode the corpus into subword ids
- train the transformer on those ids
- decode generated ids back into text

Try a quick run:

```bash
python3 lessons/05_subword_transformer.py --steps 150
python3 lessons/05_subword_transformer.py --num-merges 40 --steps 150
```

## Sixth milestone

Run the comparison chapter:

```bash
python3 lessons/06_compare_tokenizations.py
```

This chapter turns experimentation into something we can measure:

- train the same transformer with character tokens
- train the same transformer with subword tokens
- compare token counts, vocabulary size, and validation loss
- inspect samples from both runs side by side

Try a quick run:

```bash
python3 lessons/06_compare_tokenizations.py --steps 80
python3 lessons/06_compare_tokenizations.py --data-path data/mini_story_corpus.txt --num-merges 50
```

## What to look for while reading the code

- `stoi` / `itos`: tokenization into integer ids
- `get_batch()`: how training examples are created
- `forward()`: how logits and loss are computed
- `generate()`: how text sampling works

## Suggested learning flow

1. Run the script once without changing anything.
2. Change `batch_size`, `block_size`, and `learning_rate`.
3. Replace the training text with your own corpus in `data/tiny_corpus.txt`.
4. Read `docs/roadmap.md` and choose the next step.

## Current structure

```text
data/
  mini_story_corpus.txt
  tiny_corpus.txt
docs/
  roadmap.md
lessons/
  01_bigram_lm.py
  02_tiny_transformer.py
  03_training_workflow.py
  04_subword_tokenizer.py
  05_subword_transformer.py
  06_compare_tokenizations.py
```

## Next step after this

Once the transformer lesson makes sense, the next useful directions are:

- add a better dataset
- save and reload checkpoints
- compare bigram loss vs transformer loss
- add checkpointing and richer logging to the comparison runs
