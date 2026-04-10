import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


torch.manual_seed(42)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "tiny_corpus.txt"

# Read the whole training corpus as one string.
# We keep things character-level for lesson 1 so the tokenization logic stays visible.
text = DATA_PATH.read_text()
chars = sorted(list(set(text)))
vocab_size = len(chars)

# `stoi` maps a character to an integer token id.
# `itos` does the reverse so we can decode generated samples back into text.
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}


def encode(s: str) -> list[int]:
    # Convert raw text into token ids the model can process.
    return [stoi[c] for c in s]


def decode(tokens: list[int]) -> str:
    # Convert token ids back into readable text.
    return "".join(itos[t] for t in tokens)


# The full corpus becomes one long tensor of integer token ids.
data = torch.tensor(encode(text), dtype=torch.long)
split = int(0.9 * len(data))

# We keep a validation slice so we can see whether the model is learning patterns
# that generalize beyond the exact batches it trains on.
train_data = data[:split]
val_data = data[split:]


def get_batch(
    split_name: str, block_size: int, batch_size: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    source = train_data if split_name == "train" else val_data

    # Each random start gives us one short training example.
    # `x` is the input context, and `y` is the same sequence shifted by one token.
    # Example:
    # x = "hello"
    # y = "ello "
    starts = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i : i + block_size] for i in starts])
    y = torch.stack([source[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    block_size: int,
    batch_size: int,
    device: str,
    eval_batches: int,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split_name in ("train", "val"):
        losses = torch.zeros(eval_batches)
        for k in range(eval_batches):
            # Average across many random batches so the reported loss is less noisy.
            xb, yb = get_batch(split_name, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split_name] = losses.mean().item()
    model.train()
    return out


class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size: int) -> None:
        super().__init__()
        # This is the whole model.
        # Given the current token id, look up logits for the next token.
        # Shape: [vocab_size, vocab_size]
        # Row i answers: "if the current token is i, how likely is every next token?"
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # `idx` has shape [batch, time].
        # After lookup, `logits` has shape [batch, time, vocab_size].
        logits = self.token_embedding_table(idx)

        loss = None
        if targets is not None:
            batch, time, channels = logits.shape

            # Cross-entropy expects a 2D logits tensor of shape [N, classes]
            # and a 1D target tensor of shape [N].
            # We flatten batch and time together so every token prediction is
            # treated as one training example.
            logits = logits.view(batch * time, channels)
            targets = targets.view(batch * time)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            # Run the model on the current sequence.
            logits, _ = self(idx)

            # We only need the prediction for the final position because that is
            # the "next token" distribution for the current context.
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)

            # Sample instead of taking argmax so the model can produce varied text.
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a tiny bigram language model.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=8)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval-interval", type=int, default=200)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-2)
    parser.add_argument("--sample-tokens", type=int, default=400)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = BigramLanguageModel(vocab_size).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"device: {args.device}")
    print(f"dataset chars: {len(data)}")
    print(f"vocab size: {vocab_size}")
    print(f"uniform-loss baseline: {math.log(vocab_size):.4f}")

    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(
                model,
                args.block_size,
                args.batch_size,
                args.device,
                args.eval_batches,
            )
            print(
                f"step {step:4d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f}"
            )

        # Sample a random training batch, compute the loss, backpropagate, then
        # update the embedding table with AdamW.
        xb, yb = get_batch("train", args.block_size, args.batch_size, args.device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Start generation from a single token.
    # Token id 0 is arbitrary here because this tiny model has no special BOS token.
    context = torch.zeros((1, 1), dtype=torch.long, device=args.device)
    generated = model.generate(context, max_new_tokens=args.sample_tokens)[0].tolist()

    print("\n--- sample ---\n")
    print(decode(generated))


if __name__ == "__main__":
    main()
