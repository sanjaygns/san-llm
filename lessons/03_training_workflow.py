import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


torch.manual_seed(42)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "tiny_corpus.txt"
DEFAULT_CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "tiny_transformer.pt"


def load_text(data_path: Path) -> str:
    text = data_path.read_text().strip()
    if not text:
        raise ValueError(f"Dataset at {data_path} is empty.")
    return text + "\n"


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: dict[int, str]
    vocab_size: int

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[t] for t in tokens)


def build_vocab(text: str) -> Vocab:
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return Vocab(stoi=stoi, itos=itos, vocab_size=len(chars))


def make_splits(text: str, vocab: Vocab) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.tensor(vocab.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    return data[:split], data[split:]


def get_batch(
    source: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(len(source) - block_size - 1, (batch_size,))
    x = torch.stack([source[i : i + block_size] for i in starts])
    y = torch.stack([source[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: nn.Module,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: str,
    eval_batches: int,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split_name, source in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_batches)
        for k in range(eval_batches):
            xb, yb = get_batch(source, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split_name] = losses.mean().item()
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        weights = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        weights = weights.masked_fill(self.tril[: x.size(1), : x.size(1)] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        n_embd: int,
        block_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        head_size = n_embd // num_heads
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return self.dropout(out)


class FeedForward(nn.Module):
    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    def __init__(
        self,
        n_embd: int,
        num_heads: int,
        block_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.sa = MultiHeadAttention(num_heads, n_embd, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyTransformerLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        n_embd: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(
            *[
                Block(n_embd, num_heads, block_size, dropout)
                for _ in range(num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, time = idx.shape
        token_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(time, device=idx.device))
        x = token_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            batch, time, channels = logits.shape
            logits = logits.view(batch * time, channels)
            targets = targets.view(batch * time)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a tiny transformer with checkpoints and resumable runs."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--checkpoint-path", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--sample-tokens", type=int, default=250)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--save-every-eval", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def checkpoint_payload(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    vocab: Vocab,
    step: int,
    best_val_loss: float,
) -> dict:
    # A useful checkpoint needs more than model weights.
    # We also save optimizer state and the text vocabulary so a later run can
    # resume training and decode samples correctly.
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": {
            "vocab_size": vocab.vocab_size,
            "block_size": args.block_size,
            "n_embd": args.n_embd,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        "stoi": vocab.stoi,
        "itos": vocab.itos,
        "data_path": str(args.data_path),
    }


def save_checkpoint(payload: dict, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)


def print_sample(model: TinyTransformerLanguageModel, vocab: Vocab, device: str, sample_tokens: int) -> None:
    context = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(context, max_new_tokens=sample_tokens)[0].tolist()
    print("\n--- sample ---\n")
    print(vocab.decode(generated))


def main() -> None:
    args = parse_args()
    text = load_text(args.data_path)
    vocab = build_vocab(text)
    train_data, val_data = make_splits(text, vocab)

    model = TinyTransformerLanguageModel(
        vocab_size=vocab.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_step = 0
    best_val_loss = float("inf")

    if args.resume and args.checkpoint_path.exists():
        checkpoint = torch.load(args.checkpoint_path, map_location=args.device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = checkpoint["step"] + 1
        best_val_loss = checkpoint["best_val_loss"]
        print(f"resumed from: {args.checkpoint_path}")
        print(f"resume step: {start_step}")
        print(f"best val loss so far: {best_val_loss:.4f}")

    print(f"device: {args.device}")
    print(f"data path: {args.data_path}")
    print(f"train tokens: {len(train_data)}")
    print(f"val tokens: {len(val_data)}")
    print(f"vocab size: {vocab.vocab_size}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"uniform-loss baseline: {math.log(vocab.vocab_size):.4f}")

    for step in range(start_step, start_step + args.steps + 1):
        if step % args.eval_interval == 0:
            losses = estimate_loss(
                model,
                train_data,
                val_data,
                args.block_size,
                args.batch_size,
                args.device,
                args.eval_batches,
            )
            print(
                f"step {step:4d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | best val {best_val_loss:.4f}"
            )

            improved = losses["val"] < best_val_loss
            if improved:
                best_val_loss = losses["val"]
                save_checkpoint(
                    checkpoint_payload(
                        model, optimizer, args, vocab, step, best_val_loss
                    ),
                    args.checkpoint_path,
                )
                print(f"saved best checkpoint to: {args.checkpoint_path}")
            elif args.save_every_eval:
                save_checkpoint(
                    checkpoint_payload(
                        model, optimizer, args, vocab, step, best_val_loss
                    ),
                    args.checkpoint_path,
                )
                print(f"saved checkpoint to: {args.checkpoint_path}")

            print_sample(model, vocab, args.device, min(120, args.sample_tokens))

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, args.device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    print("\ntraining finished.")
    print(f"best checkpoint: {args.checkpoint_path}")
    print_sample(model, vocab, args.device, args.sample_tokens)


if __name__ == "__main__":
    main()
