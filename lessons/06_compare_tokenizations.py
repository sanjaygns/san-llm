import argparse
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


torch.manual_seed(42)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "mini_story_corpus.txt"
END_OF_WORD = "</w>"


def load_text(data_path: Path) -> str:
    text = data_path.read_text().strip().lower()
    if not text:
        raise ValueError(f"Dataset at {data_path} is empty.")
    return text


def words_from_text(text: str) -> list[str]:
    return [word for word in text.split() if word]


def word_to_symbols(word: str) -> tuple[str, ...]:
    return tuple(list(word) + [END_OF_WORD])


def merge_pair(symbols: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    merged = []
    i = 0
    while i < len(symbols):
        if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
            merged.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            merged.append(symbols[i])
            i += 1
    return tuple(merged)


@dataclass
class CharacterTokenizer:
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    @classmethod
    def from_text(cls, text: str) -> "CharacterTokenizer":
        chars = sorted(list(set(text)))
        token_to_id = {ch: i for i, ch in enumerate(chars)}
        id_to_token = {i: ch for ch, i in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    def encode(self, text: str) -> list[int]:
        return [self.token_to_id[ch] for ch in text]

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.id_to_token[token_id] for token_id in token_ids)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


@dataclass
class BPETokenizer:
    merges: list[tuple[str, str]]
    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    def encode_word(self, word: str) -> list[str]:
        symbols = word_to_symbols(word.lower())
        for pair in self.merges:
            symbols = merge_pair(symbols, pair)
        return list(symbols)

    def encode(self, text: str) -> list[int]:
        token_ids = []
        for word in words_from_text(text):
            pieces = self.encode_word(word)
            token_ids.extend(self.token_to_id[piece] for piece in pieces)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        pieces = [self.id_to_token[token_id] for token_id in token_ids]
        return "".join(pieces).replace(END_OF_WORD, " ").strip()

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)


def train_bpe(words: list[str], num_merges: int) -> BPETokenizer:
    vocab = Counter(word_to_symbols(word) for word in words)
    merges: list[tuple[str, str]] = []

    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for symbols, freq in vocab.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq

        if not pair_counts:
            break

        best_pair, best_count = pair_counts.most_common(1)[0]
        if best_count < 2:
            break

        merges.append(best_pair)
        updated_vocab = Counter()
        for symbols, freq in vocab.items():
            updated_vocab[merge_pair(symbols, best_pair)] += freq
        vocab = updated_vocab

    final_tokens = sorted({symbol for symbols in vocab for symbol in symbols})
    token_to_id = {token: i for i, token in enumerate(final_tokens)}
    id_to_token = {i: token for token, i in token_to_id.items()}
    return BPETokenizer(merges=merges, token_to_id=token_to_id, id_to_token=id_to_token)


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


def train_experiment(
    name: str,
    tokenizer,
    text: str,
    args: argparse.Namespace,
) -> dict[str, object]:
    encoded = tokenizer.encode(text)
    data = torch.tensor(encoded, dtype=torch.long)
    split = int(0.9 * len(data))
    train_data = data[:split]
    val_data = data[split:]

    model = TinyTransformerLanguageModel(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    print(f"\n=== {name} ===\n")
    print(f"vocab size: {tokenizer.vocab_size}")
    print(f"train tokens: {len(train_data)}")
    print(f"val tokens: {len(val_data)}")
    print(f"uniform-loss baseline: {math.log(tokenizer.vocab_size):.4f}")

    final_losses = {"train": float("nan"), "val": float("nan")}
    for step in range(args.steps + 1):
        if step % args.eval_interval == 0:
            final_losses = estimate_loss(
                model,
                train_data,
                val_data,
                args.block_size,
                args.batch_size,
                args.device,
                args.eval_batches,
            )
            print(
                f"step {step:4d} | train loss {final_losses['train']:.4f} | "
                f"val loss {final_losses['val']:.4f}"
            )

        xb, yb = get_batch(train_data, args.block_size, args.batch_size, args.device)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    context = torch.zeros((1, 1), dtype=torch.long, device=args.device)
    generated = model.generate(context, max_new_tokens=args.sample_tokens)[0].tolist()
    sample_text = tokenizer.decode(generated)

    print("\n--- sample ---\n")
    print(sample_text)

    return {
        "name": name,
        "vocab_size": tokenizer.vocab_size,
        "train_tokens": len(train_data),
        "val_tokens": len(val_data),
        "train_loss": final_losses["train"],
        "val_loss": final_losses["val"],
        "sample": sample_text,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare character-level and subword-level transformer training."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--num-merges", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--block-size", type=int, default=24)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--eval-interval", type=int, default=40)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--sample-tokens", type=int, default=80)
    parser.add_argument("--n-embd", type=int, default=32)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = load_text(args.data_path)

    char_tokenizer = CharacterTokenizer.from_text(text)
    subword_tokenizer = train_bpe(words_from_text(text), args.num_merges)

    print(f"data path: {args.data_path}")
    print(f"characters in corpus: {len(text)}")
    print(f"words in corpus: {len(words_from_text(text))}")
    print(
        "comparison goal: keep the transformer architecture fixed and change only "
        "the tokenization scheme."
    )

    char_result = train_experiment("character tokenizer", char_tokenizer, text, args)
    subword_result = train_experiment("subword tokenizer", subword_tokenizer, text, args)

    print("\n=== summary ===\n")
    print(
        f"character tokens: train={char_result['train_tokens']}, "
        f"val={char_result['val_tokens']}, vocab={char_result['vocab_size']}, "
        f"val_loss={char_result['val_loss']:.4f}"
    )
    print(
        f"subword tokens:   train={subword_result['train_tokens']}, "
        f"val={subword_result['val_tokens']}, vocab={subword_result['vocab_size']}, "
        f"val_loss={subword_result['val_loss']:.4f}"
    )
    print(
        "reading tip: subwords usually shorten sequences but increase vocabulary size. "
        "The best tradeoff depends on the dataset and training budget."
    )


if __name__ == "__main__":
    main()
