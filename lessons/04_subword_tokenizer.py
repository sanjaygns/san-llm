import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "tiny_corpus.txt"
END_OF_WORD = "</w>"


def load_text(data_path: Path) -> str:
    text = data_path.read_text().strip().lower()
    if not text:
        raise ValueError(f"Dataset at {data_path} is empty.")
    return text


def words_from_text(text: str) -> list[str]:
    # For this educational tokenizer we keep preprocessing deliberately simple.
    return [word for word in text.split() if word]


def word_to_symbols(word: str) -> tuple[str, ...]:
    # Start from characters and mark the end of each word explicitly.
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
            tokens = self.encode_word(word)
            token_ids.extend(self.token_to_id[token] for token in tokens)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        pieces = [self.id_to_token[token_id] for token_id in token_ids]
        text = "".join(pieces)
        return text.replace(END_OF_WORD, " ").strip()


def train_bpe(
    words: list[str], num_merges: int
) -> tuple[BPETokenizer, list[tuple[tuple[str, str], int]]]:
    # Count how often each word form appears in the dataset.
    vocab = Counter(word_to_symbols(word) for word in words)
    merge_history: list[tuple[tuple[str, str], int]] = []

    for _ in range(num_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()

        # Find the most frequent adjacent symbol pair across the corpus.
        for symbols, freq in vocab.items():
            for i in range(len(symbols) - 1):
                pair_counts[(symbols[i], symbols[i + 1])] += freq

        if not pair_counts:
            break

        best_pair, best_count = pair_counts.most_common(1)[0]
        if best_count < 2:
            break

        merge_history.append((best_pair, best_count))

        # Replace that pair everywhere so the new merged token becomes part of
        # the tokenizer's vocabulary.
        updated_vocab = Counter()
        for symbols, freq in vocab.items():
            updated_vocab[merge_pair(symbols, best_pair)] += freq
        vocab = updated_vocab

    final_tokens = sorted({symbol for symbols in vocab for symbol in symbols})
    token_to_id = {token: i for i, token in enumerate(final_tokens)}
    id_to_token = {i: token for token, i in token_to_id.items()}

    tokenizer = BPETokenizer(
        merges=[pair for pair, _ in merge_history],
        token_to_id=token_to_id,
        id_to_token=id_to_token,
    )
    return tokenizer, merge_history


def compression_report(text: str, tokenizer: BPETokenizer) -> tuple[int, int]:
    char_token_count = len(list(text))
    subword_token_count = len(tokenizer.encode(text))
    return char_token_count, subword_token_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and inspect a tiny BPE-style subword tokenizer."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--num-merges", type=int, default=25)
    parser.add_argument(
        "--demo-text",
        type=str,
        default="tiny language models learn useful patterns",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    text = load_text(args.data_path)
    words = words_from_text(text)
    tokenizer, merge_history = train_bpe(words, args.num_merges)

    print(f"data path: {args.data_path}")
    print(f"training words: {len(words)}")
    print(f"requested merges: {args.num_merges}")
    print(f"completed merges: {len(merge_history)}")
    print(f"final vocab size: {len(tokenizer.token_to_id)}")

    print("\n--- top merges ---\n")
    for pair, count in merge_history[:10]:
        print(f"{pair[0]!r} + {pair[1]!r} -> {pair[0] + pair[1]!r} (count={count})")

    print("\n--- learned tokens ---\n")
    print(sorted(tokenizer.token_to_id.keys())[:40])

    demo_ids = tokenizer.encode(args.demo_text)
    demo_tokens = [tokenizer.id_to_token[token_id] for token_id in demo_ids]
    decoded = tokenizer.decode(demo_ids)

    print("\n--- demo encode/decode ---\n")
    print(f"text:    {args.demo_text}")
    print(f"tokens:  {demo_tokens}")
    print(f"ids:     {demo_ids}")
    print(f"decoded: {decoded}")

    char_count, subword_count = compression_report(text, tokenizer)
    print("\n--- token count comparison ---\n")
    print(f"character-level tokens: {char_count}")
    print(f"subword-level tokens:   {subword_count}")
    print(
        "why this matters: fewer tokens usually means longer chunks of meaning can fit "
        "inside the same context window."
    )


if __name__ == "__main__":
    main()
