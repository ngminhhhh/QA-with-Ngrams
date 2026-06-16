import argparse
from collections import Counter, defaultdict
from pathlib import Path

from model.language_model import NGramLanguageModel


DATASET_NAME = "wikitext"
DATASET_SOURCE = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-v1"
CACHE_DIR = Path(__file__).resolve().parent
DATA_DIR = (
    CACHE_DIR
    / "Salesforce___wikitext"
    / DATASET_CONFIG
    / "0.0.0"
    / "b08601e04326c79dfdd32d625aee71d232d685c3"
)
WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, choices=range(1, 11), help="n in n-gram model.")
    return parser


def load_wikitext():
    from datasets import Dataset

    return {
        split: Dataset.from_file(str(DATA_DIR / f"wikitext-{split}.arrow"))
        for split in ("train", "validation", "test")
    }


def main():
    args = build_parser().parse_args()

    dataset = load_wikitext()
    train_texts = [
        row["text"]
        for row in dataset["train"]
        if row["text"].strip()
    ]

    WEIGHTS_DIR.mkdir(exist_ok=True)
    n_values = [args.n] if args.n else range(1, 11)

    print(f"dataset={DATASET_NAME}/{DATASET_CONFIG}", flush=True)
    print(f"source={DATASET_SOURCE}", flush=True)
    print(f"cache_dir={CACHE_DIR}", flush=True)
    print(f"data_dir={DATA_DIR}", flush=True)
    print(f"train_lines={len(train_texts)}", flush=True)

    for n in n_values:
        weights_path = WEIGHTS_DIR / f"ngram_{DATASET_CONFIG}_n{n}.pkl"
        print(f"training_n={n}", flush=True)
        model = NGramLanguageModel(n=n)
        model.fit(train_texts)
        unique_ngrams = len(model.ngram_counts)
        model.ngram_counts = Counter()
        model.context_counts = Counter()
        model.next_words = defaultdict(Counter)
        model.save(weights_path)

        print(f"n={model.n}", flush=True)
        print(f"weights_path={weights_path}", flush=True)
        print(f"vocab_size={len(model.vocab)}", flush=True)
        print(f"unique_ngrams={unique_ngrams}", flush=True)

if __name__ == "__main__":
    main()
