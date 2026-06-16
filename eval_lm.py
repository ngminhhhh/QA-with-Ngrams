import argparse
import gc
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


def get_texts(dataset, split):
    return [
        row["text"]
        for row in dataset[split]
        if row["text"].strip()
    ]


def main():
    args = build_parser().parse_args()
    dataset = load_wikitext()

    validation_texts = get_texts(dataset, "validation")
    test_texts = get_texts(dataset, "test")
    n_values = [args.n] if args.n else range(1, 11)
    best_score = float("inf")
    best_n = None

    print(f"dataset={DATASET_NAME}/{DATASET_CONFIG}", flush=True)
    print(f"source={DATASET_SOURCE}", flush=True)
    print(f"cache_dir={CACHE_DIR}", flush=True)
    print(f"data_dir={DATA_DIR}", flush=True)
    print(f"validation_lines={len(validation_texts)}", flush=True)
    print(f"test_lines={len(test_texts)}", flush=True)

    for n in n_values:
        weights_path = WEIGHTS_DIR / f"ngram_{DATASET_CONFIG}_n{n}.pkl"
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Model weights not found: {weights_path}. Run `python3 train.py` first."
            )

        model = NGramLanguageModel.load(weights_path)
        validation_perplexity = model.perplexity(validation_texts)
        test_perplexity = model.perplexity(test_texts)

        if test_perplexity < best_score:
            best_score = test_perplexity
            best_n = model.n

        print(f"n={model.n}", flush=True)
        print(f"weights_path={weights_path}", flush=True)
        print(f"validation_perplexity={validation_perplexity}", flush=True)
        print(f"test_perplexity={test_perplexity}", flush=True)

        del model
        gc.collect()

    print(f"best_n={best_n}", flush=True)
    print(f"score={best_score}", flush=True)


if __name__ == "__main__":
    main()
