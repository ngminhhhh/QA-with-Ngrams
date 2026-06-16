import argparse
from pathlib import Path

from model.extractive_info import DATA_FILES, DATASET_CONFIG, DATASET_NAME, SPLITS


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_EXTRACTIVE_MODEL = "deepset/tinyroberta-squad2"
DEFAULT_NGRAM_WEIGHTS = PROJECT_ROOT / "weights" / "ngram_wikitext-2-v1_n1.pkl"


def build_parser():
    parser = argparse.ArgumentParser(
        description="Download the minimal assets required for the bAbI QA experiments."
    )
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--model-name", default=DEFAULT_EXTRACTIVE_MODEL)
    parser.add_argument(
        "--cache-dir",
        default=str(PROJECT_ROOT),
        help="Dataset cache directory. Model cache uses the default Hugging Face cache.",
    )
    return parser


def download_dataset(cache_dir):
    from datasets import load_dataset

    dataset = load_dataset(
        "parquet",
        data_files=DATA_FILES,
        cache_dir=cache_dir,
    )
    print(f"dataset={DATASET_NAME}/{DATASET_CONFIG}")
    for split in SPLITS:
        print(f"{split}_story_rows={len(dataset[split])}")
    return dataset


def download_extractive_model(model_name):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    print(f"extractive_model={model_name}")
    print(f"tokenizer_class={tokenizer.__class__.__name__}")
    print(f"model_class={model.__class__.__name__}")


def check_ngram_weights():
    if DEFAULT_NGRAM_WEIGHTS.exists():
        print(f"ngram_weights={DEFAULT_NGRAM_WEIGHTS}")
        return

    print(
        "ngram_weights_missing="
        f"{DEFAULT_NGRAM_WEIGHTS}. "
        "This repository expects prebuilt n-gram weights in weights/."
    )


def main():
    args = build_parser().parse_args()

    if not args.skip_dataset:
        download_dataset(args.cache_dir)

    if not args.skip_model:
        download_extractive_model(args.model_name)

    check_ngram_weights()
    print("setup_complete=true")


if __name__ == "__main__":
    main()
