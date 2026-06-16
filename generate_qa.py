import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

from model.extractive_info import (
    ExtractiveQAConfig,
    build_pipeline,
    flatten_qa_examples,
    load_babi_qa,
    predict_examples,
)
from model.language_model import NGramLanguageModel


PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
NUM_TEST_SAMPLES = 5
MAX_GENERATED_TOKENS = 25
BABI_QA1_LOCATIONS = ("bathroom", "hallway", "kitchen", "garden", "office", "bedroom")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run extractive QA, then feed entity + answer into an n-gram LM."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1,
        choices=range(1, 11),
        help="N-gram order to use. Example: --n 1 for unigram, --n 2 for bigram.",
    )
    return parser


def ngram_weights_path(n):
    return WEIGHTS_DIR / f"ngram_wikitext-2-v1_n{n}.pkl"


def answer_entity(question):
    match = re.search(r"where is ([^?]+)", question.lower())
    if not match:
        return ""
    return match.group(1).strip().capitalize()


def compact_extractive_answer(extractive_answer):
    answer = extractive_answer.strip()
    if not answer:
        return ""

    answer_lower = answer.lower()
    matches = [
        (answer_lower.rfind(location), location)
        for location in BABI_QA1_LOCATIONS
        if location in answer_lower
    ]
    if matches:
        return max(matches)[1]

    return re.sub(r"^the\s+", "", answer, flags=re.IGNORECASE).strip()


def build_ngram_input(question, extractive_answer):
    entity = answer_entity(question)
    answer = compact_extractive_answer(extractive_answer)
    return " ".join(part for part in (entity, answer) if part).strip(), entity, answer


def hydrate_generation_counts(language_model):
    if language_model.next_words:
        return

    language_model.next_words = defaultdict(Counter)
    if not language_model.order_ngram_counts:
        return
    if language_model.n >= len(language_model.order_ngram_counts):
        return

    for ngram, count in language_model.order_ngram_counts[language_model.n].items():
        context = ngram[:-1]
        word = ngram[-1]
        if word != "<s>":
            language_model.next_words[context][word] += count


def load_ngram_model(n):
    weights_path = ngram_weights_path(n)
    if not weights_path.exists():
        raise FileNotFoundError(
            f"N-gram weights not found: {weights_path}. "
            "Run train_lm.py first or choose an existing --n value."
        )

    model = NGramLanguageModel.load(weights_path)
    hydrate_generation_counts(model)
    return model, weights_path


def main():
    args = build_parser().parse_args()

    dataset = load_babi_qa()
    examples = flatten_qa_examples(dataset, "test", limit=NUM_TEST_SAMPLES)

    qa_config = ExtractiveQAConfig(batch_size=NUM_TEST_SAMPLES)
    qa_model = build_pipeline(qa_config, device=-1)
    extractive_rows = predict_examples(qa_model, examples, qa_config)

    ngram_model, _ = load_ngram_model(args.n)

    for index, row in enumerate(extractive_rows, start=1):
        ngram_input, entity, answer = build_ngram_input(
            row["question"],
            row["prediction"],
        )
        ngram_answer = ngram_model.generate(
            ngram_input,
            max_tokens=MAX_GENERATED_TOKENS,
            seed=index,
        )

        print(f"Sample {index}")
        print(f"context={row['context']}")
        print(f"question={row['question']}")
        print(f"entity={entity}")
        print(f"extractive_answer={answer}")
        print(f"ngram_answer={ngram_answer}")
        print()


if __name__ == "__main__":
    main()
