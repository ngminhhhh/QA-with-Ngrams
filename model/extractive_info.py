import argparse
import collections
import re
import string
from dataclasses import dataclass
from pathlib import Path


DATASET_NAME = "facebook/babi_qa"
DATASET_CONFIG = "en-valid-10k-qa1"
SPLITS = ("train", "validation", "test")
SPLIT_LABELS = {"train": "train", "validation": "val", "test": "test"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT
PARQUET_CACHE_DIR = PROJECT_ROOT / "parquet"
PARQUET_BASE_URL = (
    f"https://huggingface.co/datasets/{DATASET_NAME}"
    f"/resolve/refs%2Fconvert%2Fparquet/{DATASET_CONFIG}"
)
DATA_FILES = {
    split: f"{PARQUET_BASE_URL}/{split}/0000.parquet"
    for split in SPLITS
}


@dataclass(frozen=True)
class ExtractiveQAConfig:
    model_name: str = "deepset/tinyroberta-squad2"
    batch_size: int = 96
    n_epochs: int = 4
    base_lm_model: str = "deepset/tinyroberta-squad2-step1"
    max_seq_len: int = 384
    learning_rate: float = 3e-5
    lr_schedule: str = "LinearWarmup"
    warmup_proportion: float = 0.2
    doc_stride: int = 128
    max_query_length: int = 64
    distillation_loss_weight: float = 0.75
    temperature: float = 1.5
    teacher: str = "deepset/roberta-large-squad2"
    max_answer_len: int = 30


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run zero-shot extractive QA on facebook/babi_qa qa1."
    )
    parser.add_argument("--model-name", default=ExtractiveQAConfig.model_name)
    parser.add_argument(
        "--split",
        choices=(*SPLITS, "all"),
        default="all",
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional max QA examples per split, useful for smoke tests.",
    )
    parser.add_argument("--batch-size", type=int, default=ExtractiveQAConfig.batch_size)
    parser.add_argument("--max-seq-len", type=int, default=ExtractiveQAConfig.max_seq_len)
    parser.add_argument("--doc-stride", type=int, default=ExtractiveQAConfig.doc_stride)
    parser.add_argument(
        "--max-query-length",
        type=int,
        default=ExtractiveQAConfig.max_query_length,
    )
    parser.add_argument(
        "--device",
        type=int,
        default=-1,
        help="Inference device. Use -1 for CPU, 0 for first GPU.",
    )
    return parser


def load_babi_qa():
    cached = _load_cached_arrow_dataset()
    if cached is not None:
        return cached

    from datasets import load_dataset

    return load_dataset(
        "parquet",
        data_files=DATA_FILES,
        cache_dir=str(CACHE_DIR),
    )


def _load_cached_arrow_dataset():
    if not PARQUET_CACHE_DIR.exists():
        return None

    import json
    from datasets import ClassLabel, Dataset, DatasetInfo, Features, Sequence, Value

    features = Features(
        {
            "story": {
                "id": Sequence(Value("string")),
                "type": Sequence(ClassLabel(names=["context", "question"])),
                "text": Sequence(Value("string")),
                "supporting_ids": Sequence(Sequence(Value("string"))),
                "answer": Sequence(Value("string")),
            }
        }
    )
    dataset_info = DatasetInfo(features=features)

    for info_path in PARQUET_CACHE_DIR.glob("**/dataset_info.json"):
        info = json.loads(info_path.read_text())
        splits = info.get("splits", {})
        if not all(split in splits for split in SPLITS):
            continue

        data_dir = info_path.parent
        arrow_files = {
            split: data_dir / f"parquet-{split}.arrow"
            for split in SPLITS
        }
        if all(path.exists() for path in arrow_files.values()):
            try:
                return {
                    split: Dataset.from_file(str(path), info=dataset_info)
                    for split, path in arrow_files.items()
                }
            except ValueError as error:
                if "Feature type 'List' not found" not in str(error):
                    raise

                return {
                    split: _load_arrow_without_metadata(path, dataset_info)
                    for split, path in arrow_files.items()
                }

    return None


def _load_arrow_without_metadata(path, dataset_info):
    import pyarrow as pa
    import pyarrow.ipc as ipc
    from datasets import Dataset

    with pa.memory_map(str(path), "r") as source:
        table = ipc.open_stream(source).read_all().replace_schema_metadata(None)

    return Dataset(table, info=dataset_info)


def _get_question_type(dataset, split):
    try:
        return dataset[split].features["story"]["type"].feature.str2int("question")
    except AttributeError:
        return 1


def flatten_qa_examples(dataset, split, limit=None):
    examples = []
    question_type = _get_question_type(dataset, split)

    for row_id, row in enumerate(dataset[split]):
        story = row["story"]
        context_lines = []

        for line_id, line_type, text, supporting_ids, answer in zip(
            story["id"],
            story["type"],
            story["text"],
            story["supporting_ids"],
            story["answer"],
        ):
            if line_type == question_type:
                examples.append(
                    {
                        "id": f"{split}-{row_id}-{line_id}",
                        "split": split,
                        "row_id": row_id,
                        "line_id": line_id,
                        "context": " ".join(context_lines),
                        "question": text,
                        "answer": answer,
                        "supporting_ids": supporting_ids,
                    }
                )
                if limit is not None and len(examples) >= limit:
                    return examples
            else:
                context_lines.append(text)

    return examples


def build_pipeline(config, device=-1):
    return ExtractiveQAPredictor(config, device=device)


class ExtractiveQAPredictor:
    def __init__(self, config, device=-1):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        if device >= 0 and torch.cuda.is_available():
            self.device = torch.device(f"cuda:{device}")
        else:
            self.device = torch.device("cpu")

        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(config.model_name)
        self.model.to(self.device)
        self.model.eval()

    def __call__(self, inputs):
        predictions = []
        for start in range(0, len(inputs), self.config.batch_size):
            batch = inputs[start : start + self.config.batch_size]
            predictions.extend(self._predict_batch(batch))
        return predictions

    def _predict_batch(self, batch):
        import torch

        questions = [
            item["question"].split()[: self.config.max_query_length]
            for item in batch
        ]
        questions = [" ".join(tokens) for tokens in questions]
        contexts = [item["context"] for item in batch]

        encoded = self.tokenizer(
            questions,
            contexts,
            truncation="only_second",
            max_length=self.config.max_seq_len,
            stride=self.config.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
            return_tensors="pt",
        )
        offset_mapping = encoded.pop("offset_mapping")
        sample_mapping = encoded.pop("overflow_to_sample_mapping")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)

        start_logits = outputs.start_logits.cpu()
        end_logits = outputs.end_logits.cpu()
        input_ids = encoded["input_ids"].cpu()
        predictions = [
            {"answer": "", "score": float("-inf"), "start": None, "end": None}
            for _ in batch
        ]

        for feature_index in range(input_ids.shape[0]):
            sample_index = int(sample_mapping[feature_index])
            context = contexts[sample_index]
            sequence_ids = encoded_sequence_ids(self.tokenizer, encoded, feature_index)
            context_token_indices = [
                token_index
                for token_index, sequence_id in enumerate(sequence_ids)
                if sequence_id == 1
            ]
            if not context_token_indices:
                continue

            start_indexes = torch.topk(
                start_logits[feature_index],
                k=min(20, start_logits.shape[1]),
            ).indices.tolist()
            end_indexes = torch.topk(
                end_logits[feature_index],
                k=min(20, end_logits.shape[1]),
            ).indices.tolist()

            for start_index in start_indexes:
                if start_index not in context_token_indices:
                    continue
                for end_index in end_indexes:
                    if end_index not in context_token_indices:
                        continue
                    if end_index < start_index:
                        continue
                    if end_index - start_index + 1 > self.config.max_answer_len:
                        continue

                    start_char, _ = offset_mapping[feature_index][start_index].tolist()
                    _, end_char = offset_mapping[feature_index][end_index].tolist()
                    if end_char <= start_char:
                        continue

                    score = float(
                        start_logits[feature_index][start_index]
                        + end_logits[feature_index][end_index]
                    )
                    if score > predictions[sample_index]["score"]:
                        predictions[sample_index] = {
                            "answer": context[start_char:end_char],
                            "score": score,
                            "start": int(start_char),
                            "end": int(end_char),
                        }

        for prediction in predictions:
            if prediction["score"] == float("-inf"):
                prediction["score"] = 0.0

        return predictions


def encoded_sequence_ids(tokenizer, encoded, feature_index):
    if hasattr(encoded, "sequence_ids"):
        return encoded.sequence_ids(feature_index)

    token_type_ids = encoded.get("token_type_ids")
    if token_type_ids is None:
        tokens = tokenizer.convert_ids_to_tokens(encoded["input_ids"][feature_index])
        first_sep_seen = False
        sequence_ids = []
        for token in tokens:
            if token in {tokenizer.cls_token, tokenizer.pad_token}:
                sequence_ids.append(None)
            elif token == tokenizer.sep_token:
                sequence_ids.append(None)
                first_sep_seen = True
            else:
                sequence_ids.append(1 if first_sep_seen else 0)
        return sequence_ids

    return [
        int(token_type_id)
        for token_type_id in token_type_ids[feature_index].cpu().tolist()
    ]


def predict_examples(qa_pipeline, examples, config):
    inputs = [
        {
            "question": example["question"],
            "context": example["context"],
        }
        for example in examples
    ]

    if not inputs:
        return []

    predictions = qa_pipeline(inputs)

    return [
        {
            **example,
            "prediction": prediction.get("answer", ""),
            "score": prediction.get("score", 0.0),
            "start": prediction.get("start"),
            "end": prediction.get("end"),
        }
        for example, prediction in zip(examples, predictions)
    ]


def evaluate_predictions(prediction_rows):
    if not prediction_rows:
        return {
            "total": 0,
            "exact_match": 0.0,
            "f1": 0.0,
            "avg_score": 0.0,
        }

    exact_matches = [
        exact_match_score(row["prediction"], row["answer"])
        for row in prediction_rows
    ]
    f1_scores = [
        f1_score(row["prediction"], row["answer"])
        for row in prediction_rows
    ]
    scores = [float(row["score"]) for row in prediction_rows]

    return {
        "total": len(prediction_rows),
        "exact_match": 100.0 * sum(exact_matches) / len(exact_matches),
        "f1": 100.0 * sum(f1_scores) / len(f1_scores),
        "avg_score": sum(scores) / len(scores),
    }


def run_zero_shot(split="all", limit=None, config=None, device=-1):
    config = config or ExtractiveQAConfig()
    dataset = load_babi_qa()
    qa_pipeline = build_pipeline(config, device=device)
    target_splits = SPLITS if split == "all" else (split,)
    results = {}

    for split_name in target_splits:
        examples = flatten_qa_examples(dataset, split_name, limit=limit)
        predictions = predict_examples(qa_pipeline, examples, config)
        results[split_name] = evaluate_predictions(predictions)

    return results


def normalize_answer(text):
    def remove_articles(value):
        return re.sub(r"\b(a|an|the)\b", " ", value)

    def white_space_fix(value):
        return " ".join(value.split())

    def remove_punc(value):
        exclude = set(string.punctuation)
        return "".join(ch for ch in value if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(text.lower())))


def exact_match_score(prediction, ground_truth):
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction, ground_truth):
    prediction_tokens = normalize_answer(prediction).split()
    ground_truth_tokens = normalize_answer(ground_truth).split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return float(prediction_tokens == ground_truth_tokens)
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def main():
    args = build_parser().parse_args()
    config = ExtractiveQAConfig(
        model_name=args.model_name,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        doc_stride=args.doc_stride,
        max_query_length=args.max_query_length,
    )
    dataset = load_babi_qa()
    qa_pipeline = build_pipeline(config, device=args.device)
    target_splits = SPLITS if args.split == "all" else (args.split,)

    print(f"dataset={DATASET_NAME}/{DATASET_CONFIG}", flush=True)
    print(f"model_name={config.model_name}", flush=True)
    print(f"mode=zero_shot", flush=True)
    print(f"batch_size={config.batch_size}", flush=True)
    print(f"max_seq_len={config.max_seq_len}", flush=True)
    print(f"doc_stride={config.doc_stride}", flush=True)
    print(f"max_query_length={config.max_query_length}", flush=True)
    print("fine_tuning=disabled", flush=True)
    print(
        "unused_finetune_hyperparams="
        f"n_epochs:{config.n_epochs},"
        f"learning_rate:{config.learning_rate},"
        f"lr_schedule:{config.lr_schedule},"
        f"warmup_proportion:{config.warmup_proportion},"
        f"distillation_loss_weight:{config.distillation_loss_weight},"
        f"temperature:{config.temperature},"
        f"teacher:{config.teacher},"
        f"base_lm_model:{config.base_lm_model}",
        flush=True,
    )

    for split in target_splits:
        examples = flatten_qa_examples(dataset, split, limit=args.limit)
        predictions = predict_examples(qa_pipeline, examples, config)
        metrics = evaluate_predictions(predictions)
        label = SPLIT_LABELS[split]

        print(f"split={label}", flush=True)
        print(f"num_examples={metrics['total']}", flush=True)
        print(f"exact_match={metrics['exact_match']:.4f}", flush=True)
        print(f"f1={metrics['f1']:.4f}", flush=True)
        print(f"avg_score={metrics['avg_score']:.6f}", flush=True)


if __name__ == "__main__":
    main()
