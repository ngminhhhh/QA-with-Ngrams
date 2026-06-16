import argparse
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.language_model import TOKEN_RE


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


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--model-path")
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--max-lines", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--download", action="store_true")
    return parser


def load_wikitext():
    from datasets import Dataset

    return {
        split: Dataset.from_file(str(DATA_DIR / f"wikitext-{split}.arrow"))
        for split in ("validation", "test")
    }


def get_texts(dataset, split):
    texts = [
        row["text"]
        for row in dataset[split]
        if row["text"].strip()
    ]
    return texts


def resolve_local_snapshot(model_name):
    cache_name = f"models--{model_name.replace('/', '--')}"
    model_cache_dir = CACHE_DIR / cache_name
    refs_main = model_cache_dir / "refs" / "main"
    snapshots_dir = model_cache_dir / "snapshots"

    if refs_main.exists():
        snapshot_name = refs_main.read_text().strip()
        snapshot_path = snapshots_dir / snapshot_name
        if snapshot_path.exists():
            return snapshot_path

    if snapshots_dir.exists():
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshots:
            return snapshots[-1]

    return None


def resolve_model_source(model_name, model_path, local_files_only):
    if model_path:
        return Path(model_path)
    if not local_files_only:
        return model_name

    direct_path = Path(model_name)
    if direct_path.exists():
        return direct_path

    snapshot_path = resolve_local_snapshot(model_name)
    if snapshot_path is not None:
        return snapshot_path

    raise FileNotFoundError(
        f"Local model cache not found for {model_name!r}. "
        "Run with --download once, or pass --model-path to a local model directory."
    )


def get_context_length(model):
    return getattr(
        model.config,
        "n_positions",
        getattr(model.config, "max_position_embeddings", None),
    )


def ngram_tokens(text):
    return TOKEN_RE.findall(text.lower())


def token_fragments(tokens):
    fragments = []
    previous = None
    no_space_before = set(".,!?;:%)]}")
    no_space_after = set("([{")

    for token in tokens:
        if (
            previous is None
            or token in no_space_before
            or token == "'"
            or previous in no_space_after
        ):
            separator = ""
        else:
            separator = " "

        fragments.append(separator + token)
        previous = token

    return fragments


def encode_line_for_ngram_scale(tokenizer, text):
    tokens = ngram_tokens(text)
    if not tokens:
        return None

    normalized_text = "".join(token_fragments(tokens))
    token_ids = [tokenizer.eos_token_id]
    token_ids.extend(tokenizer.encode(normalized_text, add_special_tokens=False))
    token_ids.append(tokenizer.eos_token_id)

    return torch.tensor(token_ids, dtype=torch.long), len(tokens) + 1


def perplexity(model, tokenizer, texts, device, stride, batch_size, progress_every, split):
    max_length = get_context_length(model)
    if max_length is None:
        raise ValueError("Could not determine model context length.")
    if stride <= 0 or stride >= max_length:
        raise ValueError(f"stride must be between 1 and {max_length - 1}.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    nll_sum = 0.0
    prediction_count = 0
    windows = []

    for text in texts:
        encoded = encode_line_for_ngram_scale(tokenizer, text)
        if encoded is None:
            continue

        input_ids, line_predictions = encoded
        prediction_count += line_predictions

        for target_start in range(1, input_ids.size(0), stride):
            target_end = min(target_start + stride, input_ids.size(0))
            begin = max(target_end - max_length, 0)
            window_ids = input_ids[begin:target_end]
            window_labels = window_ids.clone()
            window_labels[: target_start - begin] = -100
            windows.append((window_ids, window_labels))

            if target_end == input_ids.size(0):
                break

    windows.sort(key=lambda item: item[0].size(0))

    print(f"{split}_chunks={len(windows)}", flush=True)

    for start in range(0, len(windows), batch_size):
        batch_windows = windows[start : start + batch_size]
        batch_length = max(window_ids.size(0) for window_ids, _ in batch_windows)
        batch = torch.full(
            (len(batch_windows), batch_length),
            tokenizer.eos_token_id,
            dtype=torch.long,
        )
        labels = torch.full(
            (len(batch_windows), batch_length),
            -100,
            dtype=torch.long,
        )
        attention_mask = torch.zeros((len(batch_windows), batch_length), dtype=torch.long)

        for row, (window_ids, window_labels) in enumerate(batch_windows):
            length = window_ids.size(0)
            batch[row, :length] = window_ids
            labels[row, :length] = window_labels
            attention_mask[row, :length] = 1

        batch = batch.to(device)
        labels = labels.to(device)
        attention_mask = attention_mask.to(device)
        label_count = (labels[:, 1:] != -100).sum().item()

        with torch.no_grad():
            loss = model(batch, attention_mask=attention_mask, labels=labels).loss

        nll_sum += loss.item() * label_count

        done = min(start + batch_size, len(windows))
        batch_number = start // batch_size + 1
        if progress_every > 0 and (
            batch_number % progress_every == 0 or done == len(windows)
        ):
            print(f"{split}_progress={done}/{len(windows)}", flush=True)

    if prediction_count == 0:
        return float("inf")

    return math.exp(nll_sum / prediction_count)


def main():
    args = build_parser().parse_args()
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    dataset = load_wikitext()
    validation_texts = get_texts(dataset, "validation")
    test_texts = get_texts(dataset, "test")
    if args.max_lines:
        validation_texts = validation_texts[: args.max_lines]
        test_texts = test_texts[: args.max_lines]
    local_files_only = not args.download
    model_source = resolve_model_source(
        args.model_name,
        args.model_path,
        local_files_only,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_source,
        cache_dir=str(CACHE_DIR),
        local_files_only=local_files_only,
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        cache_dir=str(CACHE_DIR),
        local_files_only=local_files_only,
    ).to(device)
    model.eval()

    print(f"dataset={DATASET_NAME}/{DATASET_CONFIG}", flush=True)
    print(f"source={DATASET_SOURCE}", flush=True)
    print(f"data_dir={DATA_DIR}", flush=True)
    print(f"model={args.model_name}", flush=True)
    print(f"model_source={model_source}", flush=True)
    print(f"device={device}", flush=True)
    print(f"stride={args.stride}", flush=True)
    print(f"batch_size={args.batch_size}", flush=True)
    print(f"validation_lines={len(validation_texts)}", flush=True)
    print(f"test_lines={len(test_texts)}", flush=True)

    validation_perplexity = perplexity(
        model,
        tokenizer,
        validation_texts,
        device,
        args.stride,
        args.batch_size,
        args.progress_every,
        "validation",
    )
    test_perplexity = perplexity(
        model,
        tokenizer,
        test_texts,
        device,
        args.stride,
        args.batch_size,
        args.progress_every,
        "test",
    )

    print(f"validation_perplexity={validation_perplexity}", flush=True)
    print(f"test_perplexity={test_perplexity}", flush=True)
    print(f"score={test_perplexity}", flush=True)


if __name__ == "__main__":
    main()
