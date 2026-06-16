# Language Model & Question Answering

This repository contains two related NLP experiments:

1. Language modeling on WikiText-2 with n-gram models and GPT-2 zero-shot evaluation.
2. Question answering on the Hugging Face `facebook/babi_qa` dataset.

The current experiment uses:

- Language modeling dataset: `Salesforce/wikitext`, config `wikitext-2-v1`
- Local language model: `model.language_model.NGramLanguageModel`
- Prebuilt n-gram weights from `weights/`
- Dataset: `facebook/babi_qa`, config `en-valid-10k-qa1`
- Extractive QA model: `deepset/tinyroberta-squad2`

The code intentionally does not download unused pretrained assets such as GPT-2, the distillation teacher, or the `tinyroberta-squad2-step1` base model, because the current zero-shot experiment does not fine-tune or distill.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Download the minimal dataset and model assets:

```bash
python setup.py
```

This downloads:

- bAbI QA parquet files for `train`, `validation`, and `test`
- `deepset/tinyroberta-squad2` tokenizer and model weights

It only checks that local n-gram weights exist under `weights/`; it does not download language-model weights.

On Windows, Hugging Face may warn about symlinks. That warning is harmless. Caching still works, but may use more disk space.

## Language Modeling

The local language model is implemented in:

```text
model/language_model.py
```

It is an n-gram language model with token-level backoff scoring and text generation. The prebuilt weights are stored under:

```text
weights/
```

The main training script is:

```bash
python train_lm.py --n 2
```

If `--n` is omitted, the script trains n-gram models from 1 to 10:

```bash
python train_lm.py
```

Evaluate the n-gram models on WikiText-2:

```bash
python eval_lm.py --n 2
```

Evaluate GPT-2 zero-shot perplexity on WikiText-2:

```bash
python eval_gpt2.py
```

### WikiText-2 Perplexity

Lower perplexity is better.

| Model | Validation Perplexity | Test Perplexity |
|---|---:|---:|
| Bigram | 132.38 | 117.71 |
| GPT-2 Zero-shot | **72.14** | **65.92** |

GPT-2 was evaluated as a pretrained zero-shot language model with context length 1024 and stride 512 on WikiText-2.

## Dataset EDA

The QA EDA notebook is:

```text
eda_qa.ipynb
```

It loads `facebook/babi_qa` through the Hugging Face auto-converted parquet files because recent `datasets` versions no longer execute legacy dataset scripts.

The selected config is `en-valid-10k-qa1`, with:

- `train`: 1,800 story rows, 9,000 QA pairs
- `validation`: 200 story rows, 1,000 QA pairs
- `test`: 200 story rows, 1,000 QA pairs

Each row contains a `story` object with:

- `id`
- `type`
- `text`
- `supporting_ids`
- `answer`

## Zero-Shot Extractive QA

Run zero-shot evaluation:

```bash
python test_qa.py --split validation
```

Evaluate all splits:

```bash
python test_qa.py
```

Run a quick smoke test:

```bash
python test_qa.py --split validation --limit 10
```

The script uses `AutoTokenizer` and `AutoModelForQuestionAnswering` directly instead of the `transformers` QA pipeline, because some Windows environments do not register the `question-answering` pipeline task.

## QA Generation Experiment

Generate answers for 5 test examples:

```bash
python generate_qa.py
```

The generation flow is:

1. Load QA examples from the `test` split.
2. Use `deepset/tinyroberta-squad2` to extract an answer span.
3. Compact the span for bAbI QA1 location answers.
4. Feed the entity and extracted answer into the local n-gram language model.
5. Print the raw generation and final answer.

Default generation uses unigram weights:

```text
weights/ngram_wikitext-2-v1_n1.pkl
```

The default raw prompt mode sends only entity and answer into the n-gram model:

```text
John hallway
Mary bathroom
Sandra kitchen
```

Run with a different n-gram order:

```bash
python generate_qa.py --lm-weights weights/ngram_wikitext-2-v1_n3.pkl
```

Available prompt modes:

```bash
python generate_qa.py --prompt-mode entity-answer
python generate_qa.py --prompt-mode answer-only
python generate_qa.py --prompt-mode sentence
```

For comparison, `ranked` mode scores fixed answer templates with the n-gram language model:

```bash
python generate_qa.py --generation-mode ranked
```

## Notes

The n-gram language model was trained on WikiText, not bAbI QA. Poor or noisy generations are expected, especially with unigram sampling. This is useful for observing how little structure a unigram model keeps when only entity and answer tokens are provided.
