import math
import pickle
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class NGramLanguageModel:
    def __init__(self, n, alpha=0.4, unk_cutoff=1):
        if n < 1:
            raise ValueError("n must be >= 1")

        self.n = n
        self.alpha = alpha
        self.unk_cutoff = unk_cutoff
        self.ngram_counts = Counter()
        self.context_counts = Counter()
        self.next_words = defaultdict(Counter)
        self.vocab = set()
        self.order_ngram_counts = [Counter() for _ in range(n + 1)]
        self.order_context_counts = [Counter() for _ in range(n + 1)]
        self.total_unigrams = 0

    def fit(self, texts):
        texts = list(texts)
        token_counts = Counter()

        for line in texts:
            token_counts.update(self.tokenize(line))

        self.vocab = {
            token
            for token, count in token_counts.items()
            if count > self.unk_cutoff
        }
        self.vocab.add("<unk>")
        self.vocab.add("</s>")

        for line in texts:
            tokens = self._line_to_training_tokens(line)
            if len(tokens) < self.n:
                continue

            self._count_all_orders(tokens)

            for context, word, ngram in self._iter_ngrams(tokens):
                self.ngram_counts[ngram] += 1
                self.context_counts[context] += 1
                self.next_words[context][word] += 1

        return self

    def tokenize(self, text):
        return TOKEN_RE.findall(text.lower())

    def probability(self, word, context=None):
        return self.stupid_backoff_score(word, context)

    def stupid_backoff_score(self, word, context=None):
        context = context or []
        if isinstance(context, str):
            context = self.tokenize(context)

        context = [self._normalize_token(token) for token in context]
        word = self._normalize_token(word.lower())
        context = tuple(context[-(self.n - 1) :])
        if self.n == 1:
            context = ()

        return self._stupid_backoff_ngram_score(context + (word,))

    def sentence_log_probability(self, text):
        tokens = self._line_to_training_tokens(text)
        if len(tokens) < self.n:
            return float("-inf")

        log_prob = 0.0
        for _, _, ngram in self._iter_ngrams(tokens):
            score = self._stupid_backoff_ngram_score(ngram)
            if score == 0.0:
                return float("-inf")
            log_prob += math.log(score)

        return log_prob

    def perplexity(self, texts):
        total_log_prob = 0.0
        total_predictions = 0

        for line in texts:
            tokens = self._line_to_training_tokens(line)
            if len(tokens) < self.n:
                continue

            for _, _, ngram in self._iter_ngrams(tokens):
                score = self._stupid_backoff_ngram_score(ngram)
                if score == 0.0:
                    return float("inf")

                total_log_prob += math.log(score)
                total_predictions += 1

        if total_predictions == 0:
            return float("inf")

        return math.exp(-total_log_prob / total_predictions)

    def generate(self, prompt="", max_tokens=30, seed=None):
        rng = random.Random(seed)
        prompt_tokens = self.tokenize(prompt)

        if self.n == 1:
            context = ()
            generated = prompt_tokens[:]
        else:
            context_tokens = (["<s>"] * (self.n - 1) + prompt_tokens)[-(self.n - 1) :]
            context = tuple(context_tokens)
            generated = prompt_tokens[:]

        for _ in range(max_tokens):
            candidates = self.next_words.get(context)
            if not candidates:
                break

            words, weights = zip(*candidates.items())
            next_word = rng.choices(words, weights=weights, k=1)[0]
            if next_word == "</s>":
                break

            generated.append(next_word)
            if self.n > 1:
                context = tuple((list(context) + [next_word])[-(self.n - 1) :])

        return detokenize(generated)

    def save(self, path):
        with Path(path).open("wb") as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        with Path(path).open("rb") as file:
            return pickle.load(file)

    def _line_to_training_tokens(self, line):
        tokens = [self._normalize_token(token) for token in self.tokenize(line)]
        if not tokens:
            return []

        if self.n == 1:
            return tokens + ["</s>"]

        return ["<s>"] * (self.n - 1) + tokens + ["</s>"]

    def _iter_ngrams(self, tokens):
        for i in range(len(tokens) - self.n + 1):
            ngram = tuple(tokens[i : i + self.n])
            context = ngram[:-1]
            word = ngram[-1]
            yield context, word, ngram

    def _count_all_orders(self, tokens):
        for order in range(1, self.n + 1):
            if len(tokens) < order:
                continue

            for i in range(len(tokens) - order + 1):
                ngram = tuple(tokens[i : i + order])
                if ngram[-1] == "<s>":
                    continue

                self.order_ngram_counts[order][ngram] += 1

                if order == 1:
                    self.total_unigrams += 1
                else:
                    self.order_context_counts[order][ngram[:-1]] += 1

    def _stupid_backoff_ngram_score(self, ngram):
        order = len(ngram)

        if order == 1:
            if self.total_unigrams == 0:
                return 0.0
            return self.order_ngram_counts[1].get(ngram, 0) / self.total_unigrams

        ngram_count = self.order_ngram_counts[order].get(ngram, 0)
        context_count = self.order_context_counts[order].get(ngram[:-1], 0)
        if ngram_count > 0 and context_count > 0:
            return ngram_count / context_count

        return self.alpha * self._stupid_backoff_ngram_score(ngram[1:])

    def _normalize_token(self, token):
        if not self.vocab or token in self.vocab or token == "<s>":
            return token
        return "<unk>"


def detokenize(tokens):
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:%)\]\}])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    return text
