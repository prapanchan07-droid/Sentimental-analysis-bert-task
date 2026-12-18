"""Text validation, light normalisation, BERT tokenisation and batching.

No stemming or stop-word removal: BERT uses the surrounding words (including
"not", "but", ...) to work out meaning.
"""
import html
import random
import re

import torch
from torch.utils.data import Dataset, Sampler

from config import MAX_LENGTH

_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_MENTION = re.compile(r"(?<!\w)@\w+")
_SPACE = re.compile(r"\s+")


def is_valid_text(text) -> bool:
    """True for a string that still has content after cleaning."""
    return isinstance(text, str) and bool(clean_text(text))


def clean_text(text) -> str:
    """Normalise a tweet the way TweetEval does (@user, http) and tidy spaces.

    Missing or non-string values become an empty string.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _URL.sub("http", text)
    text = _MENTION.sub("@user", text)
    return _SPACE.sub(" ", text).strip()


def encode_texts(tokenizer, texts, max_length: int = MAX_LENGTH):
    """Tokenise to padded/truncated tensors: input_ids and attention_mask."""
    return tokenizer(
        [clean_text(t) for t in texts],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


class TweetDataset(Dataset):
    """Pre-tokenised examples; padding happens per batch in `make_collate`."""

    def __init__(self, texts, labels, tokenizer, max_length: int = MAX_LENGTH):
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")
        enc = tokenizer(
            [clean_text(t) for t in texts], truncation=True, max_length=max_length
        )
        self.input_ids = enc["input_ids"]
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return self.input_ids[i], self.labels[i]


def make_collate(pad_token_id: int):
    """Pad each batch to its own longest sequence (much faster on CPU)."""

    def collate(batch):
        width = max(len(ids) for ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, (ids, _) in enumerate(batch):
            input_ids[row, : len(ids)] = torch.tensor(ids)
            mask[row, : len(ids)] = 1
        labels = torch.tensor([y for _, y in batch], dtype=torch.long)
        return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}

    return collate


class LengthGroupedSampler(Sampler):
    """Shuffle, then batch examples of similar length to reduce padding."""

    def __init__(self, lengths, batch_size: int, seed: int = 0, pool: int = 50):
        self.lengths, self.batch_size, self.seed, self.pool = lengths, batch_size, seed, pool
        self.epoch = 0

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        order = list(range(len(self.lengths)))
        rng.shuffle(order)
        span = self.batch_size * self.pool
        batches = []
        for start in range(0, len(order), span):
            chunk = sorted(order[start : start + span], key=self.lengths.__getitem__)
            batches += [chunk[i : i + self.batch_size] for i in range(0, len(chunk), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)
