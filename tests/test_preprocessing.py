import pandas as pd
import pytest

from src.dataset import clean_train
from src.preprocessing import (LengthGroupedSampler, TweetDataset, clean_text, encode_texts,
                               is_valid_text, make_collate)


def test_clean_text_normalises_urls_mentions_and_entities():
    assert clean_text("  @bob  look &amp; see https://x.co/1 ") == "@user look & see http"
    assert clean_text("mail me@site.com") == "mail me@site.com"


@pytest.mark.parametrize("value", [None, float("nan"), 3, "", "   \n"])
def test_invalid_text(value):
    assert not is_valid_text(value)


def test_encoding_pads_truncates_and_masks(tokenizer):
    enc = encode_texts(tokenizer, ["hi", "word " * 500], max_length=128)
    assert enc["input_ids"].shape == (2, 128) == enc["attention_mask"].shape
    assert enc["attention_mask"][0].sum().item() == 3  # [CLS] hi [SEP]
    assert enc["attention_mask"][1].sum().item() == 128


def test_collate_pads_to_longest_in_batch(tokenizer):
    data = TweetDataset(["good", "this is a longer sentence"], [2, 1], tokenizer)
    batch = make_collate(tokenizer.pad_token_id)([data[0], data[1]])
    assert batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"].shape[1] == len(data.input_ids[1])
    assert batch["input_ids"][0, -1].item() == tokenizer.pad_token_id
    assert batch["labels"].tolist() == [2, 1]


def test_sampler_visits_every_example_once():
    sampler = LengthGroupedSampler([5, 1, 9, 3, 7, 2, 8], batch_size=3)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 3
    assert sorted(i for b in batches for i in b) == list(range(7))


def test_clean_train_drops_blank_and_exact_duplicates():
    frame = pd.DataFrame({"text": ["a", "a", "a", "  ", None], "label": [0, 0, 1, 1, 2]})
    assert clean_train(frame)[["text", "label"]].values.tolist() == [["a", 0], ["a", 1]]
