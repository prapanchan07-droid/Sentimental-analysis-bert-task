import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(config.MODEL_NAME)


@pytest.fixture()
def tiny_model(tokenizer):
    """Very small random BERT: tests the mechanics quickly, not the accuracy."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    torch.manual_seed(0)
    return BertForSequenceClassification(BertConfig(
        vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, num_labels=config.NUM_LABELS,
        id2label=dict(enumerate(config.LABELS)), label2id={l: i for i, l in enumerate(config.LABELS)},
    ))


@pytest.fixture()
def tiny_model_dir(tmp_path, tiny_model, tokenizer):
    path = tmp_path / "tiny"
    tiny_model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path
