"""Integration: train -> checkpoint -> reload -> predict, on a tiny model."""
import json

import torch

from src.model import load_trained
from src.preprocessing import TweetDataset
from src.train import train


def test_training_saves_a_loadable_best_checkpoint(tmp_path, tiny_model, tokenizer):
    texts = ["love it", "hate it", "it is a table"] * 8
    data = TweetDataset(texts, [2, 0, 1] * 8, tokenizer)
    before = tiny_model.classifier.weight.detach().clone()
    out, hist = tmp_path / "best", tmp_path / "history.json"
    history = train(tiny_model, tokenizer, data, data, epochs=2, batch_size=4, lr=1e-3,
                    output_dir=out, history_path=hist, state_path=tmp_path / "state.pt",
                    device=torch.device("cpu"))
    assert not torch.equal(before, tiny_model.classifier.weight)
    saved = json.loads(hist.read_text())
    assert saved["completed"] and len(saved["epochs"]) == 2
    assert saved["best_epoch"] == history["best_epoch"]
    assert not (tmp_path / "state.pt").exists()
    model, _ = load_trained(out, torch.device("cpu"))
    assert model.config.id2label[2] == "Positive"
