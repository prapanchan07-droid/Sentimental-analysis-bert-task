"""Every page renders without an exception; the analyzer works end to end."""
import io
from pathlib import Path

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

import config
from src.model import is_model_available

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "pages").glob("*.py"))


def run(path):
    return AppTest.from_file(str(path), default_timeout=120).run()


def test_there_are_seven_pages():
    assert len(PAGES) == 7


@pytest.mark.parametrize("page", [ROOT / "app.py", *PAGES], ids=lambda p: p.stem.encode("ascii", "ignore").decode())
def test_page_renders(page):
    at = run(page)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.skipif(not is_model_available(), reason="fine-tuned model not trained yet")
def test_analyzer_predicts_and_clears():
    at = run(next(p for p in PAGES if p.name.startswith("2_")))
    at.button[0].click().run()  # positive sample
    next(b for b in at.button if b.label == "Analyze Sentiment").click().run()
    assert any("Positive" in m.value for m in at.metric)
    next(b for b in at.button if b.label == "Clear").click().run()
    assert at.text_area[0].value == "" and not at.metric


@pytest.mark.skipif(is_model_available(), reason="only meaningful before training")
def test_untrained_state_shows_instructions():
    at = run(next(p for p in PAGES if p.name.startswith("2_")))
    assert any("No fine-tuned model" in e.value for e in at.error)


class FakeUpload(io.BytesIO):
    file_id = "test-upload"


def batch_page(monkeypatch, model_dir, content: bytes):
    """AppTest cannot upload files, so replace the uploader with in-memory bytes."""
    monkeypatch.setattr(config, "BEST_MODEL_DIR", model_dir)
    monkeypatch.setattr(streamlit, "file_uploader", lambda *a, **k: FakeUpload(content))
    return run(next(p for p in PAGES if p.name.startswith("3_")))


def test_batch_page_scores_a_csv(monkeypatch, tiny_model_dir):
    at = batch_page(monkeypatch, tiny_model_dir, "id,tweet\n1,great stuff\n2,\n3,caf\u00e9 was bad\n".encode("cp1252"))
    assert at.selectbox[0].value == "tweet"
    at.button[0].click().run()
    assert not at.exception, [e.value for e in at.exception]
    result = at.dataframe[-1].value
    assert len(result) == 3 and "confidence" in result and "prob_neutral" in result
    assert any("no usable text" in w.value for w in at.warning)


@pytest.mark.parametrize("content,message", [(b"", "empty"), (b"text\n", "no data rows")])
def test_batch_page_rejects_bad_files(monkeypatch, tiny_model_dir, content, message):
    at = batch_page(monkeypatch, tiny_model_dir, content)
    assert not at.exception
    assert any(message in e.value for e in at.error)
