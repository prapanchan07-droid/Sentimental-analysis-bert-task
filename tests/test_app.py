"""Every page renders without an exception; the analyzer works end to end."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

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
