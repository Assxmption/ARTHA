"""The sentiment progress label must name the method actually available."""
from __future__ import annotations

import pytest

import app.data.news as news


@pytest.fixture(autouse=True)
def _no_singleton(monkeypatch):
    monkeypatch.setattr(news, "_ensemble", None)


def _installed(present: set[str]):
    return lambda name: name in present


def test_label_vader_only_when_transformers_absent(monkeypatch):
    monkeypatch.setattr(news, "_module_installed", _installed({"vaderSentiment", "torch"}))
    assert not news.finbert_available()
    assert news.sentiment_method_label() == "VADER only"


def test_label_ensemble_when_finbert_deps_present(monkeypatch):
    monkeypatch.setattr(news, "_module_installed",
                        _installed({"vaderSentiment", "torch", "transformers"}))
    assert news.sentiment_method_label() == "FinBERT + VADER ensemble"


def test_label_keyword_fallback_when_nothing_installed(monkeypatch):
    monkeypatch.setattr(news, "_module_installed", _installed(set()))
    assert news.sentiment_method_label() == "keyword fallback"


def test_failed_model_load_downgrades_label(monkeypatch):
    monkeypatch.setattr(news, "_module_installed",
                        _installed({"vaderSentiment", "torch", "transformers"}))
    scorer = news.EnsembleSentimentScorer()
    scorer._finbert._load_failed = True
    monkeypatch.setattr(news, "_ensemble", scorer)
    assert news.sentiment_method_label() == "VADER only"


def test_scorer_skips_import_when_deps_missing(monkeypatch):
    monkeypatch.setattr(news, "_module_installed", _installed({"vaderSentiment"}))
    s = news._FinBERTScorer()
    s._ensure_loaded()
    assert s._load_failed and not s._loaded


def test_crew_progress_uses_label():
    import inspect
    import app.crew.analysis_crew as crew
    src = inspect.getsource(crew)
    assert "sentiment_method_label()" in src
    assert "(FinBERT + VADER ensemble)..." not in src
