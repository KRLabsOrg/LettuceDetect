"""Tests for the RAGAS baseline script: a sample RAGAS cannot score must not get a label."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

THRESHOLDS = ["threshold_0.4", "threshold_0.5", "threshold_0.6", "threshold_0.7"]


def load_ragas_baseline(monkeypatch, score) -> ModuleType:
    """Load scripts/ragas_baseline.py with RAGAS and LangChain replaced by small fakes.

    ``score`` is returned by ``Faithfulness.single_turn_score``; if it is an exception it is raised.
    """

    def single_turn_score(_sample):
        if isinstance(score, Exception):
            raise score
        return score

    fakes = {
        "langchain_community": ModuleType("langchain_community"),
        "langchain_community.chat_models": SimpleNamespace(ChatOpenAI=object),
        "ragas": ModuleType("ragas"),
        "ragas.dataset_schema": SimpleNamespace(SingleTurnSample=lambda **kwargs: kwargs),
        "ragas.llms": SimpleNamespace(LangchainLLMWrapper=object),
        "ragas.metrics": SimpleNamespace(
            Faithfulness=lambda llm: SimpleNamespace(single_turn_score=single_turn_score)
        ),
    }
    for name, fake in fakes.items():
        monkeypatch.setitem(sys.modules, name, fake)

    script = Path(__file__).parents[1] / "scripts" / "ragas_baseline.py"
    spec = importlib.util.spec_from_file_location("ragas_baseline", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def make_sample() -> SimpleNamespace:
    return SimpleNamespace(
        task_type="QA",
        prompt="Question: who? : some context",
        answer="an answer",
        split="test",
        dataset="ragtruth",
        language="en",
    )


def baseline_label(monkeypatch, score) -> dict:
    module = load_ragas_baseline(monkeypatch, score)
    return module.create_sample_baseline(make_sample(), llm=None).labels[0]


def test_scored_sample_is_thresholded(monkeypatch):
    label = baseline_label(monkeypatch, 0.55)

    assert label["faithfulness"] == pytest.approx(0.55)
    assert [label[t] for t in THRESHOLDS] == [0, 0, 1, 1]
    assert "error" not in label


@pytest.mark.parametrize("score", [float("nan"), None, float("inf")])
def test_unusable_score_gets_no_label(monkeypatch, score):
    label = baseline_label(monkeypatch, score)

    assert label["faithfulness"] is None
    assert [label[t] for t in THRESHOLDS] == [None] * 4
    assert "no usable faithfulness" in label["error"]


def test_ragas_failure_gets_no_label_instead_of_crashing(monkeypatch):
    label = baseline_label(monkeypatch, ValueError("judge output was not JSON"))

    assert label["faithfulness"] is None
    assert [label[t] for t in THRESHOLDS] == [None] * 4
    assert label["error"] == "ValueError: judge output was not JSON"
