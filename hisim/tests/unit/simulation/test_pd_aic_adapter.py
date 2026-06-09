"""Phase 2b.1 — tests for AICPredictorAdapter.

The adapter wraps an `InferTimePredictor` (e.g. AIConfiguratorTimePredictor)
and exposes the simple `predict_prefill_seconds(batch_tokens)` /
`predict_decode_seconds(batch_size, past_kv_length=…)` protocol that
BackendA expects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pytest

from hisim.simulation.pd_aic_adapter import AICPredictorAdapter
from hisim.time_predictor.base import FakeRequest, ScheduleBatch


@dataclass
class _RecordingPredictor:
    """Stand-in for InferTimePredictor that records every call."""
    return_value: float = 0.001
    calls: List[ScheduleBatch] = field(default_factory=list)

    def predict_infer_time(self, batch: ScheduleBatch) -> float:
        self.calls.append(batch)
        return self.return_value


def test_predict_prefill_builds_single_request_batch():
    base = _RecordingPredictor(return_value=0.005)
    adapter = AICPredictorAdapter(base)

    out = adapter.predict_prefill_seconds(512)

    assert out == 0.005
    assert len(base.calls) == 1
    batch = base.calls[0]
    assert batch.batch_size == 1
    assert batch.reqs[0].input_length == 512
    assert batch.reqs[0].past_kv_length == 0
    assert batch.is_prefill()


def test_predict_prefill_batch_builds_multi_request_prefill_batch():
    base = _RecordingPredictor(return_value=0.006)
    adapter = AICPredictorAdapter(base)

    out = adapter.predict_prefill_batch_seconds([64, 128, 256])

    assert out == 0.006
    assert len(base.calls) == 1
    batch = base.calls[0]
    assert batch.batch_size == 3
    assert batch.is_prefill()
    assert [r.input_length for r in batch.reqs] == [64, 128, 256]
    assert [r.past_kv_length for r in batch.reqs] == [0, 0, 0]


def test_predict_prefill_batch_accepts_per_request_past_kv_list():
    base = _RecordingPredictor()
    adapter = AICPredictorAdapter(base)

    adapter.predict_prefill_batch_seconds(
        [64, 128, 256], past_kv_length=[3, 5, 7]
    )

    batch = base.calls[0]
    assert [r.past_kv_length for r in batch.reqs] == [3, 5, 7]


def test_predict_prefill_batch_rejects_mismatched_past_kv_list_length():
    adapter = AICPredictorAdapter(_RecordingPredictor())
    with pytest.raises(ValueError):
        adapter.predict_prefill_batch_seconds([64, 128], past_kv_length=[1])


def test_predict_prefill_batch_rejects_empty_or_non_positive_lengths():
    adapter = AICPredictorAdapter(_RecordingPredictor())
    with pytest.raises(ValueError):
        adapter.predict_prefill_batch_seconds([])
    with pytest.raises(ValueError):
        adapter.predict_prefill_batch_seconds([32, 0])
    with pytest.raises(ValueError):
        adapter.predict_prefill_batch_seconds([32, -1])


def test_predict_decode_builds_decode_batch_with_uniform_past_kv():
    base = _RecordingPredictor(return_value=0.0008)
    adapter = AICPredictorAdapter(base)

    out = adapter.predict_decode_seconds(batch_size=4, past_kv_length=128)

    assert out == 0.0008
    batch = base.calls[0]
    assert batch.batch_size == 4
    assert batch.is_decode()
    assert all(r.input_length == 1 for r in batch.reqs)
    assert [r.past_kv_length for r in batch.reqs] == [128, 128, 128, 128]


def test_predict_decode_accepts_per_request_past_kv_list():
    base = _RecordingPredictor()
    adapter = AICPredictorAdapter(base)

    adapter.predict_decode_seconds(batch_size=3, past_kv_length=[10, 20, 30])

    batch = base.calls[0]
    assert [r.past_kv_length for r in batch.reqs] == [10, 20, 30]


def test_predict_decode_rejects_mismatched_list_length():
    adapter = AICPredictorAdapter(_RecordingPredictor())
    with pytest.raises(ValueError):
        adapter.predict_decode_seconds(batch_size=3, past_kv_length=[10, 20])


def test_predict_decode_default_past_kv_is_zero():
    base = _RecordingPredictor()
    adapter = AICPredictorAdapter(base)
    adapter.predict_decode_seconds(batch_size=2)
    batch = base.calls[0]
    assert [r.past_kv_length for r in batch.reqs] == [0, 0]


def test_predict_prefill_rejects_non_positive_tokens():
    adapter = AICPredictorAdapter(_RecordingPredictor())
    with pytest.raises(ValueError):
        adapter.predict_prefill_seconds(0)
    with pytest.raises(ValueError):
        adapter.predict_prefill_seconds(-5)


def test_predict_decode_rejects_non_positive_batch_size():
    adapter = AICPredictorAdapter(_RecordingPredictor())
    with pytest.raises(ValueError):
        adapter.predict_decode_seconds(batch_size=0)
