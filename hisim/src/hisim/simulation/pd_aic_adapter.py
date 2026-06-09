"""Phase 2b.1 — AICPredictorAdapter.

Adapts a HiSim `InferTimePredictor` (e.g. `AIConfiguratorTimePredictor`)
to the lightweight protocol that `BackendA` expects:

    predict_prefill_seconds(batch_tokens: int) -> float
    predict_decode_seconds(batch_size: int, past_kv_length=...) -> float

This file has zero SGLang imports.  It does not own a predictor — it
borrows one and shapes its ScheduleBatch input.
"""
from __future__ import annotations

from typing import Protocol, Sequence, Union

from hisim.time_predictor.base import FakeRequest, ScheduleBatch


class _PredictorLike(Protocol):
    def predict_infer_time(self, batch: ScheduleBatch) -> float: ...


PastKV = Union[int, Sequence[int]]


class AICPredictorAdapter:
    """Shape ScheduleBatch inputs for an InferTimePredictor."""

    def __init__(self, base: _PredictorLike) -> None:
        self._base = base

    # ------------------------------------------------------------------
    # Prefill
    # ------------------------------------------------------------------
    def predict_prefill_seconds(self, batch_tokens: int) -> float:
        return self.predict_prefill_batch_seconds([batch_tokens])

    def predict_prefill_batch_seconds(
        self,
        input_lengths: Sequence[int],
        past_kv_length: PastKV = 0,
    ) -> float:
        if not input_lengths:
            raise ValueError("input_lengths must be non-empty")
        lengths = [int(x) for x in input_lengths]
        if any(x <= 0 for x in lengths):
            raise ValueError(
                f"all input_lengths must be > 0, got {list(input_lengths)!r}"
            )

        batch_size = len(lengths)
        if isinstance(past_kv_length, int):
            pkv = [int(past_kv_length)] * batch_size
        else:
            pkv = [int(x) for x in past_kv_length]
            if len(pkv) != batch_size:
                raise ValueError(
                    f"past_kv_length list length {len(pkv)} != batch_size {batch_size}"
                )

        batch = ScheduleBatch(
            reqs=[
                FakeRequest(input_length=lengths[i], past_kv_length=pkv[i])
                for i in range(batch_size)
            ]
        )
        return self._base.predict_infer_time(batch)

    # ------------------------------------------------------------------
    # Decode
    # ------------------------------------------------------------------
    def predict_decode_seconds(
        self,
        batch_size: int,
        past_kv_length: PastKV = 0,
    ) -> float:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        if isinstance(past_kv_length, int):
            pkv = [int(past_kv_length)] * batch_size
        else:
            pkv = [int(x) for x in past_kv_length]
            if len(pkv) != batch_size:
                raise ValueError(
                    f"past_kv_length list length {len(pkv)} != batch_size {batch_size}"
                )

        batch = ScheduleBatch(
            reqs=[FakeRequest(input_length=1, past_kv_length=p) for p in pkv]
        )
        return self._base.predict_infer_time(batch)
