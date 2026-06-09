"""Phase 6b — A/B equivalence harness skeleton.

Drives an identical workload through BackendA (single-process) and BackendB
(two-process) via the shared ``PDBackendProtocol`` and returns per-request
+ aggregate results suitable for the equivalence checker (Phase 6c).

Design rules:

* Pure ``PDBackendProtocol`` calls — no SGLang imports, no hook-specific
  paths. Both backends see the *same* event-driven driver, so any
  divergence in results is a backend bug, not a harness-ordering artifact
  (see `hisim/docs/pd_ab_equivalence_spec.md` invariants).
* The driver is purely sequential: it schedules each request through
  ``arrive → prefill_done → kv_ready → decode_step_done`` via a min-heap
  of virtual-time events. Concurrency comes from the backend's replica
  pool, not from harness-level threading.
* BackendB lifecycle (start + shutdown) is owned here so callers don't
  leak spawned workers if a test raises.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from hisim.spec.model import ModelInfo
from hisim.simulation.pd_backend_protocol import PDBackendProtocol
from hisim.simulation.pd_config import DisaggConfig
from hisim.simulation.pd_runtime import (
    build_backend_a,
    build_pd_backend,
    shutdown_pd_backend,
    start_pd_backend,
)
from hisim.simulation.pd_types import PDRequestState, RequestPhase
from hisim.simulation.types import SchedulerConfig


# ---------------------------------------------------------------------------
# Input / output dataclasses.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadRequest:
    """Backend-agnostic description of a single PD request."""

    rid: str
    arrival_time: float
    input_length: int
    output_length: int

    def to_state(self) -> PDRequestState:
        return PDRequestState(
            rid=self.rid,
            arrival_time=self.arrival_time,
            phase=RequestPhase.WAITING_PREFILL,
            input_length=int(self.input_length),
            output_length=int(self.output_length),
        )


@dataclass
class RequestResult:
    """All per-request timestamps the equivalence checker needs.

    Every time field is a virtual-time second. ``None`` means the request
    never reached that phase (used by the checker to flag a STRUCT
    invariant violation).
    """

    rid: str
    arrival_time: float
    input_length: int
    output_length: int
    prefill_start_time: Optional[float] = None
    prefill_end_time: Optional[float] = None
    kv_ready_time: Optional[float] = None
    decode_start_time: Optional[float] = None
    decode_end_time: Optional[float] = None
    decode_step_count: int = 0
    finished: bool = False

    @property
    def ttft(self) -> Optional[float]:
        """Time-to-first-token = prefill end - arrival (HiSim convention)."""
        if self.prefill_end_time is None:
            return None
        return self.prefill_end_time - self.arrival_time

    @property
    def e2e(self) -> Optional[float]:
        if self.decode_end_time is None:
            return None
        return self.decode_end_time - self.arrival_time

    @property
    def kv_transfer_time(self) -> Optional[float]:
        if self.kv_ready_time is None or self.prefill_end_time is None:
            return None
        return self.kv_ready_time - self.prefill_end_time

    @property
    def prefill_queue_wait(self) -> Optional[float]:
        if self.prefill_start_time is None:
            return None
        return self.prefill_start_time - self.arrival_time

    @property
    def decode_queue_wait(self) -> Optional[float]:
        if self.decode_start_time is None or self.kv_ready_time is None:
            return None
        return self.decode_start_time - self.kv_ready_time


@dataclass
class RunResult:
    """Output of one full backend run over a workload."""

    backend_label: str
    per_request: List[RequestResult] = field(default_factory=list)
    final_clock: float = 0.0

    def by_rid(self) -> dict:
        return {r.rid: r for r in self.per_request}


# ---------------------------------------------------------------------------
# Driver: event-loop walk through PDBackendProtocol.
# ---------------------------------------------------------------------------


def run_workload(
    backend: PDBackendProtocol,
    workload: Sequence[WorkloadRequest],
    *,
    backend_label: str = "",
) -> RunResult:
    """Drive ``workload`` through ``backend`` and capture per-request results.

    Event kinds in the min-heap:

    * ``"arrive"``        — admit prefill for one request.
    * ``"prefill_done"``  — finalize prefill, schedule the KV-ready event.
    * ``"kv_ready"``      — promote to WAITING_DECODE, admit first decode step.
    * ``"decode_step_done"`` — on_decode_step_done; if more output tokens
      remain, admit the next decode step; otherwise mark finished and
      record ``decode_end_time``.

    Order rules: events are popped by ``(time, seq)`` so ties break in
    submission order. ``seq`` is per-call monotonic so both backends see
    identical orderings for identical inputs.
    """
    # Build mutable PDRequestStates (the harness owns them; backends mutate).
    states = {w.rid: w.to_state() for w in workload}
    results = {
        w.rid: RequestResult(
            rid=w.rid,
            arrival_time=float(w.arrival_time),
            input_length=int(w.input_length),
            output_length=int(w.output_length),
        )
        for w in workload
    }

    heap: list = []
    seq = 0

    def push(t: float, kind: str, rid: str) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(heap, (float(t), seq, kind, rid))

    # Seed: every request arrives at its declared arrival_time.
    for w in workload:
        push(w.arrival_time, "arrive", w.rid)

    final_clock = 0.0

    while heap:
        now, _, kind, rid = heapq.heappop(heap)
        if now > final_clock:
            final_clock = now
        state = states[rid]
        result = results[rid]

        if kind == "arrive":
            _, end_t = backend.try_admit_prefill(state, now)
            # The controller updates prefill_start_time on admit_prefill.
            result.prefill_start_time = state.prefill_start_time
            push(end_t, "prefill_done", rid)

        elif kind == "prefill_done":
            kv_ready = backend.compute_kv_ready_time(state, now)
            backend.on_prefill_done(state, now, kv_ready)
            result.prefill_end_time = state.prefill_end_time
            result.kv_ready_time = state.kv_ready_time
            push(kv_ready, "kv_ready", rid)

        elif kind == "kv_ready":
            backend.advance_to_kv_ready(state, now)
            # advance_to_kv_ready moves req from KV_TRANSIT to WAITING_DECODE
            # via the controller. We then explicitly admit a decode slot so
            # decode_start_time is set, mirroring sglang_hook's flow.
            ctrl = backend.controller()
            admitted = ctrl.admit_decode(capacity=1, now=now)
            if not admitted or admitted[0].rid != rid:
                # If the controller didn't admit this rid (e.g., capacity
                # already saturated by an earlier request), defer one step.
                # This shouldn't happen for the W1-style workloads but is a
                # safety valve; reschedule the kv_ready event slightly later.
                push(now, "kv_ready", rid)
                continue
            result.decode_start_time = state.decode_start_time
            # Run the first decode step.
            _, end_t = backend.try_admit_decode_step(state, now)
            push(end_t, "decode_step_done", rid)

        elif kind == "decode_step_done":
            backend.on_decode_step_done(state, now)
            if state.phase == RequestPhase.FINISHED:
                result.decode_end_time = now
                result.decode_step_count = state.decode_step_count
                result.finished = True
            else:
                _, end_t = backend.try_admit_decode_step(state, now)
                push(end_t, "decode_step_done", rid)

        else:  # pragma: no cover — defensive, kinds are produced internally
            raise AssertionError(f"unknown event kind: {kind!r}")

    return RunResult(
        backend_label=backend_label,
        per_request=[results[w.rid] for w in workload],
        final_clock=final_clock,
    )


def run_workload_batched(
    backend: PDBackendProtocol,
    workload: Sequence[WorkloadRequest],
    *,
    backend_label: str = "",
    prefill_timeout_strategy: bool = False,
) -> RunResult:
    """Drive ``workload`` through ``backend`` using the **batched decode**
    path, mirroring the SGLang hook's decode loop.

    Unlike :func:`run_workload` (which advances decode one request at a time
    via ``try_admit_decode_step``), this driver coalesces every currently
    RUNNING_DECODE request into a single decode step per tick and routes it
    through ``try_admit_decode_batch`` / ``on_decode_step_done_batch`` — the
    same primitives the real runtime uses (see ``sglang_hook`` decode branch).
    This is the *only* harness path that exercises ``decode_queue_mode``:
    ``single_replica`` runs the whole batch on one replica, while
    ``per_replica_queue`` splits the batch across replica timelines.

    Prefill/KV stages keep the same event-driven walk as
    :func:`run_workload`. Optionally, prefill can use timeout-based mini-batch
    dispatch by setting ``prefill_timeout_strategy=True`` (requires backend
    methods ``enqueue_prefill`` and ``dispatch_prefill_ready``; BackendA).
    Decode is driven by a single global ``decode_tick``
    event:

    1. ``drain_kv_ready_and_admit_decode`` promotes all KV-ready requests to
       RUNNING_DECODE (recording ``decode_start_time``).
    2. ``decode_batch_latency`` schedules one decode step for the whole
       running batch and returns its latency.
    3. ``on_decode_step_done_batch`` credits one step per request; finished
       requests record ``decode_end_time`` and leave the running set.
    4. If any request is still running, the next tick is scheduled at the
       step-end time.

    A fresh tick is scheduled when a request becomes KV-ready and no tick is
    currently pending, so newly-arriving decode work always restarts the loop.
    """
    from hisim.simulation.pd_runtime import (
        decode_batch_latency,
        drain_kv_ready_and_admit_decode,
    )

    states = {w.rid: w.to_state() for w in workload}
    results = {
        w.rid: RequestResult(
            rid=w.rid,
            arrival_time=float(w.arrival_time),
            input_length=int(w.input_length),
            output_length=int(w.output_length),
        )
        for w in workload
    }
    capacity = max(1, len(workload))

    heap: list = []
    seq = 0

    def push(t: float, kind: str, rid: str) -> None:
        nonlocal seq
        seq += 1
        heapq.heappush(heap, (float(t), seq, kind, rid))

    for w in workload:
        push(w.arrival_time, "arrive", w.rid)

    # Set of rids currently in RUNNING_DECODE (the live decode batch).
    decode_running: dict[str, PDRequestState] = {}
    # Time of the next scheduled decode_tick, or None if none pending.
    next_decode_tick: Optional[float] = None
    next_prefill_tick: Optional[float] = None
    final_clock = 0.0

    prefill_timeout_s = float(getattr(backend, "_prefill_batch_timeout_s", 0.0))

    def _dispatch_prefill(now: float, *, force: bool) -> None:
        dispatch = getattr(backend, "dispatch_prefill_ready", None)
        if not callable(dispatch):
            return
        launched = dispatch(now, force=force)
        for batch in launched:
            for s in batch.reqs:
                push(batch.end_time, "prefill_done", s.rid)

    def _schedule_prefill_tick(now: float) -> None:
        nonlocal next_prefill_tick, seq
        if not prefill_timeout_strategy:
            return
        if prefill_timeout_s <= 0.0:
            return
        pending_count = getattr(backend, "prefill_pending_count", None)
        if not callable(pending_count):
            return
        if pending_count() <= 0:
            return
        candidate = float(now + prefill_timeout_s)
        if next_prefill_tick is None or candidate < next_prefill_tick:
            next_prefill_tick = candidate
            seq += 1
            heapq.heappush(heap, (candidate, seq, "prefill_tick", ""))

    def schedule_tick(t: float) -> None:
        nonlocal next_decode_tick, seq
        if next_decode_tick is None:
            next_decode_tick = float(t)
            seq += 1
            heapq.heappush(heap, (float(t), seq, "decode_tick", ""))

    while heap:
        now, _, kind, rid = heapq.heappop(heap)
        if now > final_clock:
            final_clock = now

        if kind == "arrive":
            state = states[rid]
            if prefill_timeout_strategy and callable(
                getattr(backend, "enqueue_prefill", None)
            ):
                backend.enqueue_prefill(state, now)
                _dispatch_prefill(now, force=False)
                _schedule_prefill_tick(now)
            else:
                _, end_t = backend.try_admit_prefill(state, now)
                results[rid].prefill_start_time = state.prefill_start_time
                push(end_t, "prefill_done", rid)

        elif kind == "prefill_done":
            state = states[rid]
            kv_ready = backend.compute_kv_ready_time(state, now)
            backend.on_prefill_done(state, now, kv_ready)
            results[rid].prefill_start_time = state.prefill_start_time
            results[rid].prefill_end_time = state.prefill_end_time
            results[rid].kv_ready_time = state.kv_ready_time
            push(kv_ready, "kv_ready", rid)

        elif kind == "kv_ready":
            # Real promotion happens in drain at tick time; here we only make
            # sure a decode tick is pending so the loop (re)starts.
            schedule_tick(now)

        elif kind == "decode_tick":
            next_decode_tick = None
            # 1. Promote everything KV-ready by `now` into RUNNING_DECODE.
            admitted = drain_kv_ready_and_admit_decode(
                backend, now=now, capacity=capacity
            )
            for s in admitted:
                decode_running[s.rid] = s
                if results[s.rid].decode_start_time is None:
                    results[s.rid].decode_start_time = s.decode_start_time
            if not decode_running:
                continue
            # 2. One decode step for the whole running batch.
            batch = list(decode_running.values())
            latency = decode_batch_latency(backend, batch, now)
            end = now + latency
            if end > final_clock:
                final_clock = end
            # 3. Credit one step per request; collect finishers.
            backend.on_decode_step_done_batch(batch, end)
            for s in batch:
                if s.phase == RequestPhase.FINISHED:
                    results[s.rid].decode_end_time = end
                    results[s.rid].decode_step_count = s.decode_step_count
                    results[s.rid].finished = True
                    decode_running.pop(s.rid, None)
            # 4. Keep the loop alive while work remains.
            if decode_running:
                schedule_tick(end)

        elif kind == "prefill_tick":
            if next_prefill_tick is not None and abs(now - next_prefill_tick) <= 1e-15:
                next_prefill_tick = None
            _dispatch_prefill(now, force=False)
            _schedule_prefill_tick(now)

        else:  # pragma: no cover — defensive
            raise AssertionError(f"unknown event kind: {kind!r}")

    return RunResult(
        backend_label=backend_label,
        per_request=[results[w.rid] for w in workload],
        final_clock=final_clock,
    )


def run_workload_batched_prefill_estimator_ab(
    *,
    model: ModelInfo,
    base_sched_config: SchedulerConfig,
    disagg_config: DisaggConfig,
    workload: Sequence[WorkloadRequest],
    predictor_factory: Optional[Callable] = None,
    hw_factory: Optional[Callable] = None,
    prefill_timeout_strategy: bool = False,
) -> "tuple[RunResult, RunResult]":
    """Compare prefill estimator modes under the same workload.

    Returns ``(legacy, batchaware)`` where:
    - ``legacy`` runs BackendA with max-length prefill fallback forced.
    - ``batchaware`` runs BackendA with prefill batch-aware API enabled.

    This helper is harness-only (no hook integration) and is intended for
    strategy/trend analysis during PD prefill estimator upgrades.
    """
    backend_legacy = build_backend_a(
        model=model,
        base_sched_config=base_sched_config,
        disagg_config=disagg_config,
        predictor_factory=predictor_factory,
        hw_factory=hw_factory,
        use_batchaware_prefill=False,
    )
    legacy = run_workload_batched(
        backend_legacy,
        workload,
        backend_label="prefill_legacy",
        prefill_timeout_strategy=prefill_timeout_strategy,
    )

    backend_batchaware = build_backend_a(
        model=model,
        base_sched_config=base_sched_config,
        disagg_config=disagg_config,
        predictor_factory=predictor_factory,
        hw_factory=hw_factory,
        use_batchaware_prefill=True,
    )
    batchaware = run_workload_batched(
        backend_batchaware,
        workload,
        backend_label="prefill_batchaware",
        prefill_timeout_strategy=prefill_timeout_strategy,
    )
    return legacy, batchaware


# ---------------------------------------------------------------------------
# Top-level A/B runner.
# ---------------------------------------------------------------------------


def run_ab(
    *,
    model: ModelInfo,
    base_sched_config: SchedulerConfig,
    disagg_config: DisaggConfig,
    workload: Sequence[WorkloadRequest],
    predictor_factory: Optional[Callable] = None,
    role_factory: Optional[Callable] = None,
    hw_factory: Optional[Callable] = None,
    mp_context=None,
) -> "tuple[RunResult, RunResult]":
    """Build BackendA + BackendB from the same config and drive both through
    ``workload``. Returns ``(result_a, result_b)``.

    BackendB lifecycle is owned here: it is started before use and
    shutdown in a ``finally`` so spawned workers can't leak if the
    BackendA run raises. The ``disagg_config.backend`` field is overridden
    per side; the caller's original value is irrelevant.
    """
    # ---- BackendA side ----
    cfg_a = _with_backend(disagg_config, "single_process")
    backend_a = build_pd_backend(
        model=model,
        base_sched_config=base_sched_config,
        disagg_config=cfg_a,
        predictor_factory=predictor_factory,
        hw_factory=hw_factory,
    )
    result_a = run_workload(backend_a, workload, backend_label="A")

    # ---- BackendB side ----
    cfg_b = _with_backend(disagg_config, "two_process")
    backend_b = build_pd_backend(
        model=model,
        base_sched_config=base_sched_config,
        disagg_config=cfg_b,
        role_factory=role_factory,
        hw_factory=hw_factory,
        mp_context=mp_context,
    )
    start_pd_backend(backend_b)
    try:
        result_b = run_workload(backend_b, workload, backend_label="B")
    finally:
        shutdown_pd_backend(backend_b)

    return result_a, result_b


def _with_backend(cfg: DisaggConfig, backend: str) -> DisaggConfig:
    """Return a shallow copy of ``cfg`` with ``backend`` overridden.

    Uses ``object.__setattr__`` so the frozen guard in DisaggConfig
    (if any) doesn't reject the rebind. Validation happens at use time.
    """
    from dataclasses import replace

    try:
        return replace(cfg, backend=backend)
    except Exception:
        # Defensive: if DisaggConfig isn't a dataclass for some reason,
        # mutate-via-setattr on a shallow copy.
        import copy

        clone = copy.copy(cfg)
        object.__setattr__(clone, "backend", backend)
        return clone
