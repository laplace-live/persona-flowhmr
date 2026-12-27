"""Compilation and CUDA graph replay for the fixed-shape GPU stages of the live pipeline.

Launching a network's kernels one by one costs far more CPU time than the kernels take to run, and
the GPU idles in between. A CUDA graph records all of a stage's kernels once and relaunches them with
a single call, so a stage takes about as long as its GPU work.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

StageFn = Callable[..., "torch.Tensor | tuple[torch.Tensor, ...]"]


def compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """`torch.compile` for one static shape at a time, going back to plain `fn` for good if compilation fails."""
    from torch._dynamo.exc import FailOnRecompileLimitHit, TorchDynamoException

    # `GraphedStage` records the graphs, so the compiler must not.
    fast = torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    failed = False

    def call(*args: Any) -> Any:
        nonlocal failed
        if not failed:
            try:
                return fast(*args)
            except (TorchDynamoException, FailOnRecompileLimitHit) as exc:
                failed = True
                logger.warning("torch.compile failed, running uncompiled: %s", str(exc)[:500])
        return fn(*args)

    return call


@dataclass(slots=True)
class _Recording:
    inputs: tuple[torch.Tensor, ...]
    outputs: torch.Tensor | tuple[torch.Tensor, ...] | None
    graph: torch.cuda.CUDAGraph | None


class GraphedStage:
    """Calls `fn(*tensors)`, replaying its GPU work from a CUDA graph recorded once per input shape.

    `fn` must be a pure function of its tensor arguments: fixed output shapes, no CPU-GPU syncs, no
    data-dependent branches. All stages share one memory pool, because the GPU worker never runs two of
    them at once. So the next call of any stage may overwrite the returned tensors, and callers have to
    copy what they keep.
    """

    _pool_owner: torch.cuda.CUDAGraph | None = None

    def __init__(self, fn: StageFn, device: torch.device, *, enabled: bool = True) -> None:
        self._fn = fn
        self._device = device
        self._enabled = bool(enabled and device.type == "cuda")
        self._recordings: dict[tuple[object, ...], _Recording] = {}

    @torch.no_grad()
    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        key = tuple((t.shape, t.dtype) for t in inputs)
        rec = self._recordings.get(key)
        if rec is None:
            rec = self._recordings[key] = self._record(inputs)
        else:
            for buffer, value in zip(rec.inputs, inputs):
                buffer.copy_(value, non_blocking=True)
        if rec.graph is None:
            return self._fn(*rec.inputs)
        rec.graph.replay()
        assert rec.outputs is not None
        return rec.outputs

    def _record(self, inputs: tuple[torch.Tensor, ...]) -> _Recording:
        buffers = tuple(t.to(self._device, copy=True) for t in inputs)
        if not self._enabled:
            return _Recording(buffers, None, None)
        # Compile kernels, pick cuDNN algorithms and fill caches before recording: all of these sync.
        for _ in range(2):
            self._fn(*buffers)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, pool=self._shared_pool()):
                outputs = self._fn(*buffers)
        except RuntimeError as exc:
            # No falling back from here: PyTorch leaves the GPU stream and its memory pool unusable.
            reason = str(exc).splitlines()[0]
            raise RuntimeError(f"Recording GPU work failed ({reason}). Use --no-compile to run without it.") from exc
        return _Recording(buffers, outputs, graph)

    @staticmethod
    def _shared_pool() -> object:
        # A pool can't be captured into again once its last graph is gone, so a graph that is never replayed owns it.
        if GraphedStage._pool_owner is None:
            owner = torch.cuda.CUDAGraph()
            with torch.cuda.graph(owner):
                torch.zeros(1, device="cuda")  # PyTorch warns about empty graphs.
            GraphedStage._pool_owner = owner
        return GraphedStage._pool_owner.pool()
