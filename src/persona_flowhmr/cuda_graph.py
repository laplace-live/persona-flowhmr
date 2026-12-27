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
from torch.nn.attention import SDPBackend

logger = logging.getLogger(__name__)

StageFn = Callable[..., "torch.Tensor | tuple[torch.Tensor, ...]"]

# cuDNN's attention takes 60% of the time of PyTorch's default pick; the others cover GPUs it does not support.
ATTENTION_KERNELS = [SDPBackend.CUDNN_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    """`torch.compile` for one static shape at a time, going back to plain `fn` for good if compilation fails."""
    # `GraphedStage` records the graphs, so the compiler must not.
    fast = torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    failed = False

    def call(*args: Any, **kwargs: Any) -> Any:
        nonlocal failed
        if not failed:
            try:
                return fast(*args, **kwargs)
            except torch.OutOfMemoryError:
                raise  # Not a compiler problem, and running uncompiled would not free any memory.
            except Exception as exc:  # Triton can also fail when a kernel first launches, with any type of error.
                failed = True
                reason = f"{type(exc).__name__}: {exc}"[:500]
                logger.warning("torch.compile failed, running uncompiled: %s", reason)
        return fn(*args, **kwargs)

    return call


@dataclass(slots=True)
class _Recording:
    inputs: tuple[torch.Tensor, ...]
    outputs: torch.Tensor | tuple[torch.Tensor, ...]
    graph: torch.cuda.CUDAGraph


def _to_cpu(out: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor | tuple[torch.Tensor, ...]:
    return out.cpu() if isinstance(out, torch.Tensor) else tuple(t.cpu() for t in out)


class GraphedStage:
    """Calls `fn(*tensors)` and returns its results on the CPU, replaying its GPU work from a CUDA graph.

    `fn` must be a pure function of its tensor arguments: fixed output shapes, no CPU-GPU syncs, no
    data-dependent branches. Its work is recorded once per input shape. All stages share one memory pool,
    because the GPU worker never runs two of them at once.
    """

    _pool_owner: torch.cuda.CUDAGraph | None = None

    def __init__(self, fn: StageFn, device: torch.device, *, enabled: bool = True) -> None:
        self._fn = fn
        self._device = device
        self._enabled = bool(enabled and device.type == "cuda")
        self._recordings: dict[tuple[object, ...], _Recording] = {}

    @torch.no_grad()
    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if not self._enabled:
            return _to_cpu(self._fn(*(t.to(self._device, copy=True) for t in inputs)))
        key = tuple((t.shape, t.dtype) for t in inputs)
        rec = self._recordings.get(key)
        if rec is None:
            rec = self._recordings[key] = self._record(inputs)
        else:
            for buffer, value in zip(rec.inputs, inputs):
                buffer.copy_(value, non_blocking=True)
        rec.graph.replay()
        return _to_cpu(rec.outputs)  # The next call of any stage overwrites them on the GPU.

    def _record(self, inputs: tuple[torch.Tensor, ...]) -> _Recording:
        buffers = tuple(t.to(self._device, copy=True) for t in inputs)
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
