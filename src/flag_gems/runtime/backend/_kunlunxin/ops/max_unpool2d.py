# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Kunlunxin (XPU) ``max_unpool2d`` with a lean backward.

The backward is a pure gather over the flattened spatial plane
(``grad_input[n, c, i] = grad_output[n, c].flatten()[indices[n, c, i]]``), so
the kernel itself is already at the native kernel's speed on this backend
(measured bit-identical, ~5.5-9 us per launch).  What the benchmark actually
pays for is the *host* body: it times only the backward
(``torch.autograd.grad((out,), (pooled,), (dout,))``), and at its 5-25 us
shapes every extra ATen call on the Python dispatch path is a large share of
the total.  On this backend those calls are microseconds each: the same
native backward measured 46 us inside ``flag_gems.use_gems()`` vs 5.7 us
outside it, and each ``torch.empty`` / ``unsqueeze`` / ``contiguous`` adds
~1-3 us.  So the host body, not the kernel, is the whole difference.

So this override keeps exactly one allocation and one kernel launch:

* no ``unsqueeze``/``squeeze`` -- the (N, C, H, W) and (C, H, W) layouts are
  the same flat sequence of ``N*C`` planes of ``pooled_plane`` elements;
* ``contiguous`` is only materialised when the tensor is not already
  contiguous;
* the gather kernel uses a 1024-lane program (256-lane programs were measured
  ~1.7x slower per element on the benchmark shapes) and int64 flat bases, so
  it stays correct past 2**31 elements;
* when ``pooled_plane`` is a power of two the gather runs from ONE dense 1-D
  grid: ``plane = off >> log2(pooled_plane)`` and ``plane*pp + inner == off``,
  so the index load is contiguous and no per-program base pointer is needed
  (measured 6.8-7.0 us vs 9.7 us for the per-plane form at (4, 8, 32, 32));
* the compiled kernel is replayed through ``CompiledKernel.run`` (the same
  fast-launch path as ``_kunlunxin/ops/add.py``): the Triton JIT layer costs
  several microseconds per call on this backend, which is most of a 5-10 us
  operator.  The current stream is re-read per call (0.07 us on this backend,
  cheaper than the cache lookup itself) so replay follows stream switches.

The forward is delegated to the generic implementation; overriding the op is
only possible through the autograd ``Function`` that owns the backward.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.max_unpool2d import max_unpool2d as _generic_max_unpool2d

logger = logging.getLogger(__name__)

_BLOCK = 1024

try:  # replay a bound kernel; falls back to the JIT path when unavailable
    _get_raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - defensive
    _get_raw_stream = None

# Bounded: keyed by (dtype, device, shape ints, tile), one entry per distinct
# launch configuration the process actually uses.
_LAUNCH_CACHE = {}
_LAUNCH_CACHE_MAX = 256


@triton.jit
def _mub_gather_kernel(
    go_ptr,
    idx_ptr,
    gi_ptr,
    out_plane,
    pooled_plane,
    BLOCK: tl.constexpr,
):
    plane = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < pooled_plane
    in_base = plane.to(tl.int64) * pooled_plane
    out_base = plane.to(tl.int64) * out_plane
    flat = tl.load(idx_ptr + in_base + offs, mask=mask, other=-1)
    valid = mask & (flat >= 0) & (flat < out_plane)
    vals = tl.load(go_ptr + out_base + flat, mask=valid, other=0.0)
    tl.store(gi_ptr + in_base + offs, vals, mask=mask)


@triton.jit
def _mub_gather_flat_kernel(
    go_ptr,
    idx_ptr,
    gi_ptr,
    total,
    out_plane,
    LOG2PP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather when ``pooled_plane`` is a power of two.

    ``pooled_plane * plane + inner == off``, so the index load is contiguous
    and the plane of a lane is one shift; no per-program base pointer is
    needed and the grid is fully dense.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = off < total
    flat = tl.load(idx_ptr + off, mask=mask, other=-1)
    out_base = (off.to(tl.int64) >> LOG2PP) * out_plane
    valid = mask & (flat >= 0) & (flat < out_plane)
    vals = tl.load(go_ptr + out_base + flat, mask=valid, other=0.0)
    tl.store(gi_ptr + off, vals, mask=mask)


def _launch(kernel, key, grid, args, consts):
    """Launch ``kernel`` on the 3-D ``grid``; replay the bound kernel once cached."""
    kern = _LAUNCH_CACHE.get(key)
    if kern is None:
        kern = kernel[grid](*args, **consts)
        if _get_raw_stream is None:
            return
        if len(_LAUNCH_CACHE) >= _LAUNCH_CACHE_MAX:
            _LAUNCH_CACHE.clear()
        _LAUNCH_CACHE[key] = kern
    # the stream is read per call (0.07 us) so replay stays correct when the
    # caller switches streams between launches
    stream = _get_raw_stream(args[0].get_device())
    kern.run(
        grid[0],
        grid[1],
        grid[2],
        stream,
        kern.function,
        kern.packed_metadata,
        None,
        None,
        None,
        *args,
    )


def _max_unpool2d_gather(grad_output, indices, pooled_shape):
    """``grad_output`` gathered with ``indices`` into ``pooled_shape``."""
    pp = pooled_shape[-2] * pooled_shape[-1]
    planes = indices.numel() // pp if pp else 0
    out = torch.empty(pooled_shape, dtype=grad_output.dtype, device=grad_output.device)
    if not planes or not pp:
        return out
    total = planes * pp
    out_plane = grad_output.shape[-2] * grad_output.shape[-1]
    dev = grad_output.get_device()
    if pp & (pp - 1) == 0 and total < (1 << 31):
        block = 256 if total <= 64 else _BLOCK
        log2pp = pp.bit_length() - 1
        _launch(
            _mub_gather_flat_kernel,
            (0, grad_output.dtype, dev, total, out_plane, block, log2pp),
            ((total + block - 1) // block, 1, 1),
            (grad_output, indices, out, total, out_plane),
            {"LOG2PP": log2pp, "BLOCK": block, "num_warps": 4, "num_stages": 1},
        )
    else:
        _launch(
            _mub_gather_kernel,
            (1, grad_output.dtype, dev, planes, pp, out_plane, _BLOCK),
            (planes, (pp + _BLOCK - 1) // _BLOCK, 1),
            (grad_output, indices, out, out_plane, pp),
            {"BLOCK": _BLOCK, "num_warps": 4, "num_stages": 1},
        )
    return out


class _MaxUnpool2dFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pooled, indices, output_size):
        output = _generic_max_unpool2d(pooled, indices, output_size)
        ctx.save_for_backward(indices)
        ctx.input_shape = pooled.shape
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (indices,) = ctx.saved_tensors
        if not grad_output.is_contiguous():
            grad_output = grad_output.contiguous()
        if not indices.is_contiguous():
            indices = indices.contiguous()
        return _max_unpool2d_gather(grad_output, indices, ctx.input_shape), None, None


def max_unpool2d(pooled: torch.Tensor, indices: torch.Tensor, output_size: list):
    logger.debug("GEMS_KUNLUNXIN MAX_UNPOOL2D")
    if torch.is_grad_enabled() and pooled.requires_grad:
        return _MaxUnpool2dFunction.apply(pooled, indices, output_size)
    return _generic_max_unpool2d(pooled, indices, output_size)
