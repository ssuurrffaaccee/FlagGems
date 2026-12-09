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

"""Kunlunxin (XPU) ``_prelu_kernel_backward``.

``aten::_prelu_kernel_backward`` is a pure elementwise pass that returns two
full-size outputs (``grad_input`` and ``grad_weight``; the channel reduction
happens in ``prelu``'s own backward): read ``grad_output`` and ``x``, write two
tensors.

Measured facts that shape this implementation (card 5, benchmark shapes of
``benchmark/test_prelu_kernel_backward.py``):

* A *scalar* ``tl.load`` inside the kernel costs ~0.4 us per program on this
  backend (it is serialised), so the previous ``pointwise_dynamic`` /
  pointer-load formulation was bound by ``num_programs * 0.4 us``: 8.2 ms at
  167M elements (0.15x) while the same arithmetic with the weight as a kernel
  argument runs at 1.26 ms (0.97x).  The single-element weight is therefore
  read on the host **once per distinct tensor value** (memoised on
  ``(data_ptr, version, dtype)`` with the tensor kept alive so the address
  cannot be recycled; in-place updates bump ``version`` and refresh the
  memo) and passed to the kernel as a runtime scalar.  This is the same
  "capture the scalar, then run a pointer-free kernel" treatment ATen gives
  a 0-dim scalar.
* Tile width is the whole story for the rest: 8192 lanes reaches only 0.31x
  (fp16) / 0.57x (fp32) of the native kernel, 32768 lanes reaches 0.99x
  (fp32, all shapes) and 65536 lanes is best for 16-bit inputs above ~2M
  elements (0.73-0.79x, because 16-bit codegen only vectorises at the wider
  tile).  ``buffer_size_limit=2048`` is required for those widths.
* ``isCloseVectorization=True`` regresses this kernel body 20x and
  ``unroll_num`` is neutral, so neither is passed.
* The tail is covered by *overlapping* the last tile (``start =
  min(pid*W, n-W)``) instead of a masked or clamped tail kernel: the pass is
  idempotent (writing an element twice writes the same value) and a clamped
  index would turn the store into a scalar scatter (~4 ns/lane).  Below the
  smallest useful tile the whole tensor is one masked program.

* The bf16 *outputs* are the last structural gap: this stack lowers an
  f32-register -> bf16-buffer store as two stride-2 ``SCATTER_MH`` per 32
  outputs unless ``TRITONXPU_BF16_FAST`` selects ``xpu::vstore2_lm``.  Two
  bf16 outputs over 167.8M elements cost 2874 us with the scatter and 1578 us
  with the vector store (fp16/fp32 are unaffected), so the launch is wrapped
  in ``_bf16_store()``; see that helper for why the switch cannot live at
  module scope.  The vector store is also the bit-exact-to-``aten`` rounding,
  the scatter path is off by one bf16 ulp on the same shapes.
"""

import collections
import contextlib
import logging
import os

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_FLAT_MIN = 32768
_WIDE_TILE = 65536
_WIDE_FROM = 1 << 21
_MIN_W = 64
_CACHE_MAX = 64

# (data_ptr, version, dtype) -> (weight tensor, host value)
_WEIGHT_CACHE = collections.OrderedDict()

# Compiler switch for the vectorised f32->bf16 store (see ``_bf16_store``).
_BF16_FAST_ENV = "TRITONXPU_BF16_FAST"


@contextlib.contextmanager
def _bf16_store():
    """Compile and cache-hit the bf16 writes through the vectorised store.

    Writing f32 registers into a bf16 buffer has two lowerings in this
    toolchain, selected by ``TRITONXPU_BF16_FAST``: the default
    ``VecFP32ToBF16Slow`` scatters each 32-element chunk as two stride-2
    ``SCATTER_MH`` ops, the flagged ``VecFP32ToBF16`` calls
    ``xpu::vstore2_lm`` once per 32 elements.  On this kernel's body (two
    bf16 outputs, 167.8M elements) that is 2874 -> 1578 us, and the flagged
    path is the one that matches ``aten`` bit-for-bit.

    The variable is read while the store-lowering pass is constructed and is
    part of Triton's cache key, so it has to be visible for the launch that
    compiles *and* for the ones that hit the disk cache -- hence the launch is
    wrapped instead of the module setting it for the process.  An explicit
    value from the caller (``0`` or ``1``) is respected.
    """
    if _BF16_FAST_ENV in os.environ:
        yield
        return
    os.environ[_BF16_FAST_ENV] = "1"
    try:
        yield
    finally:
        os.environ.pop(_BF16_FAST_ENV, None)


def _stores(dtype):
    return _bf16_store() if dtype is torch.bfloat16 else contextlib.nullcontext()


def _stream_capturing() -> bool:
    """True when the current device stream is being captured into a graph."""
    fn = getattr(getattr(torch, "cuda", None), "is_current_stream_capturing", None)
    if fn is None:
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001 - backend may not implement graph capture
        return False


def _weight_scalar(weight: torch.Tensor) -> float:
    """Host value of a 1-element weight tensor, memoised per tensor version."""
    key = (weight.data_ptr(), weight._version, weight.dtype)
    hit = _WEIGHT_CACHE.get(key)
    if hit is not None:
        _WEIGHT_CACHE.move_to_end(key)
        return hit[1]
    value = weight.item()
    if _stream_capturing():
        # Do not populate the memo from inside a graph capture; the value is
        # still correct for this call.
        return value
    # Keep the tensor alive so its address cannot be reused while cached.
    _WEIGHT_CACHE[key] = (weight, value)
    while len(_WEIGHT_CACHE) > _CACHE_MAX:
        _WEIGHT_CACHE.popitem(last=False)
    return value


@libentry()
@triton.jit
def _prelu_bwd_flat_kernel(
    grad_out_ptr,
    x_ptr,
    w,
    grad_in_ptr,
    grad_w_ptr,
    base_last,
    W: tl.constexpr,
):
    off = tl.minimum(tl.program_id(0) * W, base_last) + tl.arange(0, W)
    g = tl.load(grad_out_ptr + off).to(tl.float32)
    x = tl.load(x_ptr + off).to(tl.float32)
    pos = tl.minimum(1.0, tl.maximum(0.0, x * 1.0e30))
    one_pos = 1.0 - pos
    out_ty = grad_out_ptr.dtype.element_ty
    tl.store(grad_in_ptr + off, (g * (pos + one_pos * w)).to(out_ty))
    # min(x, 0) is already 0 for x > 0, so the one_pos factor is redundant
    tl.store(grad_w_ptr + off, (g * tl.minimum(x, 0.0)).to(out_ty))


@libentry()
@triton.jit
def _prelu_bwd_small_kernel(
    grad_out_ptr,
    x_ptr,
    w,
    grad_in_ptr,
    grad_w_ptr,
    n,
    W: tl.constexpr,
):
    off = tl.arange(0, W)
    mask = off < n
    g = tl.load(grad_out_ptr + off, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
    pos = tl.minimum(1.0, tl.maximum(0.0, x * 1.0e30))
    one_pos = 1.0 - pos
    out_ty = grad_out_ptr.dtype.element_ty
    tl.store(grad_in_ptr + off, (g * (pos + one_pos * w)).to(out_ty), mask=mask)
    tl.store(grad_w_ptr + off, (g * tl.minimum(x, 0.0)).to(out_ty), mask=mask)


@libentry()
@triton.jit
def _prelu_bwd_channel_kernel(
    grad_out_ptr,
    x_ptr,
    weight_ptr,
    grad_in_ptr,
    grad_w_ptr,
    C,
    n,
    W: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    off = tl.program_id(0) * W + tl.arange(0, W)
    mask = off < n
    if NEED_MASK:
        g = tl.load(grad_out_ptr + off, mask=mask, other=0.0)
        x = tl.load(x_ptr + off, mask=mask, other=0.0)
        w = tl.load(weight_ptr + (off % C), mask=mask, other=0.0)
    else:
        g = tl.load(grad_out_ptr + off)
        x = tl.load(x_ptr + off)
        w = tl.load(weight_ptr + (off % C))
    xf = x.to(tl.float32)
    pos = tl.minimum(1.0, tl.maximum(0.0, xf * 1.0e30))
    one_pos = 1.0 - pos
    out_ty = grad_out_ptr.dtype.element_ty
    grad_in = (g.to(tl.float32) * (pos + one_pos * w.to(tl.float32))).to(out_ty)
    grad_w = (g.to(tl.float32) * tl.minimum(xf, 0.0)).to(out_ty)
    if NEED_MASK:
        tl.store(grad_in_ptr + off, grad_in, mask=mask)
        tl.store(grad_w_ptr + off, grad_w, mask=mask)
    else:
        tl.store(grad_in_ptr + off, grad_in)
        tl.store(grad_w_ptr + off, grad_w)


def _prelu_kernel_backward(*args, **kwargs):
    logger.debug("GEMS_KUNLUNXIN _PRELU_KERNEL_BACKWARD")
    if len(args) >= 3:
        grad_output, x, weight = args[0], args[1], args[2]
    else:
        grad_output = kwargs.get("grad_output")
        x = kwargs.get("self")
        weight = kwargs.get("weight")

    if grad_output is None or x is None or weight is None:
        raise ValueError(
            "_prelu_kernel_backward expects (grad_output, self, weight) as arguments."
        )

    if (
        grad_output.device.type != flag_gems.device
        or x.device.type != flag_gems.device
        or weight.device.type != flag_gems.device
    ):
        raise RuntimeError(
            f"_prelu_kernel_backward: all tensors must be "
            f"{flag_gems.device} tensors for Triton kernel."
        )

    if weight.dtype != x.dtype:
        weight = weight.to(dtype=x.dtype)
    if grad_output.dtype != x.dtype:
        grad_output = grad_output.to(dtype=x.dtype)

    grad_output = grad_output.contiguous()
    x = x.contiguous()
    weight = weight.contiguous()

    numel = x.numel()
    grad_in = torch.empty_like(x)
    grad_w = torch.empty_like(x)
    if numel == 0:
        return grad_in, grad_w

    scalar_weight = weight.numel() == 1
    if not scalar_weight:
        if x.dim() == 0:
            raise AssertionError("Non-scalar weight provided for a 0-dim input.")
        C = x.shape[-1]
        if weight.numel() != C:
            raise AssertionError(
                f"Weight numel ({weight.numel()}) must equal last dimension size ({C})."
            )
        W = 8192
        with _stores(x.dtype):
            _prelu_bwd_channel_kernel[(triton.cdiv(numel, W),)](
                grad_output,
                x,
                weight,
                grad_in,
                grad_w,
                C,
                numel,
                W=W,
                NEED_MASK=(numel % W != 0),
                num_warps=4,
                num_stages=1,
            )
        return grad_in, grad_w

    w = _weight_scalar(weight)
    if numel < _FLAT_MIN:
        w_lanes = max(_MIN_W, 1 << (numel - 1).bit_length())
        with _stores(x.dtype):
            _prelu_bwd_small_kernel[(1,)](
                grad_output,
                x,
                w,
                grad_in,
                grad_w,
                numel,
                W=w_lanes,
                num_warps=4,
                num_stages=1,
            )
        return grad_in, grad_w

    if x.element_size() == 2 and numel > _WIDE_FROM and numel >= _WIDE_TILE:
        W = _WIDE_TILE
    else:
        W = _FLAT_MIN
    # The last program re-covers the final W elements instead of masking: the
    # pass is idempotent, so overlapping stores are harmless.
    with _stores(x.dtype):
        _prelu_bwd_flat_kernel[(triton.cdiv(numel, W),)](
            grad_output,
            x,
            w,
            grad_in,
            grad_w,
            numel - W,
            W=W,
            num_warps=4,
            num_stages=1,
            buffer_size_limit=2048,
        )
    return grad_in, grad_w
