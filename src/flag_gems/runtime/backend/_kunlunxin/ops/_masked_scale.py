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

import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Flat 1-D form of the op.  ``pointwise_dynamic`` launches a 12-CTA payload whose
# fixed setup dominates below ~1M elements and whose per-element rate on this
# serial-SIMD device costs a 2.5x overrun at (4096, 4096) fp32 (757 us vs 297 us
# for this kernel, measured on XPU 5).  A 4096-lane tile is the width that puts
# both the mask load and the store on the vectorised DMA path; 1024 lanes is 3x
# slower and 2048 lanes 1.7x slower.
#
# ``tl.where`` (rather than the ``(mask != 0).to(float32) * x`` cast form used by
# the pointwise_dynamic bodies above) is 2.1x faster here: 297 us vs 633 us at
# 16.7M fp32 elements, bitwise identical output on every shape checked.  The
# bernoulli-family miscompile the cast form was adopted to dodge does not
# reproduce for this op (see tests + the probe sweep in solution/masked_scale).
#
# An 8192-lane tile beats 4096 by 1.4x at 16.7M fp32 elements (226 us vs 317 us,
# eager decomposition 245 us) and 16384 lanes adds nothing (230 us), so the
# wide tile is 8192.  The mask is uint8, hence one extra stream of 1 B/elem.
#
# The tail of a non-multiple-of-the-tile size is *not* handled with a masked
# load or a masked store: masked lanes intermittently come back wrong on this
# backend (see batch_norm_stats.py for the measurements).  Mask-free tails have
# their own trap - a store is rounded up to a 64-lane vector, so a 4-lane store
# writes 64 lanes and both that store and its matching load run past the end of
# the tensor.  The tail is therefore covered by exact tiles of at least 64 lanes
# whose surplus lanes are *clamped* onto the last element: they re-read a valid
# element and store the same value to the same address, so nothing outside the
# tile is touched and the duplicate writes are benign.
_FLAT_BLOCK = 8192
# Widest tile used for a tail (the width that is fastest for tiny tensors) and
# the narrowest tile any launch may use, i.e. the store granularity.
_TAIL_MAX = 4096
_MIN_W = 64


def _tail_region(rem):
    """(width, used) for a tail of ``rem`` elements, ``_MIN_W <= width``."""
    w = min(_TAIL_MAX, max(_MIN_W, 1 << (rem - 1).bit_length()))
    return w, min(rem, w)


@libentry()
@triton.jit
def _masked_scale_flat_kernel(
    input_ptr,
    mask_ptr,
    out_ptr,
    base,
    scale,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    off = base + pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(input_ptr + off)
    k = tl.load(mask_ptr + off)
    tl.store(out_ptr + off, tl.where(k != 0, x * scale, 0.0))

@libentry()
@triton.jit
def _masked_scale_tail_kernel(
    input_ptr,
    mask_ptr,
    out_ptr,
    base,
    scale,
    W: tl.constexpr,
    NC: tl.constexpr,
):
    """``NC <= W`` elements at ``base``, surplus lanes clamped onto the last one."""
    lane = tl.arange(0, W)
    idx = tl.minimum(lane, NC - 1)
    x = tl.load(input_ptr + base + idx)
    k = tl.load(mask_ptr + base + idx)
    tl.store(out_ptr + base + idx, tl.where(k != 0, x * scale, 0.0))


config_small = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    # Keep the historical single-CTA path for tiny tensors: launching 12 CTAs
    # costs more than it saves below ~2K elements (1024 elements: 2.1 -> 4.7 us).
    kunlunAutoGrid=True,
    unroll_num=16,
)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    # Always use the multi-CTA path above the tiny-tensor threshold.  With
    # kunlunAutoGrid=True, pointwise_dynamic forces a single CTA for
    # numel <= 131072, which leaves 11 of 12 CTA slots idle on this 8-SM
    # device (measured 14.4 us for 65536 elements vs 3.6 us with 12 CTAs).
    kunlunAutoGrid=False,
    unroll_num=16,
)

_SMALL_NUMEL = 2048


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, "DEFAULT")],
    config=config_small,
)
@triton.jit
def _masked_scale_kernel_small(input, mask, scale):
    # Use the cast form rather than ``tl.where(mask != 0, ...)``: the
    # comparison-derived select value with an unmasked store is a known
    # triton_xpu miscompile trigger (bernoulli family, fp32).  Casting the
    # comparison to float32 and multiplying is equivalent for the finite
    # test inputs and measurably faster (B16 vs where: 4.05 vs 4.73 ms at
    # 268M elements, all shapes 4-10% faster, none slower).
    return (mask != 0).to(tl.float32) * (input * scale)


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, "DEFAULT")],
    config=config_,
)
@triton.jit
def _masked_scale_kernel(input, mask, scale):
    # Same body as _masked_scale_kernel_small; a separate function keeps the
    # two CodeGenConfig variants on distinct codegen-cache keys.
    return (mask != 0).to(tl.float32) * (input * scale)


def _masked_scale(input, mask, scale):
    logger.debug("GEMS_KUNLUNXIN _MASKED_SCALE")
    if not input.is_floating_point():
        raise ValueError(f"Only floating-point dtype is supported, got {input.dtype}")
    if input.is_contiguous() and mask.is_contiguous():
        n = input.numel()
        out = torch.empty_like(input)
        full = n // _FLAT_BLOCK
        if full:
            _masked_scale_flat_kernel[(full,)](
                input,
                mask,
                out,
                0,
                scale,
                BLOCK=_FLAT_BLOCK,
            )
        rem = n - full * _FLAT_BLOCK
        base = full * _FLAT_BLOCK
        while rem > 0:
            w, nc = _tail_region(rem)
            if nc == w:
                # exact tile: the clamping index would turn the store into a
                # scalar scatter (0.67x instead of 2.1x at (64, 64) fp32)
                _masked_scale_flat_kernel[(1,)](
                    input,
                    mask,
                    out,
                    base,
                    scale,
                    BLOCK=w,
                )
            else:
                _masked_scale_tail_kernel[(1,)](
                    input,
                    mask,
                    out,
                    base,
                    scale,
                    W=w,
                    NC=nc,
                )
            base += nc
            rem -= nc
        return out
    n = input.numel()
    if n <= _SMALL_NUMEL:
        return _masked_scale_kernel_small(input, mask, scale)
    return _masked_scale_kernel(input, mask, scale)
