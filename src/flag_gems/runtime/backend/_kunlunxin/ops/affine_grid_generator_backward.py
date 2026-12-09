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

"""Kunlunxin (XPU) affine_grid_generator_backward.

The generic implementation launches ``grid=(N,)`` (all 6/12 grad_theta
elements for a whole batch element in one program). On this backend a small
grid leaves most of the cores idle, so the kernel is dominated by one core
walking ``H`` (or ``D*H``) rows serially.

This override splits the work twice:

* 2-D: each program owns a flat tile of grid points of one batch element
  (``grid=(N, cdiv(H*W, tile))``, ``tile = min(4096, next_pow2(H*W))`` floored
  at 1024), produces six partial sums per tile, and a second kernel folds the
  tile partials of a batch. Tiling the point list keeps every core busy for the
  measured ``N=1..32`` cases and removes the strided ``h``-walk of the generic
  kernel.
* 3-D: each program reduces one ``(n, d, h)`` row into twelve partials; the row
  is fetched as ONE contiguous masked block (``3*W`` lanes) and the channels
  are separated with per-lane selects, because a straight-line stride-3 gather
  (``base + k*w + ch``) is mis-compiled on this backend (the first gather
  ignores its mask and reads past the row).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_TILE2D = 4096
_BLOCK = 1024
_MAX_ROWS = 1024
_INT32_SAFE = 1 << 30


@triton.jit
def _agb2d_partial_kernel(
    g_ptr,
    part_ptr,
    hw,
    W,
    H,
    T,
    align_corners: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (batch, tile of ``H*W`` grid points).

    ``grad_output`` is ``[N, H, W, 2]``, so point ``idx`` is the two floats at
    ``idx * 2``; the tile is a flat run of points, which turns the ``H``-walk of
    the generic kernel into straight-line loads. Six partial sums per tile are
    written contiguously as ``[b, t, 6]`` for ``_agb2d_reduce_kernel``.
    """
    b = tl.program_id(0)
    t = tl.program_id(1)
    idx = t * BLOCK + tl.arange(0, BLOCK)
    m = idx < hw
    base = b * (hw * 2) + idx * 2
    g0 = tl.load(g_ptr + base, mask=m, other=0.0).to(tl.float32)
    g1 = tl.load(g_ptr + base + 1, mask=m, other=0.0).to(tl.float32)

    wf = (idx % W).to(tl.float32)
    hf = (idx // W).to(tl.float32)
    if align_corners:
        x = tl.where(W > 1, 2.0 * wf / (W - 1) - 1.0, 0.0)
        y = tl.where(H > 1, 2.0 * hf / (H - 1) - 1.0, 0.0)
    else:
        x = (2.0 * wf + 1.0) / W - 1.0
        y = (2.0 * hf + 1.0) / H - 1.0

    z = tl.zeros((BLOCK,), dtype=tl.float32)
    out = part_ptr + (b * T + t) * 6
    tl.store(out + 0, tl.sum(tl.where(m, g0 * x, z)))
    tl.store(out + 1, tl.sum(tl.where(m, g0 * y, z)))
    tl.store(out + 2, tl.sum(tl.where(m, g0, z)))
    tl.store(out + 3, tl.sum(tl.where(m, g1 * x, z)))
    tl.store(out + 4, tl.sum(tl.where(m, g1 * y, z)))
    tl.store(out + 5, tl.sum(tl.where(m, g1, z)))


@triton.jit
def _agb2d_reduce_kernel(part_ptr, out_ptr, T, TT6: tl.constexpr):
    """One program per batch: fold the batch's ``T*6`` partials.

    The partials of one batch are one contiguous run, so they are read as a
    single vector and de-interleaved with ``lane % 6`` (a scalar loop costs
    ~0.6us per GM load on XPU).
    """
    b = tl.program_id(0)
    n = T * 6
    k = tl.arange(0, TT6)
    v = tl.load(part_ptr + b * n + k, mask=k < n, other=0.0)
    lane = k % 6
    z = tl.zeros((TT6,), dtype=tl.float32)
    o = out_ptr + b * 6
    tl.store(o + 0, tl.sum(tl.where(lane == 0, v, z)))
    tl.store(o + 1, tl.sum(tl.where(lane == 1, v, z)))
    tl.store(o + 2, tl.sum(tl.where(lane == 2, v, z)))
    tl.store(o + 3, tl.sum(tl.where(lane == 3, v, z)))
    tl.store(o + 4, tl.sum(tl.where(lane == 4, v, z)))
    tl.store(o + 5, tl.sum(tl.where(lane == 5, v, z)))


def _tile(width):
    """Smallest power-of-two tile covering ``width`` lanes, floored at 64.

    ``tl.sum`` below 64 lanes mis-compiles on this backend, hence the floor.
    """
    return max(64, triton.next_power_of_2(width))


@triton.jit
def _affine_grid_generator_backward_3d_partial_kernel(
    grad_output_ptr,
    partial_ptr,
    H,
    W,
    D,
    align_corners: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per (n, d, h) row of grad_output[N, D, H, W, 3]."""
    pid = tl.program_id(0)
    rows = D * H
    n = pid // rows
    row = pid % rows
    d = row // H
    h = row % H

    e = tl.arange(0, BLOCK)
    live = e < 3 * W
    g = tl.load(grad_output_ptr + pid * (3 * W) + e, mask=live, other=0.0).to(
        tl.float32
    )

    w = e // 3
    den_w = tl.maximum(W - 1, 1)
    if align_corners:
        xc = tl.where(W > 1, 2.0 * w.to(tl.float32) / den_w - 1.0, 0.0)
        den_h = tl.maximum(H - 1, 1)
        yc = tl.where(H > 1, 2.0 * h.to(tl.float32) / den_h - 1.0, 0.0)
        den_d = tl.maximum(D - 1, 1)
        zc = tl.where(D > 1, 2.0 * d.to(tl.float32) / den_d - 1.0, 0.0)
    else:
        xc = (2.0 * w.to(tl.float32) + 1.0) / W - 1.0
        yc = (2.0 * h.to(tl.float32) + 1.0) / H - 1.0
        zc = (2.0 * d.to(tl.float32) + 1.0) / D - 1.0

    c = e % 3
    g0 = tl.where(c == 0, g, 0.0)
    g1 = tl.where(c == 1, g, 0.0)
    g2 = tl.where(c == 2, g, 0.0)

    s0 = tl.sum(g0)
    s0x = tl.sum(g0 * xc)
    s1 = tl.sum(g1)
    s1x = tl.sum(g1 * xc)
    s2 = tl.sum(g2)
    s2x = tl.sum(g2 * xc)

    p = partial_ptr + n * 12 * rows + row
    tl.store(p + 0 * rows, s0x)
    tl.store(p + 1 * rows, s0 * yc)
    tl.store(p + 2 * rows, s0 * zc)
    tl.store(p + 3 * rows, s0)
    tl.store(p + 4 * rows, s1x)
    tl.store(p + 5 * rows, s1 * yc)
    tl.store(p + 6 * rows, s1 * zc)
    tl.store(p + 7 * rows, s1)
    tl.store(p + 8 * rows, s2x)
    tl.store(p + 9 * rows, s2 * yc)
    tl.store(p + 10 * rows, s2 * zc)
    tl.store(p + 11 * rows, s2)


@triton.jit
def _affine_grid_generator_backward_fold12_kernel(
    partial_ptr,
    out_ptr,
    ROWS,
    BLOCK: tl.constexpr,
):
    n = tl.program_id(0)
    r = tl.arange(0, BLOCK)
    live = r < ROWS
    p = partial_ptr + n * 12 * ROWS + r
    o = out_ptr + n * 12
    tl.store(o + 0, tl.sum(tl.load(p + 0 * ROWS, mask=live, other=0.0)))
    tl.store(o + 1, tl.sum(tl.load(p + 1 * ROWS, mask=live, other=0.0)))
    tl.store(o + 2, tl.sum(tl.load(p + 2 * ROWS, mask=live, other=0.0)))
    tl.store(o + 3, tl.sum(tl.load(p + 3 * ROWS, mask=live, other=0.0)))
    tl.store(o + 4, tl.sum(tl.load(p + 4 * ROWS, mask=live, other=0.0)))
    tl.store(o + 5, tl.sum(tl.load(p + 5 * ROWS, mask=live, other=0.0)))
    tl.store(o + 6, tl.sum(tl.load(p + 6 * ROWS, mask=live, other=0.0)))
    tl.store(o + 7, tl.sum(tl.load(p + 7 * ROWS, mask=live, other=0.0)))
    tl.store(o + 8, tl.sum(tl.load(p + 8 * ROWS, mask=live, other=0.0)))
    tl.store(o + 9, tl.sum(tl.load(p + 9 * ROWS, mask=live, other=0.0)))
    tl.store(o + 10, tl.sum(tl.load(p + 10 * ROWS, mask=live, other=0.0)))
    tl.store(o + 11, tl.sum(tl.load(p + 11 * ROWS, mask=live, other=0.0)))


def _generic_impl(*args):
    from flag_gems.ops.affine_grid_generator_backward import (
        affine_grid_generator_backward as _generic,
    )

    return _generic(*args)


def affine_grid_generator_backward(grad_output, size, align_corners):
    logger.debug("GEMS_KUNLUNXIN AFFINE_GRID_GENERATOR_BACKWARD")

    if grad_output.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return _generic_impl(grad_output, size, align_corners)

    grad_output = grad_output.contiguous()
    N = int(size[0])

    if len(size) == 4:
        H, W = int(size[2]), int(size[3])
        hw = H * W
        # A tile wider than the point list only wastes lanes (the 32x32 case is
        # 1.5x slower with a fixed 4096-lane tile); above 4096 lanes the
        # strided loads are better served by more programs.
        tile = min(_TILE2D, max(1024, triton.next_power_of_2(hw))) if hw else 0
        t_tiles = (hw + tile - 1) // tile if tile else 0
        # The flat point index is int32 arithmetic; keep the partial vector a
        # single reduce program and stay away from index overflow.
        if hw == 0 or N * hw * 2 >= _INT32_SAFE or t_tiles * 6 > 8192:
            return _generic_impl(grad_output, size, align_corners)
        out = torch.empty(N, 2, 3, device=grad_output.device, dtype=grad_output.dtype)
        part = torch.empty(
            N * t_tiles * 6, device=grad_output.device, dtype=torch.float32
        )
        _agb2d_partial_kernel[(N, t_tiles)](
            grad_output,
            part,
            hw,
            W,
            H,
            t_tiles,
            align_corners,
            BLOCK=tile,
            num_warps=4,
        )
        _agb2d_reduce_kernel[(N,)](
            part,
            out,
            t_tiles,
            TT6=triton.next_power_of_2(t_tiles * 6),
            num_warps=1,
        )
        return out

    D, H, W = int(size[2]), int(size[3]), int(size[4])
    rows = D * H
    blk = _tile(3 * W)
    if rows > _MAX_ROWS or blk > _BLOCK or N * rows == 0:
        return _generic_impl(grad_output, size, align_corners)
    out = torch.empty(N, 3, 4, device=grad_output.device, dtype=grad_output.dtype)
    partial = torch.empty(N * 12 * rows, device=grad_output.device, dtype=torch.float32)
    _affine_grid_generator_backward_3d_partial_kernel[(N * rows,)](
        grad_output,
        partial,
        H,
        W,
        D,
        align_corners,
        BLOCK=blk,
    )
    _affine_grid_generator_backward_fold12_kernel[(N,)](
        partial, out, rows, BLOCK=_tile(rows)
    )
    return out
