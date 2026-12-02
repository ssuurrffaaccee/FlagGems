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

"""Kunlunxin (XPU) cumulative_trapezoid.

The generic implementation deliberately switches to a *fully serial* kernel on
this backend (``_SERIAL_SCAN = vendor_name == "kunlunxin"``); measured
(1024,1024) fp16 = 189.5 ms/call. Everything here is a row-wise prefix sum.

The trapezoid prefix has a closed form in terms of the *inclusive* row prefix
``Q[j] = sum_{t<=j} y[t]`` of the shifted sequence, and the shift can be paid on
either side of the scan:

    out[j] = dx/2 * (y[0] + y[j+1] + 2 * sum_{t=1..j} y[t])
           = dx/2 * (2 * Q[j+1] - y[j+1] - y[0])          (shifted load)
           = dx/2 * (2 * T[j]   - y[j+1] + y[0]),
             T[j] = sum_{t=1..j+1} y[t]                     (shifted load, one stream)

Both write ``out[j]`` at lane ``j``, so the store is affine; only the load is
offset by one element, which this backend charges ~0.036 ns/element for, while a
store shifted by one element (or a per-row shifted store address) costs 7-10x
(measured: 2018us -> 20764us at [4096, 4096] fp16). Hence the load-side shift.

Two measured cost laws drive the routing (all do_bench us on XPU 5):

* **A ``tl.cumsum`` costs ~0.45us per row, independent of the tile width**
  (1024 lanes 0.457us, 4096 lanes 0.505us); folding several rows into a 2-D tile
  or a wider 1-D tile does *not* amortise it ([1024,1024]: MB=1 458us, MB=4
  460us, MB=32 478us). So "one program per row" costs R * 0.45us, which is the
  wall for large R.
* **A flat *segmented* scan over many rows at once is ~0.14 ns/element**, i.e.
  3x cheaper per element than the per-row scan. Its only problem is the output:
  consecutive output rows are one element shorter than the input rows, so a flat
  kernel cannot use an affine store (non-affine store measured 3.5x: [1024,1024]
  2229us against 210us), and a *periodic* store mask is worse still (12x).

The small path therefore splits the work: a flat segmented scan with an **affine
store into a padded copy of the input** (``tmp``, same (rows, D) layout, holding
``out[r, j]`` at ``tmp[r, j+1]``), then a flat compaction ``out[i] = tmp[i + i//K
+ 1]``. The compaction's ``i // K`` must stay a *runtime* division: with ``K`` a
``tl.constexpr`` this backend miscompiles the address into a vectorised load and
returns wrong elements (17.9us but 2032 bad of 1046529 at [1024,1024] fp32).

Routing (measured, fp16/fp32):

* ``D`` a power of two, ``D <= 1024`` and ``rows * D >= 16384`` -> two-pass:
  [1024,1024] 560 -> 256us, [256,256] 79 -> 30us. The padded scan needs
  ``BLOCK % D == 0`` (a row split across two tiles loses the scan carry), and
  the compaction needs a runtime ``K``.
* everything else -> one program per row with one offset-1 load: [4096,4096]
  2096 -> 1902us, [1024,65536] 3132 -> 2714us, and for narrow rows, where a
  per-row program is cheap, it is better than the flat kernel everywhere
  ([64,64] 29 -> 14us, [4,4] 9.2 -> 5.8us). The tile is
  ``max(next_pow2(K), 1024)``: narrower tiles silently mis-compute (see
  KERNEL_OPT_EXPERIENCE.md), while a wide masked tile is correct *and* fast
  ([4,4] 5.8us with 1024 lanes).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Two-pass (padded flat scan + compaction) is the win for short rows: its cost
# is per element (~0.25 ns/e), the per-row kernel's is per row (~0.45us), so it
# only pays off while one row is short. [2048,2048] is already a wash
# (1010 vs 1240us fp16, 987 vs 780us fp32), [4096,4096] loses 2x.
#
# v5: the compaction pass is gone. Its only job was to turn the padded
# ``(rows, D)`` buffer into a contiguous ``(rows, D-1)`` one; returning
# ``tmp.view(rows, D)[..., 1:]`` (a strided view, same values) does the same
# for free, and the padded scan is now the *whole* op. Measured [1024,1024]
# fp16: two-pass 320us -> 121us, fp32 322 -> 117; [256,256] 31 -> 15.6;
# [2048,2048] 1105 (row path) -> 121; [64,64] 13.9 (row path) -> 7.4. The
# padded tile is a multiple of ``D`` so no row is split; with the view there is
# no second launch, so the D <= 1024 / total >= 16384 gates are gone.
_VIEW_MAX_D = 8192
# Lanes per pad program. 8192 is the flat optimum from 65536 elements up
# ([1024,1024] 121us against 167 at 2048 and 169 at 16384); below that there
# are fewer rows than that and a narrower tile keeps every core busy
# ([64,64] 1024 lanes 7.4us against 8.2 at 2048 and 10.5 at 4096).
_PAD_MIN_BLOCK = 2048
_PAD_MAX_BLOCK = 8192
_CT_BLOCK = 8192
# Widest row tile. Beyond 65536 lanes the scan stops compiling on this backend.
_ROW_MAX_LANES = 1 << 16
# Narrow 1-D scan tiles are unusable on this backend (widths 64/128/256/512
# silently mis-compute), so the row tile is never narrower than this.
_MIN_SCAN_LANES = 1024


@triton.jit
def _seg_add_combine(a_key, a_val, b_key, b_val):
    # Segmented inclusive sum over a non-decreasing key sequence: reset the
    # accumulator when the key changes, as every lane of a row shares its key.
    return b_key, b_val + tl.where(a_key == b_key, a_val, 0.0)


@triton.jit
def _cumtrapz_pad_kernel(
    y_ptr,
    tmp_ptr,
    total,
    D: tl.constexpr,
    dxh,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
):
    """Whole-op pass: flat segmented scan, affine store into ``tmp``.

    Lane ``i`` holds input element ``i`` of the ``(rows, D)`` view, so the row
    prefix ``Q`` comes from a segmented scan keyed on ``row = i // D``. Output
    element ``j`` of row ``r`` is produced by lane ``i = r*D + j + 1`` and
    written to ``tmp[i]``, i.e. to ``tmp[r, j + 1]``: the row's first slot keeps
    the (meaningless) lane ``i = r*D`` value and the caller drops it by
    returning ``tmp.view(rows, D)[..., 1:]``. That keeps the store a plain
    contiguous one, and the caller must pass a ``BLOCK`` that is a multiple of
    ``D`` so that no row is split between two tiles (a split row would restart
    its prefix at the tile boundary).

    ``FULL`` drops the tail mask when the grid covers ``total`` exactly; the
    shape mask is ~2/3 of a scan kernel's cost (see the mask law in
    KERNEL_OPT_EXPERIENCE.md).
    """
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    row = i // D
    if FULL:
        yv = tl.load(y_ptr + i).to(tl.float32)
        y0 = tl.load(y_ptr + row * D).to(tl.float32)
        _, q = tl.associative_scan((row, yv), 0, _seg_add_combine)
        v = dxh * (2.0 * q - yv - y0)
        tl.store(tmp_ptr + i, v.to(tmp_ptr.dtype.element_ty))
    else:
        mask = i < total
        yv = tl.load(y_ptr + i, mask=mask, other=0.0).to(tl.float32)
        y0 = tl.load(y_ptr + row * D, mask=mask, other=0.0).to(tl.float32)
        _, q = tl.associative_scan((row, yv), 0, _seg_add_combine)
        v = dxh * (2.0 * q - yv - y0)
        tl.store(tmp_ptr + i, v.to(tmp_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cumtrapz_compact_kernel(
    tmp_ptr,
    out_ptr,
    total_out,
    K,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Small-tensor pass 2: ``out[i] = tmp[i + i // K + 1]``.

    ``K`` is deliberately a runtime argument: with ``K`` constexpr this backend
    miscompiles the gather into a vectorised load (fast but wrong, see the
    module docstring).
    """
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < total_out
    row = i // K
    v = tl.load(tmp_ptr + i + row + 1, mask=mask, other=0.0)
    tl.store(out_ptr + i, v, mask=mask)


@triton.jit
def _cumtrapz_row_kernel(
    y_ptr,
    out_ptr,
    K,
    dxh,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Large-tensor path: one row per program, whole row in one tile.

    ``BLOCK`` is the widest tile the row allows, which is what matters here:
    the cost per row barely moves between a 1024- and a 65536-lane tile, but a
    row split over several programs pays the scan cost several times. The
    shifted load ``y[j + 1]`` stays inside the row for every live lane
    (``j < K = D - 1``), so it never needs an address clamp; ``y[0]`` is a
    scalar load.
    """
    row = tl.program_id(0)
    yb = y_ptr + row * D
    j = tl.arange(0, BLOCK)
    m = j < K
    b = tl.load(yb + j + 1, mask=m, other=0.0).to(tl.float32)
    y0 = tl.load(yb).to(tl.float32)
    t = tl.cumsum(b, 0)
    tl.store(
        out_ptr + row * K + j,
        (dxh * (2.0 * t - b + y0)).to(out_ptr.dtype.element_ty),
        mask=m,
    )


def _generic_impl(y, dx, dim):
    from flag_gems.ops.cumulative_trapezoid import cumulative_trapezoid as _generic

    return _generic(y, dx=dx, dim=dim)


def cumulative_trapezoid(y, *, dx=1, dim=-1):
    logger.debug("GEMS_KUNLUNXIN CUMULATIVE_TRAPEZOID")

    ndim = y.dim()
    d = dim + ndim if dim < 0 else dim
    if (
        ndim == 0
        or d != ndim - 1
        or not y.is_contiguous()
        or y.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return _generic_impl(y, dx, dim)

    D = int(y.shape[d])
    K = D - 1 if D > 1 else 0
    rows = int(y.numel()) // D if D > 0 else 0
    if K <= 0 or rows == 0:
        return torch.empty([*y.shape[:-1], K], dtype=y.dtype, device=y.device)

    total = rows * D
    if total > 0x7FFFFFFF or K >= _ROW_MAX_LANES:
        return _generic_impl(y, dx, dim)

    # Output shape straight away: the padded scan allocates the (rows, D)
    # buffer and the op returns a strided view of it, so there is no second
    # allocation and no compaction launch.
    dxh = 0.5 * float(dx)
    pow2 = D & (D - 1) == 0

    if pow2 and D <= _VIEW_MAX_D:
        # One launch: padded flat segmented scan, ``out`` is ``tmp[..., 1:]``.
        # ``BLOCK`` must be a multiple of ``D`` (no row may straddle two tiles).
        blk = _PAD_MAX_BLOCK if total >= (1 << 16) else max(D, 1024)
        blk = min(blk, _PAD_MAX_BLOCK)
        tmp = torch.empty(total, dtype=y.dtype, device=y.device)
        _cumtrapz_pad_kernel[((total + blk - 1) // blk,)](
            y, tmp, total, D, dxh, blk, total % blk == 0
        )
        return tmp.view(*y.shape[:-1], D)[..., 1:]

    out = torch.empty(y.shape[:-1] + (K,), dtype=y.dtype, device=y.device)
    block = 1 << (K - 1).bit_length() if K > 1 else 1
    if block < _MIN_SCAN_LANES:
        block = _MIN_SCAN_LANES
    _cumtrapz_row_kernel[(rows,)](y, out, K, dxh, D, block)
    return out
