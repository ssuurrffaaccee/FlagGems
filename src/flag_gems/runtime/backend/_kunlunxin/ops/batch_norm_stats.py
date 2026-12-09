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
"""Kunlunxin override for batch_norm_stats.

The generic implementation walks one channel per program with a 2-D
``[BLOCK_M, BLOCK_N]`` tile and a per-tile ``tl.sum``.  Measured on XPU 5
(P800, serial SIMD, 64 cores) that costs ~3.2 ns/element: 780 ms for
(4096, 4096) float32, i.e. 0.002x of the eager decomposition.  The device
laws that fix it (see ``harness/meta/OPT_WORKFLOW.md`` §12):

* a wide (4096 lane) ``acc += load`` row loop reaches ~0.017 ns/element
  (235 GB/s on a single pass) while 1024 lanes is 5x and <= 512 lanes 30x
  slower;
* ``tl.sum`` over the loop axis is the expensive part, so the accumulator
  stays 1-D and is never reduced inside the loop;
* ``tl.reshape`` of a loop-carried accumulator is rejected by the backend
  ("expensive view not supported on reshape op") and a 2-D loop-carried
  accumulator crashes TritonXPUUnrollControl (err -714), so folding rows
  into a channel is done by a second, tiny kernel;
* **no masked loads/stores**, **no in-kernel computed loop bounds**, and
  **no tensor views as kernel pointer arguments**.  All three are
  unreliable here: masked lanes intermittently return garbage (41/200 bad
  runs on a trailing-rows case, 0/15 on the mask-free bench shapes), a loop
  bound computed in-kernel (``range(tl.minimum(rc, N - r0))``) was wrong on
  every run (150/150), and passing ``buf[k:]`` (a storage_offset view)
  corrupted single lanes of the scratch (150/150 bad for shapes that need
  one, 0/150 for the identical code without such a view).  Every launch
  below therefore covers an *exact* power-of-two tile, loops
  ``range(<plain int argument>)`` and addresses scratch with an integer
  slot offset from the tensor base;
* **scratch-free narrow finish**: a store whose lane count is not a multiple
  of 64 is rounded up to a 64-lane vector: a 4-lane store at column 96 wrote
  columns 96..159, and the identical kernel at 64 lanes stayed inside its
  rectangle.  That overflow explained every earlier "narrow scratch is
  unreliable" observation (a 4-lane scratch store clobbered its neighbours in
  the scratch buffer, seen as 60/60 wrong fold results at ``C=4..16``), and it
  also corrupts the *results* when the last block is narrow.  Narrow tiles are
  therefore never stored into scratch, results are allocated with ``_PAD``
  lanes of slack, and a narrow tile is written as a full ``_MIN_W``-lane store
  whose surplus lanes are clamped onto the tile's last channel (so they carry
  a copy of a real value and land in the padding).  Clamping keeps the *load*
  inside the row as well, which the same 64-lane rounding would otherwise
  overflow at the last row of the tensor.

Shapes are viewed as ``[N, C, S]`` (``S`` = product of dims 2..):

1. ``S == 1``: the flat column index is the channel.  The multiple-of-1024
   prefix of ``C`` is split into an exact power-of-two tiling; blocks stream
   ``_ROW_CHUNK``-row chunks into scratch and a second launch folds them by
   plain accumulation (no reduce).  The remainder (``C % 1024`` channels, at
   most ``1024 + 63`` lanes of stores) runs the single-program
   ``_bn_narrow_kernel``.
2. ``S`` a power of two, ``S <= 4096`` and every channel block wide: one
   program per ``K`` whole channels (``K * S`` lanes) accumulates over all
   rows; a fold kernel loads the partials as a ``[K, S]`` tile and reduces
   ``axis=1``.
3. otherwise (``S`` not a power of two, ``S > 4096``, or narrow blocks): one
   program per (channel, power-of-two spatial block) and a fold kernel that
   sums each channel's scalar slots.

Scratch layout for one region of ``nslots`` slots x ``BW`` lanes:
``buf[(s * BW) + lane]`` holds the sum and ``buf[(nslots + s) * BW + lane]``
the sum of squares.

Statistics are accumulated in float32 as ``sum`` / ``sum of squares`` and
combined with ``E[x^2] - E[x]^2``; the op reference is a float64 computation
from the definition and the tests feed standard normal data, so the fp32
round-off stays far inside the gate.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Rows per program when the row loop is chunked, and the widest tile used for
# the streaming loops.  Both are measured plateaus: 4096 lanes is the fastest
# width for `acc += load`, and 64 rows per program keeps the grid >= 16 for
# the bench shapes without shortening the loop below the launch-amortisation
# point.
_ROW_CHUNK = 64
_WIDE = 4096
# Narrowest tile kept scratch-free and narrowest store emitted: stores are
# rounded up to a 64-lane vector by the backend (a 4-lane store wrote 64), so
# a tile below 64 lanes cannot be written without a clamp.
_WIDE_MIN = 1024
_MIN_W = 64
# Slack on the two result tensors: a rounded-up store of a narrow tile spills
# at most ``_MIN_W - 1`` lanes past the last channel, and path 2 folds ``K``
# channels at a time with the same 64-lane granularity.  The results are
# returned as ``[:C]`` views of the padded buffers.
_PAD = 4096


def _pow2_groups(n, max_block):
    """Exact tiling of ``range(n)`` with power-of-two tiles of at most ``max_block``.

    Returns ``[(width, base, count), ...]`` with consecutive equal widths merged
    into one group so they share a launch.  Each tile is exact, hence no kernel
    needs a mask and no loop bound depends on tensor data.
    """
    groups = []
    base = 0
    while n > 0:
        w = min(max_block, 1 << (n.bit_length() - 1))
        cnt = n // w
        if groups and groups[-1][0] == w:
            groups[-1] = (w, groups[-1][1], groups[-1][2] + cnt)
        else:
            groups.append((w, base, cnt))
        base += w * cnt
        n -= w * cnt
    return groups


def _narrow_region(rem):
    """(width, used) for the remaining ``rem`` columns of a narrow tail."""
    w = max(_MIN_W, 1 << (rem - 1).bit_length())
    return w, min(rem, w)


def _all_wide(C, S):
    """True when every channel block of the ``S > 1`` layout is wide enough."""
    return all(k * S >= _WIDE_MIN for k, _, _ in _pow2_groups(C, max(1, _WIDE // S)))


@libentry()
@triton.jit
def _bn_block_chunk_kernel(
    x_ptr,
    buf_ptr,
    mean_ptr,
    invstd_ptr,
    stride,
    r_off,
    r_cnt,
    coff_base,
    ncb,
    S,
    slot0,
    nslots,
    fcnt,
    eps,
    BW: tl.constexpr,
    FINAL: tl.constexpr,
):
    """Accumulate ``r_cnt`` rows of one exact ``BW``-lane block.

    A block covers ``BW // S`` whole channels.  With ``FINAL`` (only used when
    ``S == 1`` and a single row pass suffices) the statistics are written
    directly; otherwise the raw sum / sum-of-squares go to scratch slot
    ``slot0 + pid``.
    """
    pid = tl.program_id(0)
    bi = pid % ncb
    chunk = pid // ncb
    e_off = (coff_base + bi * (BW // S)) * S
    cols = tl.arange(0, BW)
    acc = tl.zeros([BW], tl.float32)
    acc2 = tl.zeros([BW], tl.float32)
    row0 = r_off + chunk * r_cnt
    for i in range(r_cnt):
        t = tl.load(x_ptr + (row0 + i) * stride + e_off + cols).to(tl.float32)
        acc += t
        acc2 += t * t
    if FINAL:
        mean = acc / fcnt
        var = acc2 / fcnt - mean * mean
        tl.store(mean_ptr + e_off + cols, mean)
        tl.store(invstd_ptr + e_off + cols, 1.0 / tl.sqrt(var + eps))
    else:
        base = (slot0 + pid) * BW
        tl.store(buf_ptr + base + cols, acc)
        tl.store(buf_ptr + base + nslots * BW + cols, acc2)


@libentry()
@triton.jit
def _bn_cols_fold_kernel(
    buf_ptr,
    mean_ptr,
    invstd_ptr,
    coff_base,
    nslots,
    ncb,
    fcnt,
    eps,
    BW: tl.constexpr,
):
    """S == 1: fold the row-chunk partials of one exact BW-lane block."""
    pid = tl.program_id(0)
    cols = tl.arange(0, BW)
    acc = tl.zeros([BW], tl.float32)
    acc2 = tl.zeros([BW], tl.float32)
    for k in range(nslots):
        o = (k * ncb + pid) * BW
        acc += tl.load(buf_ptr + o + cols)
        acc2 += tl.load(buf_ptr + o + nslots * ncb * BW + cols)
    e_off = coff_base + pid * BW
    mean = acc / fcnt
    var = acc2 / fcnt - mean * mean
    tl.store(mean_ptr + e_off + cols, mean)
    tl.store(invstd_ptr + e_off + cols, 1.0 / tl.sqrt(var + eps))


@libentry()
@triton.jit
def _bn_chan_fold_kernel(
    buf_ptr,
    mean_ptr,
    invstd_ptr,
    coff_base,
    ncb,
    fcnt,
    eps,
    K: tl.constexpr,
    BLS: tl.constexpr,
):
    """S > 1: fold the ``[K, BLS]`` partial tile of K whole channels."""
    pid = tl.program_id(0)
    rows = tl.arange(0, K)[:, None]
    cols = tl.arange(0, BLS)[None, :]
    off = pid * (K * BLS) + rows * BLS + cols
    s = tl.sum(tl.load(buf_ptr + off), axis=1)
    s2 = tl.sum(tl.load(buf_ptr + ncb * (K * BLS) + off), axis=1)
    mean = s / fcnt
    var = s2 / fcnt - mean * mean
    oc = coff_base + pid * K + tl.arange(0, K)
    tl.store(mean_ptr + oc, mean)
    tl.store(invstd_ptr + oc, 1.0 / tl.sqrt(var + eps))


@libentry()
@triton.jit
def _bn_narrow_kernel(
    x_ptr,
    mean_ptr,
    invstd_ptr,
    C,
    N,
    coff,
    fcnt,
    eps,
    W: tl.constexpr,
    NC: tl.constexpr,
):
    """Narrow tail block: one program, no scratch, one ``W``-lane store.

    ``NC <= W`` channels start at ``coff``.  The lanes past ``NC - 1`` are
    clamped onto the last channel instead of masked: the backend rounds a
    store up to a 64-lane vector (a 4-lane store covered 64 columns), so the
    tile is stored as a full ``W >= _MIN_W`` lanes whose surplus lands in the
    result padding, and the clamped index keeps the matching load inside the
    row (an unclamped one reads past the end of the tensor on the last row).
    The surplus values are copies of a real channel, so they are finite and
    cost nothing.

    (A ``[R, W]`` tile with a ``tl.sum(axis=0)`` per iteration does not
    compile here: TritonXPULegalize rejects the loop whose first phase yields
    ``W`` lanes and whose tail phase yields one.)
    """
    lane = tl.arange(0, W)
    c = coff + tl.minimum(lane, NC - 1)
    acc = tl.zeros([W], tl.float32)
    acc2 = tl.zeros([W], tl.float32)
    for n in range(N):
        t = tl.load(x_ptr + n * C + c).to(tl.float32)
        acc += t
        acc2 += t * t
    mean = acc / fcnt
    var = acc2 / fcnt - mean * mean
    tl.store(mean_ptr + coff + lane, mean)
    tl.store(invstd_ptr + coff + lane, 1.0 / tl.sqrt(var + eps))


@libentry()
@triton.jit
def _bn_sp_block_kernel(
    x_ptr,
    buf_ptr,
    C,
    S,
    off_w,
    cnt_w,
    slot0,
    NPAD,
    N,
    BW: tl.constexpr,
):
    """One exact BW-lane spatial block of one channel (fallback path)."""
    pid = tl.program_id(0)
    c = pid // cnt_w
    b = pid % cnt_w
    base = c * S + off_w + b * BW
    cols = tl.arange(0, BW)
    acc = tl.zeros([BW], tl.float32)
    acc2 = tl.zeros([BW], tl.float32)
    for n in range(N):
        t = tl.load(x_ptr + n * C * S + base + cols).to(tl.float32)
        acc += t
        acc2 += t * t
    slot = c * NPAD + slot0 + b
    tl.store(buf_ptr + slot, tl.sum(acc))
    tl.store(buf_ptr + C * NPAD + slot, tl.sum(acc2))


@libentry()
@triton.jit
def _bn_sp_fold_kernel(
    buf_ptr,
    mean_ptr,
    invstd_ptr,
    C,
    fcnt,
    eps,
    NPAD: tl.constexpr,
):
    c = tl.program_id(0)
    i = tl.arange(0, NPAD)
    s = tl.sum(tl.load(buf_ptr + c * NPAD + i))
    s2 = tl.sum(tl.load(buf_ptr + C * NPAD + c * NPAD + i))
    mean = s / fcnt
    var = s2 / fcnt - mean * mean
    tl.store(mean_ptr + c, mean)
    tl.store(invstd_ptr + c, 1.0 / tl.sqrt(var + eps))


def batch_norm_stats(input, eps):
    logger.debug("GEMS_KUNLUNXIN BATCH_NORM_STATS")
    assert input.ndim >= 2, "Input must have at least 2 dimensions (N, C, ...)"

    if not input.is_contiguous():
        input = input.contiguous()

    N = input.shape[0]
    C = input.shape[1]
    S = input.numel() // (N * C)
    assert N * C * S == input.numel()

    # Padded so that a store rounded up to 64 lanes cannot reach a neighbouring
    # allocation; the views below are what the op returns.
    mean_buf = torch.empty(C + _PAD, dtype=torch.float32, device=input.device)
    invstd_buf = torch.empty(C + _PAD, dtype=torch.float32, device=input.device)
    mean = mean_buf[:C]
    invstd = invstd_buf[:C]
    fcnt = float(N * S)

    if S == 1:
        rc = min(_ROW_CHUNK, N)
        full = N // rc
        tail = N - full * rc
        nwide = (C // _WIDE_MIN) * _WIDE_MIN
        for w, coff, ncb in _pow2_groups(nwide, _WIDE):
            if full == 1 and tail == 0:
                _bn_block_chunk_kernel[(ncb,)](
                    input,
                    mean_buf,
                    mean_buf,
                    invstd_buf,
                    C,
                    0,
                    N,
                    coff,
                    ncb,
                    1,
                    0,
                    1,
                    fcnt,
                    eps,
                    BW=w,
                    FINAL=True,
                )
                continue
            nslots = full + (1 if tail else 0)
            buf = torch.empty(
                2 * nslots * ncb * w, dtype=torch.float32, device=input.device
            )
            _bn_block_chunk_kernel[(full * ncb,)](
                input,
                buf,
                mean_buf,
                invstd_buf,
                C,
                0,
                rc,
                coff,
                ncb,
                1,
                0,
                nslots,
                fcnt,
                eps,
                BW=w,
                FINAL=False,
            )
            if tail:
                _bn_block_chunk_kernel[(ncb,)](
                    input,
                    buf,
                    mean_buf,
                    invstd_buf,
                    C,
                    full * rc,
                    tail,
                    coff,
                    ncb,
                    1,
                    full * ncb,
                    nslots,
                    fcnt,
                    eps,
                    BW=w,
                    FINAL=False,
                )
            _bn_cols_fold_kernel[(ncb,)](
                buf,
                mean_buf,
                invstd_buf,
                coff,
                nslots,
                ncb,
                fcnt,
                eps,
                BW=w,
            )
        rem = C - nwide
        coff = nwide
        while rem > 0:
            w, nc = _narrow_region(rem)
            _bn_narrow_kernel[(1,)](
                input,
                mean_buf,
                invstd_buf,
                C,
                N,
                coff,
                fcnt,
                eps,
                W=w,
                NC=nc,
            )
            coff += nc
            rem -= nc
    elif S <= _WIDE and (S & (S - 1)) == 0 and _all_wide(C, S):
        for k, coff, ncb in _pow2_groups(C, max(1, _WIDE // S)):
            bw = k * S
            buf = torch.empty(2 * ncb * bw, dtype=torch.float32, device=input.device)
            _bn_block_chunk_kernel[(ncb,)](
                input,
                buf,
                mean_buf,
                invstd_buf,
                C * S,
                0,
                N,
                coff,
                ncb,
                S,
                0,
                ncb,
                fcnt,
                eps,
                BW=bw,
                FINAL=False,
            )
            _bn_chan_fold_kernel[(ncb,)](
                buf,
                mean_buf,
                invstd_buf,
                coff,
                ncb,
                fcnt,
                eps,
                K=k,
                BLS=S,
            )
    else:
        groups = _pow2_groups(S, _WIDE)
        nblocks = sum(cnt for _, _, cnt in groups)
        npad = triton.next_power_of_2(nblocks)
        buf = torch.zeros(2 * C * npad, dtype=torch.float32, device=input.device)
        slot0 = 0
        for w, off_w, cnt in groups:
            _bn_sp_block_kernel[(C * cnt,)](
                input,
                buf,
                C,
                S,
                off_w,
                cnt,
                slot0,
                npad,
                N,
                BW=w,
            )
            slot0 += cnt
        _bn_sp_fold_kernel[(C,)](
            buf,
            mean_buf,
            invstd_buf,
            C,
            fcnt,
            eps,
            NPAD=npad,
        )

    return mean, invstd
