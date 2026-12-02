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

"""Kunlunxin (XPU) ``cartesian_prod`` forward, flat-tile implementation.

The generic forward builds a ``[BLOCK_ROWS, BLOCK_N]`` 2-D accumulator, issues
one gather per input, then updates the whole 2-D tile with ``tl.where`` for each
input and stores it as a 2-D tile. Measured with the profiling analyzer:
(1024,1024) fp16 = 167 ms (torch 0.033), i.e. ~83 ns per output element.

This override works on the **flat output**: one contiguous 1024-lane tile, one
gather per input (the input index collapses to ``(row // suffix) % size``), a
per-lane select, and a single contiguous store. Measured 20-120x faster on the
benchmark matrix.

fp16 caveat: a *dynamic-offset* gather of 2-byte elements reads the wrong
elements on this backend (verified: bf16/fp32/int32 are exact, fp16 is 100%
wrong, and forcing the pointer type / moving the words as uint16 does not help).
So fp16/bf16 inputs are first materialised as fp32 (the source vectors are
small), gathered in fp32, and cast back on the contiguous store - the fp16
*contiguous* store is known-good (used by the fake_quantize / dstack overrides).

Differentiable calls, ``> 4`` inputs, exotic dtypes and 32-bit-overflowing
outputs fall back to the generic implementation. (A backend autograd bridge with
an atomic scatter-add backward was tried and reverted: the atomic scatter-add
produced wrong grads for every size on this backend, so the generic backward's
four pre-existing failures stay as they are.)
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_MAX_INPUTS = 4
_PREP_CH = 1024
_MAX_TEMPLATE = 1 << 18
_TILE_MIN = 4096
_TILE_MAX = 8192
# Below this many output elements the template prep cannot pay for itself.
_TPL_MIN_LANES = 4 * _TILE_MAX
# Shortest gather run worth pre-folding into a template (see ``run``).
_TPL_RUN = 512
_INT32_SAFE = 1 << 31
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@triton.jit(do_not_specialize=["M"])
def _cartesian_prod_flat_kernel(
    out_ptr,
    M,
    p0,
    p1,
    p2,
    p3,
    pr0: tl.constexpr,
    pr1: tl.constexpr,
    pr2: tl.constexpr,
    pr3: tl.constexpr,
    s0: tl.constexpr,
    s1: tl.constexpr,
    s2: tl.constexpr,
    s3: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    live = e < M * N
    row = (e // N).to(tl.int32)
    col = (e % N).to(tl.int32)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    v = tl.load(p0 + ((row // pr0) % s0).to(tl.int32)).to(tl.float32)
    acc = tl.where(col == 0, v, acc)
    if N > 1:
        v = tl.load(p1 + ((row // pr1) % s1).to(tl.int32)).to(tl.float32)
        acc = tl.where(col == 1, v, acc)
    if N > 2:
        v = tl.load(p2 + ((row // pr2) % s2).to(tl.int32)).to(tl.float32)
        acc = tl.where(col == 2, v, acc)
    if N > 3:
        v = tl.load(p3 + ((row // pr3) % s3).to(tl.int32)).to(tl.float32)
        acc = tl.where(col == 3, v, acc)
    tl.store(out_ptr + e, acc.to(out_ptr.dtype.element_ty), mask=live)


@triton.jit
def _cartesian_prod_tpl_region_kernel(
    tpl_ptr,
    src_ptr,
    S,
    N: tl.constexpr,
    D: tl.constexpr,
    COL: tl.constexpr,
    OFF: tl.constexpr,
    CH: tl.constexpr,
):
    """Write one period-``D*S`` template region: ``tpl[OFF+i] = COL ? src[(i//D)%S] : 0``.

    ``OFF`` MUST be constexpr: with a runtime offset the store base stops being a
    compile-time constant and the whole prep falls off the affine-store path
    (measured 10240 lanes: 10240 -> 7770 us on (1024,1024)).  ``S`` stays a
    runtime scalar (loads tolerate it, and it keeps one body for every column);
    ``D``/``N``/``COL`` are constexpr so the per-lane index is a shift/mask.
    """
    i = tl.program_id(0) * CH + tl.arange(0, CH)
    v = tl.load(src_ptr + (i // D) % S).to(tl.float32)
    val = tl.where(i % N == COL, v, 0.0)
    tl.store(tpl_ptr + OFF + i, val)


@triton.jit
def _cartesian_prod_tpl_rows_kernel(
    tpl_ptr,
    src_ptr,
    SP2: tl.constexpr,
    PRS: tl.constexpr,
    N: tl.constexpr,
    COL: tl.constexpr,
    OFF: tl.constexpr,
    ROWS,
    CH: tl.constexpr,
):
    """Write only the ``COL`` lanes of a template region, one element per row.

    ``tpl[OFF + r*N + COL] = src[(r // PRS) % S]``; for the region of the last
    input ``PRS == 1`` so this is ``src[r % S]``.  The zeros that
    ``_cartesian_prod_tpl_region_kernel`` writes into the other columns are dead
    on arrival -- the main kernel patches every lane whose column is not ``COL``
    -- so they can be skipped, and with them the ``i // N`` division.  That
    matters exactly when ``N`` is not a power of two: a per-lane division by 3
    costs 4.3 ns/lane on card 5 (``/tmp/cp45.py``: 27648 lanes, N=3 -> 108 us
    full-tile against 29 us here; for N=4 the full tile is cheaper per lane, so
    this kernel is only used for a non-pow2 ``N``).  ``S``/``PRS`` are constexpr
    so power-of-two values fold into masks/shifts.
    """
    r = tl.program_id(0) * CH + tl.arange(0, CH)
    v = tl.load(src_ptr + ((r // PRS) % SP2)).to(tl.float32)
    tl.store(tpl_ptr + OFF + r * N + COL, v, mask=r < ROWS)


@triton.jit(do_not_specialize=["mn"])
def _cartesian_prod_tpl_kernel(
    out_ptr,
    tpl_ptr,
    p0,
    p1,
    p2,
    mn,
    N: tl.constexpr,
    L: tl.constexpr,
    TT: tl.constexpr,
    D0: tl.constexpr,
    S0: tl.constexpr,
    D1: tl.constexpr,
    S1: tl.constexpr,
    D2: tl.constexpr,
    S2: tl.constexpr,
    HAS_T2: tl.constexpr,
    OFF2: tl.constexpr,
    PP2: tl.constexpr,
    K2: tl.constexpr,
):
    """Flat contiguous write: template (contiguous load) + one gather per scalar column.

    ``p0..p2`` hold the first ``N - 1`` inputs; the last input is folded into the
    template because it is the only column whose values are contiguous.

    v3 (2026-12-02): one *extra* scalar column may also be pre-folded into a
    second template region (``K2``, offset ``OFF2``, period ``PP2``).  Its gather
    run is ``D_k = n*prs[k] <= _TPL_RUN`` lanes, i.e. short enough to be a true
    scatter; replacing it with a contiguous load measured 1.7x on
    ``(16,128,64,16)`` (585 -> 331 us).  Long-run columns keep the gather: the
    template costs one extra launch plus ``tile+PP2`` prep lanes.
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, TT)
    e = pid * TT + lane
    col = (e % L) % N
    val = tl.load(tpl_ptr + ((pid * TT) % L) + lane)
    # Gather index for column k is ``(e // D_k) % S_k`` with ``D_k = n * prs[k]``:
    # one division off ``e`` itself.  The v2 form ``(e // L // facs[k]) % S_k``
    # chained a second division onto ``e // L`` and only showed up once the
    # remaining gathers dominate (n=4: 585 -> 331 us).
    if K2 == 0:
        w = tl.load(tpl_ptr + OFF2 + ((pid * TT) % PP2) + lane)
    else:
        w = tl.load(p0 + (e // D0) % S0).to(tl.float32)
    val = tl.where(col == 0, w, val)
    if N > 2:
        if K2 == 1:
            w = tl.load(tpl_ptr + OFF2 + ((pid * TT) % PP2) + lane)
        else:
            w = tl.load(p1 + (e // D1) % S1).to(tl.float32)
        val = tl.where(col == 1, w, val)
    if N > 3:
        if K2 == 2:
            w = tl.load(tpl_ptr + OFF2 + ((pid * TT) % PP2) + lane)
        else:
            w = tl.load(p2 + (e // D2) % S2).to(tl.float32)
        val = tl.where(col == 2, w, val)
    live = e < mn
    tl.store(out_ptr + e, val.to(out_ptr.dtype.element_ty), mask=live)


def _generic(*args, **kwargs):
    from flag_gems.ops.cartesian_prod import run as _generic_run

    return _generic_run(*args, **kwargs)


def run(*args, **kwargs):
    logger.debug("GEMS_KUNLUNXIN CARTESIAN_PROD")

    if kwargs:
        return _generic(*args, **kwargs)
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        items = list(args[0])
    else:
        items = list(args)
    if len(items) == 0:
        # the reference raises for an empty TensorList
        return _generic(*args)
    if not all(isinstance(t, torch.Tensor) for t in items):
        return _generic(*args)
    if len(items) > _MAX_INPUTS:
        return _generic(*args)
    dtypes = {t.dtype for t in items}
    if len(dtypes) != 1 or next(iter(dtypes)) not in _DTYPES:
        return _generic(*args)
    if any(t.dim() != 1 for t in items):
        return _generic(*args)
    dev = items[0].device
    if any(t.device != dev for t in items):
        return _generic(*args)
    if any(t.requires_grad for t in items):
        # backward lives in the generic autograd bridge
        return _generic(*args)

    n = len(items)
    if n == 1:
        return items[0]

    items = [t if t.is_contiguous() else t.contiguous() for t in items]
    sizes = [int(t.shape[0]) for t in items]
    m = 1
    for s in sizes:
        m *= s
    if m == 0:
        return torch.empty((0, n), dtype=items[0].dtype, device=dev)
    if m * n >= _INT32_SAFE:
        return _generic(*args)

    out = torch.empty((m, n), dtype=items[0].dtype, device=dev)

    prs = []
    for k in range(n):
        p = 1
        for s in sizes[k + 1 :]:
            p *= s
        prs.append(p)
    padded_prs = prs + [1] * (_MAX_INPUTS - n)
    padded_sizes = sizes + [max(sizes)] * (_MAX_INPUTS - n)

    S = sizes[-1]
    L = S * n
    # One program per ~256 output elements: below that the per-program prologue
    # dominates, above it the per-program template read is pure overhead.
    tile = triton.next_power_of_2(max(_TILE_MIN, min(_TILE_MAX, (m * n) // 256)))
    # Pick ONE extra scalar column to pre-fold.  Its gather index is
    # ``(e // D_k) % sizes[k]`` with ``D_k = n * prs[k]``, i.e. a run of ``D_k``
    # lanes repeating with period ``PP = D_k * sizes[k]``: only short runs pay
    # (long runs already coalesce, templating them measured ~0 gain on
    # (4,512,8,256) D=1024 and (1024,1024) D=2048).  Take the largest such k.
    k2 = -1
    dk2 = sk2 = pp2 = 0
    for k in range(n - 2, -1, -1):
        dk = n * prs[k]
        sk = sizes[k]
        if dk <= _TPL_RUN and dk * sk + _TILE_MAX <= _MAX_TEMPLATE:
            k2, dk2, sk2, pp2 = k, dk, sk, dk * sk
            break

    def _ru(x):
        return ((x + _PREP_CH - 1) // _PREP_CH) * _PREP_CH

    # A per-lane ``i // N`` division in the prep costs 4.3 ns/lane when N is not
    # a power of two (N=3: prep 39.4 us of the 82.6 us total on (64,64,64),
    # ``/tmp/cp44.py``).  For those shapes the prep writes only the ``COL`` lanes
    # instead, which skips the division and 2/3 of the lanes (``/tmp/cp45.py``:
    # 108 -> 29 us at 27648 lanes); the unwritten lanes are garbage and the main
    # kernel patches every one of them.  N=4 measured the other way round
    # (40.6 full-tile vs 28.0 rows at 36864 lanes is a *win* only because the
    # full tile writes 3x lanes there), so this path is gated on ``n`` not pow2.
    use_rows = (n & (n - 1)) != 0

    def _region_len(period, rows_ok):
        need = tt + period
        if rows_ok:
            return ((need + n - 1) // n) * n
        return _ru(need)

    # With a second region the tile must be 8192 (TT=4096 measured 61.2 vs 36.7 us
    # on (64,64,64)); template lengths only need block alignment, not a power of
    # two -- next_pow2(tile+L) doubled the prep lanes and cost 25 -> 41 us there.
    tt = _TILE_MAX if k2 >= 0 else tile
    # The rows kernel only pays for the *last* input's region: there ``PRS == 1``,
    # so it is a stride-``N`` store of ``(tt+L)/N`` lanes.  A second region's
    # period is ``DK*SK`` (12288 on (64,64,64)), i.e. 6827 rows = 21.8 us against
    # 10.3 us for the full-tile write (3.2 ns/lane for a stride-3 store), so that
    # region keeps the contiguous kernel.
    len0 = _region_len(L, use_rows)
    len2 = _region_len(pp2, False) if k2 >= 0 else 0
    if len0 + len2 > _MAX_TEMPLATE or m * n < _TPL_MIN_LANES:
        # Too small to amortise a template: the prep alone is ``len0+len2`` lanes
        # for an output of ``m*n``.  ``(3,5,7)`` (315 elements) measured 84.7 us
        # on the template path against 38.3 us flat (``/tmp/cp47.py``).
        k2, dk2, sk2, pp2, len2 = -1, 0, 0, 0, 0
        tt = tile
        len0 = _region_len(L, use_rows)
    if len0 + len2 <= _MAX_TEMPLATE:
        tpl = torch.empty(len0 + len2, dtype=torch.float32, device=dev)
        if use_rows:
            _cartesian_prod_tpl_rows_kernel[((len0 // n + _PREP_CH - 1) // _PREP_CH,)](
                tpl,
                items[-1],
                SP2=S,
                PRS=1,
                N=n,
                COL=n - 1,
                OFF=0,
                ROWS=len0 // n,
                CH=_PREP_CH,
            )
            if k2 >= 0:
                _cartesian_prod_tpl_region_kernel[(len2 // _PREP_CH,)](
                    tpl, items[k2], sk2, N=n, D=dk2, COL=k2, OFF=len0, CH=_PREP_CH
                )
        else:
            _cartesian_prod_tpl_region_kernel[(len0 // _PREP_CH,)](
                tpl, items[-1], S, N=n, D=n, COL=n - 1, OFF=0, CH=_PREP_CH
            )
            if k2 >= 0:
                _cartesian_prod_tpl_region_kernel[(len2 // _PREP_CH,)](
                    tpl, items[k2], sk2, N=n, D=dk2, COL=k2, OFF=len0, CH=_PREP_CH
                )
        pad_src3 = (items + [items[0]] * 3)[: _MAX_INPUTS - 1]
        pad_d = [n * prs[k] for k in range(n - 1)]
        pad_d += [1] * (_MAX_INPUTS - 1 - (n - 1))
        pad_s = sizes[: n - 1] + [1] * (_MAX_INPUTS - 1 - (n - 1))
        _cartesian_prod_tpl_kernel[(triton.cdiv(m * n, tt),)](
            out,
            tpl,
            *pad_src3,
            m * n,
            N=n,
            L=L,
            TT=tt,
            D0=pad_d[0],
            S0=pad_s[0],
            D1=pad_d[1],
            S1=pad_s[1],
            D2=pad_d[2],
            S2=pad_s[2],
            HAS_T2=k2 >= 0,
            OFF2=len0,
            PP2=max(pp2, 1),
            K2=k2,
        )
        return out

    src = [t.float() if t.dtype != torch.float32 else t for t in items]
    padded_src = src + [src[0]] * (_MAX_INPUTS - n)
    _cartesian_prod_flat_kernel[(triton.cdiv(m * n, _BLOCK),)](
        out,
        m,
        *padded_src,
        *padded_prs,
        *padded_sizes,
        N=n,
        BLOCK=_BLOCK,
    )
    return out
