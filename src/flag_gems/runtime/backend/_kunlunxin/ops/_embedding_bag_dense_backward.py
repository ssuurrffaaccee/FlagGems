import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_ROWS_TILE = 128
_SAMP_TILE = 128
_RANK_TILE = 64
_MAX_SCAN = 8192
# Flat-gather tuning (see the dispatch comment in ``_embedding_bag_dense_backward``).
_FLAT_MAX = 8192
_FLAT_BLOCK = 256


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_count_kernel(
    indices_ptr,
    tile_count_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    BW: tl.constexpr,
    NS: tl.constexpr,
    FULL: tl.constexpr,
):
    tid = tl.program_id(0)
    rid = tl.program_id(1)
    rows = (rid * BW + tl.arange(0, BW))[:, None]
    sp = (tid * NS + tl.arange(0, NS))[None, :]
    # ``FULL`` (``num_samples % NS == 0``): the sample tail mask is dead weight on
    # this backend -- ``live``/``where``/``& live`` cost 3x the whole reduction
    # (case (512,256,1000,8): 960us -> 294us).  The range/padding checks are kept
    # in both paths.
    if FULL:
        iv = tl.load(indices_ptr + sp).to(tl.int32)
        good = (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    else:
        live = sp < num_samples
        sp_safe = tl.where(live, sp, num_samples - 1)
        iv = tl.load(indices_ptr + sp_safe).to(tl.int32)
        good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    hit = (iv == rows) & good
    cnt = tl.sum(tl.where(hit, 1.0, 0.0), axis=1, keep_dims=True)
    tl.store(tile_count_ptr + tid * NWP + rows, cnt.to(tl.int32))


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_count_scan_kernel(
    indices_ptr,
    start_ptr,
    counts_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    NS: tl.constexpr,
    FULL: tl.constexpr,
):
    """Single sample tile: per-row count AND global start offset in one program.

    ``start[r] = #{good samples with index < r}`` is the exclusive prefix sum of
    the counts, so it needs no scan pass at all -- and no cross-program
    dependency either.  Measured (card 5, do_bench us, whole op): 56-82 us here
    against 125-138 us for the count + prefix + scan + ``torch.full`` chain it
    replaces on the three shapes with ``n_samples <= NS``.

    ``keep_dims=True`` is not cosmetic: a 1-D reduction result cannot be
    consumed by the following ops on this backend (the ``tensor<64xf32>``
    cluster-layout mismatch is reproducible with ``tl.cumsum`` on it), and the
    non-``keep_dims`` variant silently returned wrong counts for 70/128 rows.
    """
    rows = tl.arange(0, NWP)[:, None]
    sp = tl.arange(0, NS)[None, :]
    if FULL:
        iv = tl.load(indices_ptr + sp).to(tl.int32)
        good = (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    else:
        live = sp < num_samples
        sp_safe = tl.where(live, sp, num_samples - 1)
        iv = tl.load(indices_ptr + sp_safe).to(tl.int32)
        good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    cnt = tl.sum(tl.where(good & (iv == rows), 1.0, 0.0), axis=1, keep_dims=True)
    st = tl.sum(tl.where(good & (iv < rows), 1.0, 0.0), axis=1, keep_dims=True)
    cnt32 = cnt.to(tl.int32)
    st32 = st.to(tl.int32)
    tl.store(counts_ptr + rows, cnt32)
    tl.store(start_ptr + rows, st32)
    tl.store(packed_ptr + rows, (st32 << 14) | cnt32)


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_csr_fused_kernel(
    indices_ptr,
    o2b_ptr,
    counts_ptr,
    start_ptr,
    packed_ptr,
    sorted_ptr,
    gbag_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    NS: tl.constexpr,
    FULL: tl.constexpr,
):
    """One sample tile: counts, start and the stable rank/scatter in ONE launch.

    Same three quantities as ``_ebdb_count_scan_kernel`` + ``_ebdb_rank_kernel``,
    but the rank is recomputed without reading ``start`` back: the CSR position
    of sample ``i`` is

        pos_i = #{good j : idx_j < idx_i} + #{good j < i : idx_j == idx_i}
              = #{good j : (idx_j, j) < (idx_i, i)},

    i.e. exactly the exclusive prefix that ``start`` holds plus the in-bag rank.
    Dropping the ``start`` round trip also drops the store->load ordering hazard
    a fused kernel would otherwise have.  Cost: one extra ``[NS, NS]`` reduction
    on top of the two ``[NWP, NS]`` ones.  The small shapes are launch bound
    (``/tmp/eb102.py``: count_scan 16.4us + rank 22.5us as two launches), so one
    launch is worth more than the extra tile.  Padding samples are stamped into
    the scratch tail ``num_samples + (s & 31)`` (never read: only CSR positions
    ``< num_samples`` are consumed), which keeps the store address in range
    without any mask.
    """
    rows = tl.arange(0, NWP)[:, None]
    sp = tl.arange(0, NS)[None, :]
    if FULL:
        iv = tl.load(indices_ptr + sp).to(tl.int32)
        good = (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    else:
        live = sp < num_samples
        sp_safe = tl.where(live, sp, num_samples - 1)
        iv = tl.load(indices_ptr + sp_safe).to(tl.int32)
        good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
    cnt = tl.sum(tl.where(good & (iv == rows), 1.0, 0.0), axis=1, keep_dims=True)
    st = tl.sum(tl.where(good & (iv < rows), 1.0, 0.0), axis=1, keep_dims=True)
    tl.store(counts_ptr + rows, cnt.to(tl.int32))
    tl.store(start_ptr + rows, st.to(tl.int32))
    # ---- stable rank of every sample inside its bag (row sample i, col j) ----
    # The row index reuses NWP lanes (not NS) on purpose: ``TritonXPUCoreTiling``
    # asserts "reduce ngroup is not consistent" when one kernel mixes [NWP, NS]
    # and [NS, NS] axis-1 reductions, so every reduce here has the same shape.
    rows_safe = tl.where(rows < num_samples, rows, num_samples - 1)
    ivi = tl.load(indices_ptr + rows_safe).to(tl.int32)
    gi = (rows < num_samples) & (ivi != padding_idx) & (ivi >= 0) & (ivi < num_weights)
    bag_i = tl.load(o2b_ptr + rows_safe).to(tl.int32)
    before = good & ((iv < ivi) | ((iv == ivi) & (sp < rows)))
    pos = tl.sum(tl.where(before, 1.0, 0.0), axis=1, keep_dims=True).to(tl.int32)
    dst = tl.where(gi, pos, num_samples + (rows & 31))
    tl.store(sorted_ptr + dst, rows.to(tl.int32))
    tl.store(gbag_ptr + dst, tl.where(gi, bag_i, 0))


@libentry()
@triton.jit
def _ebdb_prefix_scan_kernel(
    tile_count_ptr,
    prefix_ptr,
    counts_ptr,
    start_ptr,
    packed_ptr,
    n_tiles,
    NWP: tl.constexpr,
):
    """Exclusive prefix over tiles, per-row total, and the row prefix, in ONE launch.

    Folds ``_ebdb_prefix_total_kernel`` + ``_ebdb_scan_kernel`` together: every
    launch costs 12.3us of measured latency on this device (``/tmp/eb133.py``:
    one trivial launch 12.7us, five 61.1us, i.e. additive), and the two kernels
    were pure launch tax at the small shapes.  The row accumulator now lives in a
    single ``[NWP]`` tile for the whole row range instead of one program per
    128-row block, so no store->load round trip is needed; the measured prefix
    lane count is unchanged (same number of lane ops, 8x wider each), so the
    multi-tile CSR build loses a launch without paying for it.

    ``prefix[tile, row] = sum_{u < tile} tile_count[u, row]`` and
    ``start[row] = sum_{r' < row} counts[r']``;
    ``packed[row] = (start << 14) | count`` lets the gather kernel drop one of
    its two dependent scalar loads (0.15us/row, see
    ``_ebdb_gather_row_kernel``).  ``counts``/``start``/``packed`` are wider
    than ``num_weights`` (padded to ``NWP``), which is what the consumers index.
    """
    off = tl.arange(0, NWP)
    acc = tl.zeros([NWP], dtype=tl.int32)
    for u in range(n_tiles):
        tl.store(prefix_ptr + u * NWP + off, acc)
        acc += tl.load(tile_count_ptr + u * NWP + off)
    tl.store(counts_ptr + off, acc)
    c = acc.to(tl.float32)
    inclusive = tl.cumsum(c, axis=0)
    ex = (inclusive - c).to(tl.int32)
    tl.store(start_ptr + off, ex)
    tl.store(packed_ptr + off, (ex << 14) | acc)


@libentry()
@triton.jit(do_not_specialize=["padding_idx"])
def _ebdb_rank_kernel(
    indices_ptr,
    start_ptr,
    prefix_ptr,
    sorted_ptr,
    o2b_ptr,
    gbag_ptr,
    num_samples,
    num_weights,
    padding_idx,
    NWP: tl.constexpr,
    TS: tl.constexpr,
    NS: tl.constexpr,
    HAS_PFX: tl.constexpr,
    FULL: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // (NS // TS)
    if FULL:
        s = (pid * TS + tl.arange(0, TS))[:, None]
        iv = tl.load(indices_ptr + s).to(tl.int32)
        good = (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
        sp = (tile * NS + tl.arange(0, NS))[None, :]
        jv = tl.load(indices_ptr + sp).to(tl.int32)
        earlier = (jv == iv) & (sp < s)
    else:
        s = (pid * TS + tl.arange(0, TS))[:, None]
        live = s < num_samples
        s_safe = tl.where(live, s, num_samples - 1)
        iv = tl.load(indices_ptr + s_safe).to(tl.int32)
        good = live & (iv != padding_idx) & (iv >= 0) & (iv < num_weights)
        sp = (tile * NS + tl.arange(0, NS))[None, :]
        live2 = sp < num_samples
        sp_safe = tl.where(live2, sp, num_samples - 1)
        jv = tl.load(indices_ptr + sp_safe).to(tl.int32)
        earlier = (jv == iv) & (sp < s) & live2
    rank = tl.sum(tl.where(earlier, 1.0, 0.0), axis=1, keep_dims=True)
    row_safe = tl.where(good, iv, 0)
    base = tl.load(start_ptr + row_safe)
    if HAS_PFX:
        base += tl.load(prefix_ptr + tile * NWP + row_safe)
    pos = base + rank.to(tl.int32)
    dst = tl.where(good, pos, num_samples + s)
    if FULL:
        bag_val = tl.load(o2b_ptr + s).to(tl.int32)
    else:
        bag_val = tl.load(o2b_ptr + s_safe).to(tl.int32)
    tl.store(sorted_ptr + dst, s.to(tl.int32))
    # ``gbag[pos]`` = bag index of the sample stored at CSR position ``pos``.
    # Materialising it here removes one dependent load from the (70% hot)
    # gather loop: pos -> bag directly instead of pos -> sample -> bag.
    tl.store(gbag_ptr + dst, tl.where(good, bag_val, 0))


@libentry()
@triton.jit
def _ebdb_gather_row_kernel(
    grad_ptr,
    o2b_ptr,
    bag_ptr,
    psw_ptr,
    start_ptr,
    counts_ptr,
    packed_ptr,
    sorted_ptr,
    out_ptr,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    NT: tl.constexpr,
    SLOTS: tl.constexpr = 1,
    PACKED: tl.constexpr = False,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BD)
    cols2 = BD + tl.arange(0, BD)
    # ``start``/``count``/``bag`` are UNIFORM per program: loading them as
    # 0-D scalars costs ~0.4us instead of a 128-lane masked vector load (~5.8us),
    # which used to happen 3-4 times per loop iteration.
    if PACKED:
        # start and count in ONE word: a second dependent scalar load is
        # 0.15us/row on top of the first (`/tmp/eb105.py`), and the row kernel
        # is exactly "programs x rows".  Kernel alone (`/tmp/eb117.py`, fp16,
        # us): (200,128) 135->122, (500,256) 395->324, (500,128,ns=2048)
        # 443->391, (1000,256) 1054->1002; whole operator 190->159 / 463->414 /
        # 535->498 / 1262->1177 (`run_logs/ebdb_packed_bench/`, equal weight
        # 0.4024 -> 0.4233).  The packing is free: it rides on the existing
        # scan / fused launch.
        p = tl.load(packed_ptr + row)
        start_s = (p >> 14) & 0xFFFF
        cnt_s = p & 0x3FFF
    else:
        start_s = tl.load(start_ptr + row)
        cnt_s = tl.load(counts_ptr + row)
    freq_s = 1.0
    if SGBF:
        freq_s = tl.where(cnt_s.to(tl.float32) > 1.0, 1.0 / cnt_s.to(tl.float32), 1.0)
    acc = tl.zeros([BD], dtype=tl.float32)
    acc2 = tl.zeros([BD], dtype=tl.float32)
    if SLOTS == 4:
        # 4 samples per iteration with four independent accumulators.  The
        # loop body is the plain sum (dispatch only selects SLOTS=4 when
        # MODE_MEAN/HAS_PSW/SGBF are all off), so no per-slot scaling is
        # needed, and the four ``gbag[j] -> grad[bag]`` chains overlap instead
        # of serialising.  Same fp32 accumulation order per slot as the
        # SLOTS=1 loop, so the result is bit-identical (`/tmp/eb83.py`).
        # Isolated gather: (256,128) 1.18x, (512,256) 1.24x; it is a loss when
        # the per-row count is small (~0.92-0.98x at cnt <= 1.3), hence the
        # ``n_samples >= 3 * num_weights`` gate on the host side.
        end_s = start_s + cnt_s
        accb = tl.zeros([BD], dtype=tl.float32)
        accb2 = tl.zeros([BD], dtype=tl.float32)
        accc = tl.zeros([BD], dtype=tl.float32)
        accc2 = tl.zeros([BD], dtype=tl.float32)
        accd = tl.zeros([BD], dtype=tl.float32)
        accd2 = tl.zeros([BD], dtype=tl.float32)
        for k in range(0, cnt_s, 4):
            j0 = start_s + k
            j1r = j0 + 1
            j2r = j0 + 2
            j3r = j0 + 3
            o1 = j1r < end_s
            o2 = j2r < end_s
            o3 = j3r < end_s
            j1 = tl.where(o1, j1r, j0)
            j2 = tl.where(o2, j2r, j0)
            j3 = tl.where(o3, j3r, j0)
            b0 = tl.load(o2b_ptr + j0).to(tl.int32)
            b1 = tl.load(o2b_ptr + j1).to(tl.int32)
            b2 = tl.load(o2b_ptr + j2).to(tl.int32)
            b3 = tl.load(o2b_ptr + j3).to(tl.int32)
            w1 = o1.to(tl.float32)
            w2 = o2.to(tl.float32)
            w3 = o3.to(tl.float32)
            g0 = tl.load(grad_ptr + b0 * D + cols)
            g1 = tl.load(grad_ptr + b1 * D + cols)
            g2 = tl.load(grad_ptr + b2 * D + cols)
            g3 = tl.load(grad_ptr + b3 * D + cols)
            acc += g0.to(tl.float32)
            accb += g1.to(tl.float32) * w1
            accc += g2.to(tl.float32) * w2
            accd += g3.to(tl.float32) * w3
            if NT > 1:
                h0 = tl.load(grad_ptr + b0 * D + cols2)
                h1 = tl.load(grad_ptr + b1 * D + cols2)
                h2 = tl.load(grad_ptr + b2 * D + cols2)
                h3 = tl.load(grad_ptr + b3 * D + cols2)
                acc2 += h0.to(tl.float32)
                accb2 += h1.to(tl.float32) * w1
                accc2 += h2.to(tl.float32) * w2
                accd2 += h3.to(tl.float32) * w3
        acc += accb + accc + accd
        if NT > 1:
            acc2 += accb2 + accc2 + accd2
        tl.store(out_ptr + row * D + cols, acc.to(out_ptr.dtype.element_ty))
        if NT > 1:
            tl.store(out_ptr + row * D + cols2, acc2.to(out_ptr.dtype.element_ty))
    else:
        for k in range(cnt_s):
            j = start_s + k
            bag_s = tl.load(o2b_ptr + j).to(tl.int32)
            scale_s = freq_s
            if HAS_PSW:
                sid_s = tl.load(sorted_ptr + j)
            if MODE_MEAN:
                bsz_s = tl.load(bag_ptr + bag_s).to(tl.float32)
                scale_s = scale_s / tl.where(bsz_s != 0.0, bsz_s, 1.0)
            if HAS_PSW:
                scale_s = scale_s * tl.load(psw_ptr + sid_s).to(tl.float32)
            g = tl.load(grad_ptr + bag_s * D + cols)
            acc += g.to(tl.float32) * scale_s
            if NT > 1:
                g2 = tl.load(grad_ptr + bag_s * D + cols2)
                acc2 += g2.to(tl.float32) * scale_s
        tl.store(out_ptr + row * D + cols, acc.to(out_ptr.dtype.element_ty))
        if NT > 1:
            tl.store(out_ptr + row * D + cols2, acc2.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_gather_flat_kernel(
    grad_ptr,
    o2b_ptr,
    bag_ptr,
    psw_ptr,
    start_ptr,
    counts_ptr,
    sorted_ptr,
    out_ptr,
    total,
    n_rows,
    MODE_MEAN: tl.constexpr,
    HAS_PSW: tl.constexpr,
    SGBF: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    RB: tl.constexpr,
):
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    # ``FULL``: the caller allocates ``n_blocks * BLOCK`` output lanes and pads
    # ``counts``/``start`` past ``num_weights`` with zeros, so the tail lanes can
    # run unmasked (read row -> cnt 0, write into the padding).
    if FULL:
        row = flat // D
        col = flat % D
        start = tl.load(start_ptr + row)
        cnt = tl.load(counts_ptr + row)
    else:
        inb = flat < total
        flat_safe = tl.where(inb, flat, 0)
        row = flat_safe // D
        col = flat_safe % D
        start = tl.load(start_ptr + row)
        cnt = tl.where(inb, tl.load(counts_ptr + row), 0)
    freq = tl.full([BLOCK], 1.0, tl.float32)
    if SGBF:
        denom = tl.where(cnt > 1, cnt.to(tl.float32), 1.0)
        freq = 1.0 / denom
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    # Loop bound: the largest ``counts`` value among the rows this program
    # covers.  ``tl.max(cnt)`` (a reduction of the *gathered* tile) is silent
    # garbage on this backend -- ``/tmp/eb92.py``: for a tile whose true max is
    # 9 the reduce returns 8, and the truncation drops samples (dim=33,
    # (9,33,77,37): 1605/2541 wrong).  Reducing a *contiguous* load of the
    # counts window is exact (``/tmp/eb91.py``), so the bound comes from there.
    # Rows covered: ``pid*BLOCK//D .. (pid*BLOCK+BLOCK-1)//D``, at most
    # ``BLOCK//D + 1`` of them, hence ``RB >= BLOCK//D + 2``.
    row0 = (pid * BLOCK) // D
    rw = row0 + tl.arange(0, RB)
    k_max = tl.max(tl.load(counts_ptr + rw, mask=rw < n_rows, other=0))
    for k in range(k_max):
        act = k < cnt
        j = tl.where(act, start + k, 0)
        bag = tl.load(o2b_ptr + j).to(tl.int32)
        bag = tl.where(act, bag, 0)
        scale = freq
        if HAS_PSW:
            sid = tl.load(sorted_ptr + j)
            sid = tl.where(act, sid, 0)
        if MODE_MEAN:
            bsz = tl.load(bag_ptr + bag).to(tl.float32)
            scale = scale / tl.where(bsz != 0.0, bsz, 1.0)
        if HAS_PSW:
            scale = scale * tl.load(psw_ptr + sid).to(tl.float32)
        g = tl.load(grad_ptr + bag * D + col)
        acc += tl.where(act, g.to(tl.float32) * scale, 0.0)
    tl.store(out_ptr + flat, acc.to(out_ptr.dtype.element_ty))


@libentry()
@triton.jit
def _ebdb_max_kernel(
    grad_ptr,
    max_idx_ptr,
    out_ptr,
    total,
    num_bags,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    inb = flat < total
    flat_safe = tl.where(inb, flat, 0)
    row = flat_safe // D
    col = flat_safe % D
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for b in range(num_bags):
        mv = tl.load(max_idx_ptr + b * D + col).to(tl.int32)
        gv = tl.load(grad_ptr + b * D + col).to(tl.float32)
        acc += tl.where(inb & (mv == row), gv, 0.0)
    tl.store(out_ptr + flat, acc.to(out_ptr.dtype.element_ty))


def _pow2_block(width, lo=64, hi=128):
    """Largest power of two in [lo, hi] that divides ``width`` (None if none).

    ``hi`` is deliberately 128: BD=256 makes ``_ebdb_gather_row_kernel`` fail to
    lower (``OutOfResources: uni_sram ... Required: 0, Hardware limit: 0``, i.e.
    the "this is not a resource problem" signature), while 64 and 128 compile and
    run.  This matches the known non-monotonic TritonXPU tile-width envelope.
    """
    blk = min(hi, triton.next_power_of_2(width))
    while blk >= lo:
        if width % blk == 0:
            return blk
        blk //= 2
    return None


def _fast_path_kind(
    grad,
    indices,
    offset2bag,
    bag_size,
    maximum_indices,
    num_weights,
    mode,
    per_sample_weights,
):
    """Pure-metadata eligibility gate.

    Dispatches no operator at all: only shapes, strides, dtypes and contiguity
    are inspected.  Returning None means "let the generic implementation run".
    """
    if grad.ndim != 2 or not grad.is_contiguous():
        return None
    if int(num_weights) < 1:
        return None
    num_bags, dim = grad.shape
    n_samples = indices.numel()
    if n_samples < 1 or dim < 1 or num_bags < 1:
        return None
    if indices.dtype not in (torch.int32, torch.int64):
        return None
    if not indices.is_contiguous():
        return None
    if mode == 2:
        if maximum_indices is None or maximum_indices.ndim != 2:
            return None
        if tuple(maximum_indices.shape) != (num_bags, dim):
            return None
        if not maximum_indices.is_contiguous():
            return None
        if int(num_weights) * num_bags * dim > (1 << 27):
            return None
        return "max"
    if mode not in (0, 1):
        return None
    if int(num_weights) + 1 > _MAX_SCAN:
        return None
    if offset2bag.numel() != n_samples or not offset2bag.is_contiguous():
        return None
    if bag_size.numel() != num_bags or not bag_size.is_contiguous():
        return None
    if per_sample_weights is not None:
        if per_sample_weights.numel() != n_samples:
            return None
        if not per_sample_weights.is_contiguous():
            return None
    return "csr"


def _build_csr(indices, offset2bag, n_samples, num_weights, padding_idx):
    """count -> start -> stable rank + permutation scatter (no atomics).

    One sample tile (``n_samples <= _SAMP_TILE``) collapses count/prefix/scan
    into ``_ebdb_count_scan_kernel``: 2 launches instead of 3.  The several
    scratch arrays live in one int32 buffer (7 ``torch.empty`` -> 1 allocation
    + views); every view is contiguous with a storage offset, which Triton
    handles through ``data_ptr()``.
    """
    device = indices.device
    n_rows_pad = max(_ROWS_TILE, triton.next_power_of_2(num_weights))
    n_samp_tiles = triton.cdiv(n_samples, _SAMP_TILE)
    single = n_samp_tiles == 1
    ns_tile = min(_SAMP_TILE, triton.next_power_of_2(max(1, n_samples)))
    # The rank pass covers the sample range exactly whenever ``n_samples`` is a
    # multiple of the tile, so every shape mask there is dead code (see
    # ``_ebdb_rank_kernel``).  For one small sample tile the tile *shape* also
    # matters a lot: the pass runs as a single program, so its cost is the serial
    # time of a [TS, NS] reduce (``/tmp/eb31_rank.py``, nw=50/ns=32: TS=64/NS=128
    # 43.5 us, TS=32/NS=64 22.9; ns=64: 40.8 -> 27.8).  Square narrow tiles are
    # not trusted: ``TS == NS`` came back with a garbage ``order`` (same
    # miscompile as the 1-D scan landmine), so the shape stays ``TS=32, NS=64``.
    if single and ns_tile <= 64:
        rank_ts = 32
        rank_ns = 64
    else:
        rank_ts = _RANK_TILE
        rank_ns = _SAMP_TILE
    n_rank_blocks = triton.cdiv(n_samples, rank_ts)
    n_ord = n_samples + n_rank_blocks * rank_ts
    n_tile_buf = 0 if single else 2 * n_samp_tiles * n_rows_pad
    # ``packed`` holds ``(start << 14) | count`` per row: the row gather kernel
    # then needs ONE dependent scalar load instead of two (see
    # ``_ebdb_gather_row_kernel``).  Always allocated (32 KB) so every producer
    # has a target; the dispatch decides whether the consumer reads it.
    buf = torch.empty(
        3 * n_rows_pad + n_tile_buf + 2 * n_ord, dtype=torch.int32, device=device
    )
    counts = buf[0:n_rows_pad]
    start = buf[n_rows_pad : 2 * n_rows_pad]
    packed = buf[2 * n_rows_pad : 3 * n_rows_pad]
    base = 3 * n_rows_pad
    order = buf[base + n_tile_buf : base + n_tile_buf + n_ord]
    gbag = buf[base + n_tile_buf + n_ord :]
    if single:
        # One launch for counts + start + rank/scatter (the shapes that land here
        # are launch bound).  NS = next_pow2(n_samples): with NS pinned to
        # _SAMP_TILE the 32-sample shape pads 4x (81.5 us vs 27.6 us).
        _ebdb_csr_fused_kernel[(1,)](
            indices,
            offset2bag,
            counts,
            start,
            packed,
            order,
            gbag,
            n_samples,
            num_weights,
            padding_idx,
            NWP=n_rows_pad,
            NS=ns_tile,
            FULL=(n_samples == ns_tile),
        )
        return counts, start, order, gbag, packed
    else:
        tile_count = buf[base : base + n_samp_tiles * n_rows_pad]
        prefix = buf[base + n_samp_tiles * n_rows_pad : base + n_tile_buf]
        n_row_blocks = n_rows_pad // _ROWS_TILE
        _ebdb_count_kernel[(n_samp_tiles, n_row_blocks)](
            indices,
            tile_count,
            n_samples,
            num_weights,
            padding_idx,
            NWP=n_rows_pad,
            BW=_ROWS_TILE,
            NS=_SAMP_TILE,
            FULL=(n_samples % _SAMP_TILE == 0),
        )
        _ebdb_prefix_scan_kernel[(1,)](
            tile_count,
            prefix,
            counts,
            start,
            packed,
            n_samp_tiles,
            NWP=n_rows_pad,
        )
    _ebdb_rank_kernel[(n_rank_blocks,)](
        indices,
        start,
        prefix,
        order,
        offset2bag,
        gbag,
        n_samples,
        num_weights,
        padding_idx,
        NWP=n_rows_pad,
        TS=rank_ts,
        NS=rank_ns,
        HAS_PFX=not single,
        FULL=(n_samples % rank_ns == 0),
    )
    return counts, start, order, gbag, packed


def _generic_impl(*args):
    from flag_gems.ops._embedding_bag_dense_backward import (
        _embedding_bag_dense_backward as _generic,
    )

    return _generic(*args)


def _embedding_bag_dense_backward(
    grad: torch.Tensor,
    indices: torch.Tensor,
    offset2bag: torch.Tensor,
    bag_size: torch.Tensor,
    maximum_indices: torch.Tensor,
    num_weights: int,
    scale_grad_by_freq: bool,
    mode: int,
    per_sample_weights: torch.Tensor = None,
    padding_idx: int = -1,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_DENSE_BACKWARD")

    kind = _fast_path_kind(
        grad,
        indices,
        offset2bag,
        bag_size,
        maximum_indices,
        num_weights,
        int(mode),
        per_sample_weights,
    )
    if kind is None:
        return _generic_impl(
            grad,
            indices,
            offset2bag,
            bag_size,
            maximum_indices,
            num_weights,
            scale_grad_by_freq,
            mode,
            per_sample_weights,
            padding_idx,
        )

    device = grad.device
    num_bags, dim = grad.shape
    num_weights = int(num_weights)
    total = num_weights * dim

    if kind == "max":
        block = max(64, min(1024, triton.next_power_of_2(dim)))
        n_blocks = triton.cdiv(total, block)
        buf = torch.empty(n_blocks * block, dtype=grad.dtype, device=device)
        _ebdb_max_kernel[(n_blocks,)](
            grad,
            maximum_indices,
            buf,
            total,
            num_bags,
            D=dim,
            BLOCK=block,
        )
        return buf[:total].view(num_weights, dim)

    n_samples = indices.numel()
    pad = int(padding_idx)
    counts, start, order, gbag, packed = _build_csr(
        indices, offset2bag, n_samples, num_weights, pad
    )

    mode_mean = int(mode) == 1
    has_psw = per_sample_weights is not None
    psw = per_sample_weights if has_psw else indices
    sgbf = bool(scale_grad_by_freq)

    block_d = _pow2_block(dim)
    # Small outputs go through the FLAT kernel even when the row kernel could
    # lower: the row kernel spends ~0.6-0.8us of fixed cost per program and the
    # small shapes cannot amortise it (`/tmp/eb59.py`, fp16, do_bench us):
    #   [32,64]  row64 91.7 / flat256 61.4      [64,128] row128 144.0 / flat256 144.9
    #   [8,16]   flat64 33 / flat256 15.4       [16,32]  flat64 54 / flat256 33.3
    # so flat/256 is used while the whole output fits in one wave, and the row
    # kernel (128 lanes x up to 2 tiles, near the build-time tile limit) beyond.
    use_flat = block_d is None or total <= _FLAT_MAX
    if not use_flat:
        out = torch.empty((num_weights, dim), dtype=grad.dtype, device=device)
        grid = (
            (num_weights,) if (dim // block_d) <= 2 else (num_weights, dim // block_d)
        )
        # 4-way unrolled gather only pays off once the per-row count is >= ~3
        # (`/tmp/eb83.py`: 1.18-1.24x there, 0.92-0.98x at cnt ~1.0-1.3x), and
        # the unrolled body is the plain sum, so it is gated on the sum-only
        # configuration as well.
        slots = (
            4
            if (not mode_mean and not has_psw and not sgbf)
            and n_samples >= 3 * num_weights
            else 1
        )
        # The packed ``start|count`` word is exact while ``count < 2**14`` and
        # ``start < 2**16``; beyond that the kernel keeps the two-load form.
        use_packed = n_samples < (1 << 14)
        _ebdb_gather_row_kernel[grid](
            grad,
            gbag,
            bag_size,
            psw,
            start,
            counts,
            packed if use_packed else counts,
            order,
            out,
            MODE_MEAN=mode_mean,
            HAS_PSW=has_psw,
            SGBF=sgbf,
            D=dim,
            BD=block_d,
            NT=min(dim // block_d, 2),
            SLOTS=slots,
            PACKED=use_packed,
        )
        return out

    block = _FLAT_BLOCK
    n_blocks = triton.cdiv(total, block)
    buf = torch.empty(n_blocks * block, dtype=grad.dtype, device=device)
    # Unmasked tail is safe only if every padded lane lands on a row that exists
    # in ``counts``/``start`` (they are zero past ``num_weights``).
    full = (n_blocks * block - 1) // dim < len(counts)
    _ebdb_gather_flat_kernel[(n_blocks,)](
        grad,
        gbag,
        bag_size,
        psw,
        start,
        counts,
        order,
        buf,
        total,
        len(counts),
        MODE_MEAN=mode_mean,
        HAS_PSW=has_psw,
        SGBF=sgbf,
        D=dim,
        BLOCK=block,
        FULL=full,
        RB=max(2, triton.next_power_of_2(block // dim + 2)),
    )
    return buf[:total].view(num_weights, dim)
