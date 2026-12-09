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

from flag_gems.runtime import torch_device_fn

Tensor = torch.Tensor

logger = logging.getLogger(__name__)

# Largest reduction size the flat kernel accepts. 8192 lanes per program is the
# measured sweet spot for the segmented scan: at [4096, 4096] fp16 it runs 2403us
# against 2694us for 4096 lanes and 4450us for 16384, and 65536 lanes does not
# compile at all (``ConvertTritonXPUToLLVM`` fails on the scan).
_FLAT_MAX_REDUCTION = 8192


@triton.jit
def _seg_fwd_combine(a_key, a_val, b_key, b_val):
    # Segmented-sum combine over a monotonically non-decreasing key sequence.
    # Keys are equal within a segment, so reset the accumulator on a key change.
    # The same combine serves both scan directions: Triton passes the accumulator
    # as ``a`` either way, so ``b`` is always the incoming element.
    same = a_key == b_key
    return b_key, b_val + tl.where(same, a_val, 0.0)


@triton.jit
def _cummaxmin_backward_flat_kernel(
    grad_ptr,
    indices_ptr,
    grad_input_ptr,
    total,
    REDUCTION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Backward for cummax/cummin over whole rows, one flat scan per program.

    ``scatter_add_`` collapses to an affine store because ``indices[i] == i`` at
    every segment head, so a segment head *is* the original position its total
    has to land on. The row is scanned in the reverse direction
    (``reverse=True``) so that each segment total is accumulated at the head lane
    itself; that keeps both the load and the store forward and aligned, which
    matters a lot here: on [4096, 4096] fp16 a reversed load costs 0.18 ns/element
    and the one-lane-shifted head test another 0.14, together 3.4x the whole
    scan (measured against an otherwise identical kernel).

    Rows are packed back to back into one flat program rather than giving every
    row its own program. That is what makes small reduction sizes fast: [64, 64]
    otherwise runs 64 programs of 64 lanes, a shape that costs 32us on this
    backend against 11us for the same 4096 elements in one program. Using
    ``row * REDUCTION`` as the segment key keeps the key sequence non-decreasing
    *across* row boundaries (a row's last key is at most ``REDUCTION - 1``, below
    the next row's first key of ``row * REDUCTION``), so one flat segmented scan
    is correct as long as every program covers whole rows -- guaranteed by
    ``BLOCK`` being a multiple of ``REDUCTION``.

    ``indices`` is read as int64 straight from the cummax/cummin forward pass:
    pre-casting it to int32 costs an extra pass over the tensor and measured no
    faster (2591us against 2599us at [4096, 4096] fp16, cast included).
    """
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < total
    k = tl.load(indices_ptr + i, mask=mask, other=0).to(tl.int32)
    g = tl.load(grad_ptr + i, mask=mask, other=0.0).to(tl.float32)

    # Global segment key == flat index of the segment's head.
    in_row = i % REDUCTION
    gk = i - in_row + k
    _, suf = tl.associative_scan((gk, g), 0, _seg_fwd_combine, reverse=True)

    # ``k[i] == i % REDUCTION`` marks a head; a row start is added so that the
    # lane at each row boundary is a head even for a caller whose indices[0] != 0.
    is_head = (gk == i) | (in_row == 0)
    val = tl.where(is_head, suf, 0.0)
    tl.store(grad_input_ptr + i, val.to(grad_input_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _cummaxmin_backward_scan_kernel(
    grad_ptr,
    indices_ptr,
    grad_input_ptr,
    reduction_size,
    inner_size,
    red_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """Backward for cummax/cummin via an in-program segmented scan.

    Single-kernel variant used for small reduction sizes: scan the column in
    *reversed* order and write the segment total directly back to the (reversed)
    head position. The reversed store is inexpensive for small ``reduction_size``
    and avoids the extra scratch tensor / second kernel of the two-pass variant.

    ``scatter_add_`` collapses to an affine store because, for cummax/cummin,
    ``indices[i] == i`` at every segment head, so the scatter target equals the
    segment-head position.
    """
    row = tl.program_id(0)
    outer = row // inner_size
    inner = row % inner_size
    base = outer * (reduction_size * inner_size) + inner
    grad_base = grad_ptr + base
    indices_base = indices_ptr + base
    grad_input_base = grad_input_ptr + base

    r = tl.arange(0, BLOCK_SIZE)
    mask = r < reduction_size
    o = reduction_size - 1 - r
    off_o = o * red_stride
    g = tl.load(grad_base + off_o, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(indices_base + off_o, mask=mask, other=0).to(tl.int32)

    key, fwd = tl.associative_scan((k, g), 0, _seg_fwd_combine)

    nxt_pos = tl.maximum(o - 1, 0)
    nxt_off = nxt_pos * red_stride
    nxt = tl.load(indices_base + nxt_off, mask=mask, other=0).to(tl.int32)
    is_head = (r == reduction_size - 1) | (k != nxt)

    val = tl.where(is_head, fwd, 0.0)
    tl.store(grad_input_base + off_o, val, mask=mask)


@triton.jit
def _cummaxmin_backward_scan_store_fwd_kernel(
    grad_ptr,
    indices_ptr,
    tmp_ptr,
    reduction_size,
    inner_size,
    red_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """Backward for cummax/cummin: reversed-load scan, forward store to scratch.

    First pass of the two-pass variant. The column is loaded in *reversed* order
    and scanned forward, which accumulates each segment total at the segment's
    original head position (the run end in reversed order). The head values are
    stored with a *forward* (coalesced) store into ``tmp`` at the reversed lane
    index ``r``, deliberately avoiding a reversed store to global memory, which
    is extremely slow on this backend.
    """
    row = tl.program_id(0)
    outer = row // inner_size
    inner = row % inner_size
    base = outer * (reduction_size * inner_size) + inner
    grad_base = grad_ptr + base
    indices_base = indices_ptr + base
    tmp_base = tmp_ptr + base

    r = tl.arange(0, BLOCK_SIZE)
    mask = r < reduction_size
    o = reduction_size - 1 - r
    off_o = o * red_stride
    g = tl.load(grad_base + off_o, mask=mask, other=0.0).to(tl.float32)
    k = tl.load(indices_base + off_o, mask=mask, other=0).to(tl.int32)

    key, fwd = tl.associative_scan((k, g), 0, _seg_fwd_combine)

    nxt_pos = tl.maximum(o - 1, 0)
    nxt_off = nxt_pos * red_stride
    nxt = tl.load(indices_base + nxt_off, mask=mask, other=0).to(tl.int32)
    is_head = (r == reduction_size - 1) | (k != nxt)

    val = tl.where(is_head, fwd, 0.0)
    tl.store(tmp_base + r, val, mask=mask)


@triton.jit
def _cummaxmin_backward_reverse_copy_kernel(
    src_ptr,
    dst_ptr,
    reduction_size,
    inner_size,
    red_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """Second pass of the two-pass variant: un-reverse the scratch buffer.

    ``tmp[r]`` holds the segment total for original head position
    ``reduction_size - 1 - r``. Loading with a reversed offset and storing with a
    forward offset places each total at its original head position in ``dst``.
    """
    row = tl.program_id(0)
    outer = row // inner_size
    inner = row % inner_size
    base = outer * (reduction_size * inner_size) + inner
    src_base = src_ptr + base
    dst_base = dst_ptr + base

    r = tl.arange(0, BLOCK_SIZE)
    mask = r < reduction_size
    o = reduction_size - 1 - r
    v = tl.load(src_base + o * red_stride, mask=mask, other=0.0)
    tl.store(dst_base + r * red_stride, v, mask=mask)


@triton.jit
def _cummaxmin_backward_atomic_kernel(
    grad_ptr,
    indices_ptr,
    grad_input_ptr,
    reduction_size,
    inner_size,
    red_stride,
    BLOCK_SIZE: tl.constexpr,
):
    """Backward for cummax/cummin via intra-program atomic accumulation.

    One program handles a single ``(outer, inner)`` column and loops over the
    whole reduction axis, so all scatter-add accumulation for a target element
    happens inside one program (no cross-program atomic, which is unreliable on
    this backend). Used for non-power-of-two reduction sizes.
    """
    row = tl.program_id(0)
    outer = row // inner_size
    inner = row % inner_size
    base = outer * (reduction_size * inner_size) + inner
    grad_base = grad_ptr + base
    indices_base = indices_ptr + base
    grad_input_base = grad_input_ptr + base
    for block_start in range(0, reduction_size, BLOCK_SIZE):
        pos = block_start + tl.arange(0, BLOCK_SIZE)
        mask = pos < reduction_size
        off = pos * red_stride
        g = tl.load(grad_base + off, mask=mask, other=0.0).to(tl.float32)
        t = tl.load(indices_base + off, mask=mask, other=0).to(tl.int32)
        tl.atomic_add(grad_input_base + t * red_stride, g, mask=mask)


def _pick_flat_block(total, reduction_size):
    """Lanes per program for the flat kernel.

    Measured (fp16, flat kernel): [4096, 4096] runs 2403us at 8192 lanes against
    2694us at 4096 and 4450us at 16384; [64, 64] (4096 elements) runs 15.1us at
    1024 lanes against 17-18us at 4096 and above, because the scan depth is
    log2(BLOCK) and tiny tensors are latency-bound. Both ends are powers of two
    and ``reduction_size`` divides the result, which the kernel requires.
    """
    return min(
        _FLAT_MAX_REDUCTION, max(reduction_size, (1 << (total - 1).bit_length()) // 4)
    )


def _run_flat(grad_output, indices, shape, reduction_size):
    # Flat output buffer: the kernel works on a 1-D range, so this saves the
    # extra view() on the hot path for small tensors, where the wrapper's python
    # cost is comparable to the launch itself.
    grad_c = grad_output.contiguous()
    total = grad_c.numel()
    if total == 0:
        return torch.empty(shape, dtype=grad_c.dtype, device=grad_c.device)
    out = torch.empty(total, dtype=grad_c.dtype, device=grad_c.device)
    block = _pick_flat_block(total, reduction_size)
    indices_c = indices.contiguous()
    with torch_device_fn.device(grad_c.device):
        _cummaxmin_backward_flat_kernel[((total + block - 1) // block,)](
            grad_c,
            indices_c,
            out,
            total,
            reduction_size,
            block,
        )
    return out.view(shape)


def cummaxmin_backward(
    grad_output: Tensor, input: Tensor, indices: Tensor, dim: int
) -> Tensor:
    """Backward pass for cummax/cummin operations.

    Implements the scatter-add semantic ``grad_input.scatter_add_(dim, indices,
    grad_output)``: each output-position gradient flows back to the input element
    that produced it (given by ``indices`` from the forward pass). Repeated
    indices accumulate. Accumulation is performed in float32 for numerical
    stability and cast back to the input dtype.

    Routing:

    * Power-of-two reduction size <= ``_FLAT_MAX_REDUCTION`` over the innermost
      dim: one flat segmented-scan kernel over whole rows, storing straight into
      the output dtype (no scratch tensor, no cast pass, no index pre-cast).
    * Power-of-two reduction size <= 128 on an inner dim: single-kernel reversed
      scan with an affine (reversed) store.
    * Power-of-two reduction size > 128 on an inner dim: two-pass reversed scan
      (reversed load + forward store to scratch, then a reverse copy), which
      avoids the very slow reversed store to global memory.
    * Otherwise: intra-program atomic accumulation (correct for arbitrary, e.g.
      non-power-of-two, reduction sizes).
    """
    logger.debug("GEMS_KUNLUNXIN CUMMAXMIN_BACKWARD")

    ndim = grad_output.ndim
    if dim < 0:
        dim = dim + ndim

    # Fast path, checked before any of the row arithmetic: the reduction axis is
    # the innermost one (``inner_size == 1``) and a power of two. For small
    # tensors the wrapper's python cost is of the same order as the kernel
    # launch, so this test stays as cheap as possible.
    if dim == ndim - 1:
        reduction_size = grad_output.shape[dim]
        if reduction_size and reduction_size <= _FLAT_MAX_REDUCTION:
            if reduction_size & (reduction_size - 1) == 0:
                return _run_flat(
                    grad_output, indices, grad_output.shape, reduction_size
                )

    shape = list(grad_output.shape)
    reduction_size = shape[dim]

    grad_c = grad_output.contiguous()

    inner_size = 1
    for i in range(dim + 1, ndim):
        inner_size *= shape[i]
    outer_size = 1
    for i in range(dim):
        outer_size *= shape[i]

    use_scan = reduction_size == triton.next_power_of_2(max(reduction_size, 1))

    # Segment keys are reduction positions (< 2**31), so int32 is sufficient and
    # halves the (reversed) index traffic versus the int64 indices produced by
    # the cummax/cummin forward pass.
    indices_c = indices.contiguous().to(torch.int32)

    # Float32 accumulator matching the reference upcast-accumulate semantics.
    # The scan paths write every element of the row (the mask covers the whole
    # reduction axis), so no zero-fill is needed there; the atomic path
    # accumulates into the buffer and needs it pre-zeroed.
    grad_input_f32 = (
        torch.empty(shape, dtype=torch.float32, device=grad_output.device)
        if use_scan
        else torch.zeros(shape, dtype=torch.float32, device=grad_output.device)
    )

    num_rows = outer_size * inner_size
    grid = (num_rows,)
    red_stride = inner_size

    with torch_device_fn.device(grad_output.device):
        if use_scan:
            BLOCK_SIZE = triton.next_power_of_2(max(reduction_size, 1))
            if reduction_size <= 128:
                _cummaxmin_backward_scan_kernel[grid](
                    grad_c,
                    indices_c,
                    grad_input_f32,
                    reduction_size,
                    inner_size,
                    red_stride,
                    BLOCK_SIZE,
                )
            else:
                tmp = torch.empty(shape, dtype=torch.float32, device=grad_output.device)
                _cummaxmin_backward_scan_store_fwd_kernel[grid](
                    grad_c,
                    indices_c,
                    tmp,
                    reduction_size,
                    inner_size,
                    red_stride,
                    BLOCK_SIZE,
                )
                _cummaxmin_backward_reverse_copy_kernel[grid](
                    tmp,
                    grad_input_f32,
                    reduction_size,
                    inner_size,
                    red_stride,
                    BLOCK_SIZE,
                )
        else:
            BLOCK_SIZE = min(triton.next_power_of_2(max(reduction_size, 1)), 1024)
            _cummaxmin_backward_atomic_kernel[grid](
                grad_c,
                indices_c,
                grad_input_f32,
                reduction_size,
                inner_size,
                red_stride,
                BLOCK_SIZE,
            )

    return grad_input_f32.to(grad_output.dtype)
