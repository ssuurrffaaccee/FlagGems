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

"""Kunlunxin (XPU) implementation of
``_fake_quantize_per_tensor_affine_cachemask_tensor_qparams``.

A Triton raw XPU3 payload uses SIMD quantization and packs canonical boolean
bytes directly, avoiding the backend's scalarized computed-byte stores.
ATen multiplies by the rounded fp32 reciprocal of scale and rounds to nearest
even before adding zero_point. FP fusion is disabled at both compilation stages.
Disabled quantization copies the original bytes, preserving NaNs and signed zero.

The payload's per-launch cost is high and size-independent, so tensors of at
most ``_SIMT_MAX`` elements take a plain Triton kernel instead; the two paths
are bit-identical to the CPU reference.
"""

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops._fake_quantize_per_tensor_affine_cachemask_tensor_qparams import (
    _fake_quantize_per_tensor_affine_cachemask_tensor_qparams as _generic_fq,
)
from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


# Hand-written tle.raw payloads (xpu3), precompiled once to device ELF objects
# under ../payload/obj and linked at the ELF stage via object=. This keeps the
# test path independent of the XTDK clang (which the CI runtime image does not
# ship). object= itself is only available on newer flagtree builds; on older
# toolchains the decorator raises and we fall back to the generic pure-Triton
# kernel. The three entry symbols are gems_quantize_{f32,f16,bf16} (built with
# -DFAKE_QUANT_DTYPE={0,1,2}).
_PAY_OBJ = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "payload", "obj"
)


try:
    import triton.experimental.tle as tle

    @tle.raw.dialect(
        "xpu3",
        object=os.path.join(_PAY_OBJ, "gems_quantize_f32.o"),
        arch=3,
    )
    def gems_quantize_f32(
        x, y, mask, n, scale, inv, zero, enabled, qmin, qmax, pid, np, dtype
    ): ...

    @tle.raw.dialect(
        "xpu3",
        object=os.path.join(_PAY_OBJ, "gems_quantize_f16.o"),
        arch=3,
    )
    def gems_quantize_f16(
        x, y, mask, n, scale, inv, zero, enabled, qmin, qmax, pid, np, dtype
    ): ...

    @tle.raw.dialect(
        "xpu3",
        object=os.path.join(_PAY_OBJ, "gems_quantize_bf16.o"),
        arch=3,
    )
    def gems_quantize_bf16(
        x, y, mask, n, scale, inv, zero, enabled, qmin, qmax, pid, np, dtype
    ): ...

    @libentry()
    @triton.jit
    def _simd_kernel(
        X,
        S,
        Z,
        E,
        Y,
        M,
        N,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        NP: tl.constexpr,
        DTYPE: tl.constexpr,
    ):
        scale = tl.load(S).to(tl.float32)
        inv = tl.div_rn(1.0, scale)
        zero = tl.load(Z).to(tl.float32)
        enabled = (tl.load(E) != 0).to(tl.int32)
        args = (
            X,
            Y,
            M,
            tl.cast(N, tl.int32),
            scale,
            inv,
            zero,
            enabled,
            tl.full((), QMIN, tl.int32),
            tl.full((), QMAX, tl.int32),
            tl.program_id(0),
            tl.full((), NP, tl.int32),
            tl.full((), DTYPE, tl.int32),
        )
        if DTYPE == 0:
            tle.raw.call(gems_quantize_f32, args)
        elif DTYPE == 1:
            tle.raw.call(gems_quantize_f16, args)
        else:
            tle.raw.call(gems_quantize_bf16, args)

    _HAS_TLE_RAW = True
except Exception:  # pragma: no cover - object= channel not available
    _HAS_TLE_RAW = False


# The raw payload has a large fixed cost per launch: a 4096-element tensor
# costs 19-22us, almost as much as the 16.7M-element one, i.e. it is
# launch/setup bound while the tensor is small. A plain SIMT kernel costs a
# dtype-independent ~9.5us at that size (its scalarized computed-byte store is
# only ~1-2us for a few thousand elements) and is the better choice up to about
# 32K elements; the raw payload wins from there (see the launch comment below).
_SIMT_MAX = 1 << 15
_MAGIC_C = tl.constexpr(8388608.0)
_EXP_MASK = tl.constexpr(0x7F800000)
_MAN_MASK = tl.constexpr(0x007FFFFF)


@libentry()
@triton.jit(do_not_specialize=["n"])
def _simt_kernel(
    x_ptr,
    s_ptr,
    z_ptr,
    e_ptr,
    y_ptr,
    m_ptr,
    n,
    QMIN: tl.constexpr,
    QMAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """aten-equivalent fake quantize for small inputs.

    Rounding is ties-to-even *before* zero_point is added (what the aten
    tensor-qparams kernel does); non-finite values are classified from the fp32
    bits because an unordered ``fcmp`` costs ~300-400us per vector on this
    backend, and NaN must land on ``quant_min`` (aten's ``fmin/fmax`` do not
    propagate NaN). ``fake_quant_enabled == 0`` is a bit-exact copy.

    The clamp/range test and the mask store are in the **int32** domain and the
    mask goes out through a uint8 view (see the module docstring of
    ``fake_quantize_per_tensor_affine_cachemask_simt``): the fp-compare form
    costs 9.7us at 4096 elements against 6.7us for this one regardless of
    ``num_warps``, and a ``torch.bool`` pointer is typed i1, which scalarizes
    the whole body.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    act = offs < n
    s = tl.load(s_ptr).to(tl.float32)
    z = tl.load(z_ptr).to(tl.float32)
    en = tl.load(e_ptr) != 0
    inv = tl.div_rn(1.0, s)
    qmin_f = tl.full((), QMIN, tl.float32)
    qmax_f = tl.full((), QMAX, tl.float32)
    qmin_i = tl.full((), QMIN, tl.int32)
    qmax_i = tl.full((), QMAX, tl.int32)

    xr = tl.load(x_ptr + offs, mask=act, other=0.0)
    v = xr.to(tl.float32) * inv
    av = tl.abs(v)
    ra = (av + _MAGIC_C) - _MAGIC_C
    r = tl.where(v < 0.0, -ra, ra)
    q = r + z

    bits = v.to(tl.int32, bitcast=True)
    exp_all = (bits & _EXP_MASK) == _EXP_MASK
    is_nan = exp_all & ((bits & _MAN_MASK) != 0)

    # float->int32 is undefined for NaN/+-inf, so those lanes are repaired by
    # explicit selects; the integer clamp is exact because q is integral.
    qi = q.to(tl.int32)
    qc_i = tl.minimum(tl.maximum(qi, qmin_i), qmax_i)
    inr = (qc_i == qi) & (exp_all == 0)

    qc = tl.where(exp_all, tl.where(bits < 0, qmin_f, qmax_f), qc_i.to(tl.float32))
    qc = tl.where(is_nan, qmin_f, qc)

    o = (qc - z) * s
    tl.store(y_ptr + offs, tl.where(en, o.to(y_ptr.dtype.element_ty), xr), mask=act)
    tl.store(m_ptr + offs, (inr | (~en)).to(tl.uint8), mask=act)


def _launch_simt(self, scale, zero_point, fake_quant_enabled, out, mask, n, qmin, qmax):
    # 1024 lanes is the only 1-D tile width that this backend compiles into
    # vector code for these element-wise chains (4096 lanes measured 2x slower,
    # 512/2048 are slower too). ``num_warps`` is flat between 1 and 4 at these
    # sizes; 2 matches the cachemask path. The mask is handed over as a uint8
    # view -- a torch.bool pointer is typed i1 and an i1 store scalarizes the
    # loop body.
    block = 1024
    m_view = mask.view(torch.uint8)
    grid = ((n + block - 1) // block,)
    _simt_kernel[grid](
        self,
        scale,
        zero_point,
        fake_quant_enabled,
        out,
        m_view,
        n,
        QMIN=qmin,
        QMAX=qmax,
        BLOCK=block,
        num_warps=2,
    )


def _fake_quantize_per_tensor_affine_cachemask_tensor_qparams(
    self, scale, zero_point, fake_quant_enabled, quant_min, quant_max
):
    logger.debug(
        "GEMS_KUNLUNXIN FAKE_QUANTIZE_PER_TENSOR_AFFINE_CACHEMASK_TENSOR_QPARAMS"
    )
    if not _HAS_TLE_RAW:
        return _generic_fq(
            self, scale, zero_point, fake_quant_enabled, quant_min, quant_max
        )
    if not self.is_contiguous():
        self = contiguous(self)
    out = torch.empty_like(self)
    n_elements = self.numel()
    mask = torch.empty_like(self, dtype=torch.bool)

    if n_elements == 0:
        return out, mask

    dtype = (
        0 if self.dtype == torch.float32 else (1 if self.dtype == torch.float16 else 2)
    )
    with torch_device_fn.device(self.device):
        if n_elements <= _SIMT_MAX:
            _launch_simt(
                self,
                scale,
                zero_point,
                fake_quant_enabled,
                out,
                mask,
                n_elements,
                quant_min,
                quant_max,
            )
            return out, mask
        programs = 12
        _simd_kernel[(programs, 1, 1)](
            self,
            scale,
            zero_point,
            fake_quant_enabled,
            out,
            mask,
            n_elements,
            QMIN=quant_min,
            QMAX=quant_max,
            NP=programs,
            DTYPE=dtype,
            num_warps=32,
            enable_fp_fusion=False,
        )
    return out, mask
