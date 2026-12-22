"""GDN target verify on strided views of the in_proj output (taken on gfx1250): the
views equal the outputs of
fused_qkvzba_split_reshape_cat_contiguous, and the Conv1D update on the strided mixed_qkv
gives the same output, conv state and intermediate windows over several verify steps."""

import pytest
import torch

from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
    fused_qkvzba_split_reshape_cat_contiguous,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.models.qwen3_5 import _gdn_verify_projection_views
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, suite="stage-b-test-1-gpu-small")
register_amd_ci(est_time=15, suite="nightly-test-1-gpu-amd-mi35x", nightly=True)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

NK, NV, DK, DV = 16, 48, 128, 128
QKV = 2 * NK * DK + NV * DV
QKVZ = QKV + NV * DV
WIDTH, DRAFT, SLOTS = 4, 4, 64


def _state(seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    conv_state = torch.randn(SLOTS, WIDTH - 1, QKV, device="cuda", generator=g)
    # [slots, dim, 3], dim contiguous
    conv_state = conv_state.bfloat16().transpose(1, 2)
    weight = (torch.randn(QKV, WIDTH, device="cuda", generator=g) * 0.3).bfloat16()
    win_base = torch.zeros(
        SLOTS, QKV, DRAFT + WIDTH - 2, device="cuda", dtype=torch.bfloat16
    )
    return conv_state, weight, win_base


def _window(win_base):
    return win_base.as_strided(
        (SLOTS, DRAFT, QKV, WIDTH - 1),
        (QKV * (DRAFT + WIDTH - 2), 1, DRAFT + WIDTH - 2, 1),
    )


def _conv(mixed_qkv, conv_state, weight, win_base, slots, inter):
    t = mixed_qkv.shape[0]
    x = mixed_qkv.view(t // DRAFT, DRAFT, -1).transpose(1, 2)
    out = causal_conv1d_update(
        x,
        conv_state,
        weight,
        None,
        "silu",
        conv_state_indices=slots,
        intermediate_conv_window=_window(win_base),
        intermediate_state_indices=inter,
    )
    return out.transpose(1, 2).reshape(t, -1)


@pytest.mark.parametrize("row_width", [QKVZ + 128, QKVZ])
@pytest.mark.parametrize("bs", [1, 4, 10, 24])
def test_views_and_conv_match_split(row_width: int, bs: int) -> None:
    t = bs * DRAFT
    cs0, w, wb0 = _state(bs)
    cs1, wb1 = cs0.clone(), wb0.clone()
    for step in range(3):
        g = torch.Generator(device="cuda").manual_seed(100 * bs + step)
        # [q | k | v | z] rows of width row_width; packed [b | a] after them when they fit.
        buf = torch.randn(t, row_width, device="cuda", generator=g).bfloat16()
        qkvz = buf[:, :QKVZ]
        if row_width >= QKVZ + 2 * NV:
            ba = buf[:, QKVZ : QKVZ + 2 * NV]
        else:
            ba = torch.randn(t, 2 * NV, device="cuda", generator=g).bfloat16()
        slots = torch.randperm(SLOTS, device="cuda", generator=g)[:bs].to(torch.int32)
        inter = torch.randperm(SLOTS, device="cuda", generator=g)[:bs].to(torch.int32)
        mq0, z0, b0, a0 = fused_qkvzba_split_reshape_cat_contiguous(
            qkvz, ba, NK, NV, DK, DV
        )
        mq1, z1, b1, a1 = _gdn_verify_projection_views(qkvz, ba, NK, NV, DK, DV)
        assert torch.equal(mq0, mq1) and torch.equal(z0, z1)
        assert torch.equal(b0, b1) and torch.equal(a0, a1)
        assert torch.equal(
            _conv(mq0, cs0, w, wb0, slots, inter), _conv(mq1, cs1, w, wb1, slots, inter)
        )
        assert torch.equal(cs0, cs1) and torch.equal(wb0, wb1)
