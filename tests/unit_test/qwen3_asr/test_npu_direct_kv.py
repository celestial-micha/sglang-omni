"""Compare the ASR decode path with the Ascend two-op reference."""

from types import SimpleNamespace

import pytest
import torch

torch_npu = pytest.importorskip("torch_npu")
pytestmark = pytest.mark.skipif(not torch.npu.is_available(), reason="requires Ascend")


@pytest.mark.parametrize("count", [1, 2, 5, 8])
@torch.inference_mode()
def test_direct_kv_matches_reference(count):
    from sgl_kernel_npu.norm.split_qkv_rmsnorm_rope import split_qkv_rmsnorm_rope

    from sglang_omni.models.qwen3_asr.asr_npu_kernel import write_validated_slots

    rng = torch.Generator().manual_seed(621)

    def sample(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=rng).npu()

    ids = [127, 128, 9, 511, 1, 260, 256, 132][:count]
    slots = torch.tensor(ids, dtype=torch.int32, device="npu")
    packed = sample(count, 4096)
    qw, kw = sample(128), sample(128)
    angles = torch.randn(count, 64, generator=rng).repeat(1, 2)
    sine, cosine = angles.sin().bfloat16().npu(), angles.cos().bfloat16().npu()
    keys, values = sample(4, 128, 8, 128), sample(4, 128, 8, 128)
    ref_keys, ref_values = keys.clone(), values.clone()
    ref_query, k, v = split_qkv_rmsnorm_rope(
        packed, sine, cosine, 2048, 1024, 128, 1e-6, qw, kw
    )
    torch_npu._npu_reshape_and_cache(  # noqa: leading-underscore  # torch_npu API
        key=k.view(count, 8, 128),
        value=v.view(count, 8, 128),
        key_cache=ref_keys,
        value_cache=ref_values,
        slot_indices=slots,
    )
    query = write_validated_slots(packed, sine, cosine, qw, kw, keys, values, slots)

    # Comparing every page covers both scattered writes and untouched slots.
    assert torch.equal(query.cpu(), ref_query.cpu())
    assert torch.equal(keys.cpu(), ref_keys.cpu())
    assert torch.equal(values.cpu(), ref_values.cpu())


@pytest.mark.parametrize("ids", [[], [0], [-1], [1, 1], [512], [2**32 + 1]])
def test_reject_invalid_slots_before_int32_cast(ids):
    from sglang_omni.models.qwen3_asr.asr_npu_decode import checked_slots

    with pytest.raises(ValueError, match="decode slots"):
        checked_slots(ids, 512)


def test_skip_ineligible_batches_before_backend_lookup():
    from sglang_omni.models.qwen3_asr.asr_npu_decode import (
        eligible_batch,
        prepare_slots,
    )

    positions = torch.arange(2, device="npu")
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        batch_size=2,
        out_cache_loc=positions + 1,
        spec_info=None,
        global_num_token_non_padded_cpu=2,
        _original_batch_size=None,
    )
    assert eligible_batch(batch, positions)
    assert prepare_slots(batch, positions.repeat(3, 1)) is None
    for change in (
        dict(forward_mode=SimpleNamespace(is_decode=lambda: False)),
        dict(_original_batch_size=1),
        dict(global_num_token_non_padded_cpu=1),
        dict(spec_info=object()),
        dict(out_cache_loc=positions.int()),
    ):
        assert (
            prepare_slots(SimpleNamespace(**(vars(batch) | change)), positions) is None
        )
