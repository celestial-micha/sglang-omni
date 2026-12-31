"""BF16 Qwen3-ASR decode on Ascend 910. The caller validates physical slots."""

import torch
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al


@triton.jit
def normalize_rotate(values, weight, sine, cosine, HEADS: tl.constexpr):
    variance = tl.sum(values * values, axis=1) / 128
    inverse = (1 / tl.sqrt(variance + 1e-6)).reshape(HEADS, 1)
    normalized = (values * inverse) * weight
    first = al.extract_slice(
        normalized, offsets=(0, 0), sizes=(HEADS, 64), strides=(1, 1)
    )
    second = al.extract_slice(
        normalized, offsets=(0, 64), sizes=(HEADS, 64), strides=(1, 1)
    )
    rotated = tl.zeros((HEADS, 128), dtype=tl.float32)
    rotated = al.insert_slice(
        rotated, -second, offsets=(0, 0), sizes=(HEADS, 64), strides=(1, 1)
    )
    rotated = al.insert_slice(
        rotated, first, offsets=(0, 64), sizes=(HEADS, 64), strides=(1, 1)
    )
    return rotated * sine + normalized * cosine


@triton.jit
def asr_direct_kernel(
    packed,
    sine,
    cosine,
    query_weight,
    key_weight,
    slots,
    query_output,
    key_cache,
    value_cache,
    token_count,
):
    group = tl.program_id(1)
    lanes = tl.arange(0, 128)
    query_columns = group * 256 + tl.arange(0, 256)
    cache_columns = group * 128 + lanes
    query_scale = tl.load(query_weight + lanes).to(tl.float32)
    key_scale = tl.load(key_weight + lanes).to(tl.float32)
    for row in tl.range(tl.program_id(0), token_count, tl.num_programs(0)):
        slot = tl.load(slots + row)
        cache_offsets = slot * 1024 + cache_columns
        angles = row * 128 + lanes
        sin_row = tl.load(sine + angles).to(tl.float32).reshape(1, 128)
        cos_row = tl.load(cosine + angles).to(tl.float32).reshape(1, 128)
        source = packed + row * 4096
        queries = tl.load(source + query_columns).to(tl.float32).reshape(2, 128)
        keys = tl.load(source + 2048 + cache_columns).to(tl.float32).reshape(1, 128)
        values = tl.load(source + 3072 + cache_columns)
        query = normalize_rotate(queries, query_scale, sin_row, cos_row, 2)
        key = normalize_rotate(keys, key_scale, sin_row, cos_row, 1)
        tl.store(
            query_output + row * 2048 + query_columns,
            query.reshape(256).to(tl.bfloat16),
        )
        tl.store(key_cache + cache_offsets, key.reshape(128).to(tl.bfloat16))
        tl.store(value_cache + cache_offsets, values)


def write_validated_slots(
    packed: torch.Tensor,
    sine: torch.Tensor,
    cosine: torch.Tensor,
    query_weight: torch.Tensor,
    key_weight: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slots: torch.Tensor,
) -> torch.Tensor:
    """Write unique, checked int32 slots in contiguous [pages, 128, 8, 128] buffers."""
    token_count = packed.shape[0]
    query = packed.new_empty((token_count, 2048))
    asr_direct_kernel[(5, 8, 1)](
        packed,
        sine,
        cosine,
        query_weight,
        key_weight,
        slots,
        query,
        key_cache,
        value_cache,
        token_count,
    )
    return query
