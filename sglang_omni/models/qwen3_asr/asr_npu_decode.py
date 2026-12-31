"""Guarded eager decode for Qwen3-ASR-1.7B on a single Ascend device."""

import logging
from types import MethodType

import torch
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.models.qwen3 import Qwen3Attention, Qwen3ForCausalLM
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

from sglang_omni.models.qwen3_asr.asr_npu_kernel import write_validated_slots

LOGGER = logging.getLogger(__name__)
DECODER_LAYERS = 28
MAX_DECODE_ROWS = 8
PAGE_SIZE = 128
KV_HEADS = 8
HEAD_DIM = 128
SLOT_WIDTH = KV_HEADS * HEAD_DIM


def checked_slots(slot_ids: list[int], capacity: int) -> None:
    """Reject corrupted scheduler metadata before any cache mutation."""
    if (
        not slot_ids
        or min(slot_ids) <= 0
        or max(slot_ids) >= capacity
        or len(set(slot_ids)) != len(slot_ids)
    ):
        raise ValueError(
            "ASR direct KV requires distinct positive in-range decode slots"
        )
    else:
        pass


def eligible_batch(batch: ForwardBatch, positions: torch.Tensor) -> bool:
    count = batch.batch_size
    slots = batch.out_cache_loc
    return (
        batch.forward_mode.is_decode()
        and 1 <= count <= MAX_DECODE_ROWS
        and batch.spec_info is None
        and batch.global_num_token_non_padded_cpu in (None, count)
        and batch._original_batch_size
        in (None, count)  # noqa: leading-underscore  # SGLang padding metadata
        and positions.shape == (count,)
        and positions.device.type == "npu"
        and slots is not None
        and slots.device == positions.device
        and slots.dtype == torch.int64
        and slots.shape == (count,)
        and slots.is_contiguous()
    )


def compatible_buffer(buffer: torch.Tensor, device: torch.device) -> bool:
    return (
        buffer.device == device
        and buffer.dtype == torch.bfloat16
        and buffer.ndim == 4
        and buffer.shape[1:] == (PAGE_SIZE, KV_HEADS, HEAD_DIM)
        and 0 < buffer.numel() < 2**31
        and buffer.is_contiguous()
    )


def prepare_slots(batch: ForwardBatch, positions: torch.Tensor) -> torch.Tensor | None:
    if not eligible_batch(batch, positions):
        return None
    else:
        pass
    backend = get_attn_backend()
    if type(backend).__name__ != "AscendAttnBackend":
        return None
    else:
        pass
    pool = backend.token_to_kv_pool
    if (
        type(pool).__name__ != "NPUMHATokenToKVPool"
        or pool.page_size != PAGE_SIZE
        or pool.start_layer != 0
        or pool.use_fia
        or pool.is_modelslim_mxfp8
        or pool.use_scatter_pa_kv_cache
        or len(pool.k_buffer) != DECODER_LAYERS
        or len(pool.v_buffer) != DECODER_LAYERS
    ):
        return None
    else:
        pass
    first = pool.k_buffer[0]
    if not compatible_buffer(first, positions.device):
        return None
    else:
        pass
    slots = batch.out_cache_loc
    checked_slots(slots.tolist(), first.numel() // SLOT_WIDTH)
    return slots.to(torch.int32)


def direct_attention(
    self: Qwen3Attention,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    forward_batch: ForwardBatch,
) -> torch.Tensor:
    slots = getattr(forward_batch, "asr_direct_slots", None)
    if (
        slots is None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dtype != torch.bfloat16
    ):
        return Qwen3Attention.forward(self, positions, hidden_states, forward_batch)
    else:
        pass
    layer = self.attn.layer_id
    pool = get_attn_backend().token_to_kv_pool
    keys, values = pool.k_buffer[layer], pool.v_buffer[layer]
    device = hidden_states.device
    if (
        slots.device != device
        or not compatible_buffer(keys, device)
        or not compatible_buffer(values, device)
        or keys.shape != values.shape
        or keys.shape != pool.k_buffer[0].shape
        or keys.data_ptr() == values.data_ptr()
    ):
        return Qwen3Attention.forward(self, positions, hidden_states, forward_batch)
    else:
        pass
    packed, _ = self.qkv_proj(hidden_states)
    if layer == 0:
        self.rotary_emb.get_cos_sin_with_position(positions)
    else:
        pass
    sine, cosine = self.rotary_emb.position_sin, self.rotary_emb.position_cos
    query_weight, key_weight = self.q_norm.weight, self.k_norm.weight
    count = slots.numel()
    if (
        packed.shape != (count, 4096)
        or packed.dtype != torch.bfloat16
        or not packed.is_contiguous()
        or packed.device != device
        or any(
            tensor.numel() != size
            or tensor.device != device
            or not tensor.is_contiguous()
            or tensor.dtype not in (torch.bfloat16, torch.float32)
            for tensor, size in (
                (sine, count * 128),
                (cosine, count * 128),
                (query_weight, 128),
                (key_weight, 128),
            )
        )
    ):
        return Qwen3Attention.forward(self, positions, hidden_states, forward_batch)
    else:
        pass
    query = write_validated_slots(
        packed, sine, cosine, query_weight, key_weight, keys, values, slots
    )
    attention = self.attn(query, None, None, forward_batch, save_kv_cache=False)
    output, _ = self.o_proj(attention)
    if not self.asr_direct_active:
        self.asr_direct_active = True
        LOGGER.info(f"ASR direct KV active layer={layer}")
    else:
        pass
    return output


def enable_direct_decode(model: Qwen3ForCausalLM) -> bool:
    parallel = get_parallel()
    deterministic = get_exec().deterministic
    layers = model.model.layers
    if (
        not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
        or parallel.tp_size != 1
        or parallel.pp_size != 1
        or parallel.dp_size != 1
        or get_spec().speculative_algorithm is not None
        or deterministic.enable_deterministic_inference
        or deterministic.rl_on_policy_target is not None
        or len(layers) != DECODER_LAYERS
    ):
        return False
    else:
        pass
    for index, layer in enumerate(layers):
        attention = layer.self_attn
        if (
            type(attention) is not Qwen3Attention
            or attention.attn.layer_id != index
            or attention.start_layer != 0
            or attention.attn.is_cross_attention
            or (attention.q_size, attention.kv_size, attention.head_dim)
            != (2048, 1024, 128)
            or attention.q_norm.variance_epsilon != 1e-6
            or attention.k_norm.variance_epsilon != 1e-6
            or getattr(attention.q_norm, "bias", None) is not None
            or getattr(attention.k_norm, "bias", None) is not None
            or not getattr(attention.rotary_emb, "is_neox_style", False)
        ):
            return False
        else:
            pass
    for layer in layers:
        attention = layer.self_attn
        attention.asr_direct_active = False
        attention.forward = MethodType(direct_attention, attention)
    return True
