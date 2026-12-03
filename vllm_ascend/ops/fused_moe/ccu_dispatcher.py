# SPDX-License-Identifier: Apache-2.0
"""Native-layout single-node and deduplicated multi-node prefill dispatchers."""

from dataclasses import dataclass

import torch
import torch_npu
from vllm.distributed.parallel_state import get_ep_group

from vllm_ascend import envs
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.ops.fused_moe.ccu_transport import CcuRuntime
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoETokenDispatchOutput
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAll2AllV
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg


class _Submitted:
    def wait(self):
        # Unlike HCCL's side stream, CCU completion is already ordered on the
        # caller stream by the AIV Done wait. Do not add a host synchronization.
        return None


@dataclass(frozen=True)
class HierarchicalCombineMetadata:
    generation: int
    rows: int
    reverse: torch.Tensor | None
    shape: torch.Size


class TokenDispatcherWithCcu(TokenDispatcherWithAll2AllV):
    def __init__(self, *, ccu_config, hidden_dim, cpu_group=None, **kwargs):
        if envs.DYNAMIC_EPLB == "true":
            raise ValueError("CCU requires static experts; DYNAMIC_EPLB must be false")
        super().__init__(**kwargs)
        self.ccu_config = ccu_config
        self.hidden_dim = hidden_dim
        self.cpu_group = cpu_group if cpu_group is not None else get_ep_group().cpu_group
        self.runtime = None
        self.active_metadata = None
        self.count_matrix = None
        self.combining = False
        self.generation = 0
        self.quantized = None
        self._validated_map = None
        if self.num_experts != self.num_local_experts * self.ep_size:
            raise ValueError("CCU requires equally partitioned contiguous experts")
        if hidden_dim <= 0 or hidden_dim % 64:
            raise ValueError("CCU hidden width must be a positive multiple of 64")
        if len(ccu_config.nodes) != self.ep_size:
            raise ValueError("CCU topology length must match EP size")

    def _validate_input(self, value):
        x, routes = value.hidden_states, value.topk_ids
        if self.active_metadata is not None:
            raise RuntimeError("Combine must consume the previous CCU Dispatch before reuse")
        if self.lora_context is not None or value.routing.global_redundant_expert_num:
            raise ValueError("CCU does not support LoRA or redundant expert placement")
        if value.routing.apply_router_weight_on_input or value.routing.mc2_mask is not None:
            raise ValueError("CCU prefill requires output weighting and unpadded AllToAll inputs")
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != self.hidden_dim:
            raise ValueError("CCU expects BF16 [tokens, hidden_dim] before native quantization")
        if x.shape[0] > self.ccu_config.token_bound or routes.shape != (x.shape[0], self.top_k):
            raise ValueError("CCU token bound or top-k mismatch")
        if value.topk_weights.shape != routes.shape:
            raise ValueError("CCU route weight shape mismatch")
        if value.quant.quant_type not in (QuantType.NONE, QuantType.W4A8MXFP, QuantType.W8A8MXFP):
            raise ValueError("CCU supports BF16 and MXFP8 E4M3/E8M0, BF16 Combine")
        if value.quant.dispatch_with_quant and not self.ccu_config.hierarchical and self.hidden_dim % 1024:
            raise ValueError("Native CCU MXFP8 scale rows require hidden_dim divisible by 1024")
        if value.quant.dispatch_with_quant and get_dynamic_mx_quant_scale_alg() != 0:
            raise ValueError("CCU MXFP8 contract requires native MX scale_alg=0")
        expert_map = value.routing.expert_map
        if expert_map is not None and expert_map is not self._validated_map:
            expected = torch.full_like(expert_map, -1)
            start = self.ep_rank * self.num_local_experts
            expected[start : start + self.num_local_experts] = torch.arange(
                self.num_local_experts,
                dtype=expert_map.dtype,
                device=expert_map.device,
            )
            if expert_map.numel() != self.num_experts or not torch.equal(expert_map, expected):
                raise ValueError("CCU requires the model's actual contiguous expert placement; EPLB unsupported")
            self._validated_map = expert_map  # static placement contract, not a per-call route cache

    def _ensure_runtime(self, quantized):
        if self.runtime is None:
            self.quantized = quantized
            self.runtime = CcuRuntime(
                self.ccu_config,
                self.cpu_group,
                self.ep_rank,
                self.ep_size,
                self.hidden_dim,
                self.top_k,
                quantized=quantized,
                raw=not self.ccu_config.hierarchical,
            )
            if self.ccu_config.hierarchical:
                cap, width = self.ccu_config.capacity, self.hidden_dim
                self.raw_input = torch.empty(
                    (cap, width), dtype=torch.uint8 if quantized else torch.bfloat16, device="npu"
                )
                self.expert_ids = torch.empty(cap, dtype=torch.int32, device="npu")
                self.expert_count = torch.empty(1, dtype=torch.int64, device="npu")
                self.raw_scales = (
                    torch.empty((cap, width // 32), dtype=torch.uint8, device="npu") if quantized else None
                )
        elif quantized != self.quantized:
            raise RuntimeError("CCU dispatcher quantization changed; use a separate model configuration")

    def _gather_expert_counts(self, counts):
        # Deliberately preserve native HCCL statistics (authorized separately
        # from payload transport). Reuse its result; no second CCU count round.
        gathered = super()._gather_expert_counts(counts)
        self.count_matrix = (
            gathered.reshape(self.ep_size, self.ep_size, self.num_local_experts).sum(-1).to(torch.int64).contiguous()
        )
        return gathered

    def _all_to_all(self, tensor, output_splits, input_splits, group):
        if group is not self.ep_group or self.count_matrix is None:
            raise RuntimeError("CCU payload lacks this Dispatch's count matrix")
        output = self.runtime.transfer(
            tensor.contiguous(), self.count_matrix, input_splits, output_splits, self.combining
        )
        return None, output, _Submitted()

    def token_dispatch(self, token_dispatch_input):
        value = token_dispatch_input
        self._validate_input(value)
        self._ensure_runtime(value.quant.dispatch_with_quant)
        self.combining = False
        if not self.ccu_config.hierarchical:
            result = super().token_dispatch(value)
        else:
            result = self._hierarchical_dispatch(value)
        self.active_metadata = result.combine_metadata
        return result

    def _hierarchical_dispatch(self, value):
        x = value.hidden_states.contiguous()
        runtime = self.runtime
        runtime.check(
            runtime.lib.hep_prepare_iteration(
                runtime.handle,
                x.shape[0],
                int(self.ccu_config.direct_only),
            )
        )
        ids = value.topk_ids.to(torch.int32).contiguous()
        ranks = torch.div(ids, self.num_local_experts, rounding_mode="floor").to(torch.int32).contiguous()
        experts = torch.remainder(ids, self.num_local_experts).to(torch.int32).contiguous()
        # Native weighted unpermute casts router probabilities to BF16 first.
        weights = value.topk_weights.to(torch.bfloat16).float().contiguous()
        data, scales = x, None
        if self.quantized:
            if x.shape[0]:
                data, scales = DeviceOperator.npu_dynamic_quant(
                    x, act_quant_type=torch.float8_e4m3fn, use_mxfp_quant=True
                )
            else:
                data = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
                scales = torch.empty((0, self.hidden_dim // 32), dtype=torch.uint8, device=x.device)
        data = data.contiguous()
        if scales is not None:
            scales = scales.contiguous()
            if scales.element_size() != 1 or scales.numel() != x.shape[0] * self.hidden_dim // 32:
                raise ValueError("Native MXFP8 scale layout does not match the CCU E8M0 wire contract")
        runtime.pending = [x, ids, ranks, experts, weights, data, scales]
        runtime.check(
            runtime.lib.hep_dispatch_v2(
                runtime.handle,
                runtime.submit_stream(),
                data.data_ptr(),
                ranks.data_ptr(),
                experts.data_ptr(),
                weights.data_ptr(),
                None,
                self.raw_input.data_ptr(),
                self.expert_ids.data_ptr(),
                self.expert_count.data_ptr(),
                scales.data_ptr() if scales is not None else None,
                self.raw_scales.data_ptr() if self.raw_scales is not None else None,
            )
        )
        # Dynamic expert-row allocation currently requires this synchronization.
        # It is inside Dispatch timing; never reuse a previous call's count.
        runtime.synchronize()
        n = int(self.expert_count.item())
        if not 0 <= n <= self.ccu_config.capacity:
            raise RuntimeError("Invalid hierarchical expert count")
        local_ids = self.expert_ids[:n]
        raw = self.raw_input[:n]
        scale = self.raw_scales[:n].view(value.quant.get_scale_type) if self.raw_scales is not None else None
        if scale is not None:
            scale = DeviceOperator.maybe_normalize_mxfp_scale_layout(scale)
        payload, scale, reverse = self._dispatch_postprocess(
            raw,
            scale,
            local_ids,
            self.quantized,
            torch.float8_e4m3fn if self.quantized else None,
        )
        if self.quantized:
            payload = payload.view(torch.float8_e4m3fn)
        counts = torch.histc(local_ids, bins=self.num_local_experts, min=0, max=self.num_local_experts).to(torch.int64)
        self.generation += 1
        return MoETokenDispatchOutput(
            hidden_states=payload,
            dynamic_scale=scale,
            group_list=counts,
            group_list_type=1,
            combine_metadata=HierarchicalCombineMetadata(self.generation, n, reverse, x.shape),
        )

    def token_combine(self, hidden_states, combine_metadata, bias=None):
        if combine_metadata is not self.active_metadata or combine_metadata is None:
            raise RuntimeError("CCU Combine metadata is stale or belongs to another Dispatch")
        if hidden_states.dtype != torch.bfloat16 or bias is not None:
            raise ValueError("CCU Combine requires BF16 expert output and no bias")
        self.combining = True
        if not self.ccu_config.hierarchical:
            result = super().token_combine(hidden_states, combine_metadata, bias)
        else:
            meta = combine_metadata
            if meta.generation != self.generation or hidden_states.shape != (meta.rows, self.hidden_dim):
                raise ValueError("Hierarchical expert output does not match this Dispatch")
            raw = hidden_states
            if meta.reverse is not None and raw.shape[0]:
                raw = torch_npu.npu_moe_token_unpermute(raw, meta.reverse)
            raw = raw.contiguous()
            # The C API requires a nonnull pointer even for zero expert rows.
            if not raw.numel():
                raw = torch.empty((1, self.hidden_dim), dtype=torch.bfloat16, device=hidden_states.device)
            result = torch.empty(meta.shape, dtype=torch.bfloat16, device=hidden_states.device)
            self.runtime.pending = [raw, result]
            self.runtime.check(
                self.runtime.lib.hep_combine(
                    self.runtime.handle,
                    self.runtime.submit_stream(),
                    raw.data_ptr(),
                    None,
                    0,
                    result.data_ptr(),
                )
            )
            # Hierarchical errors must be surfaced before the model consumes
            # output. Unlike raw transport, legacy fused kernels do not trap.
            self.runtime.synchronize()
        self.active_metadata = None
        return result

    def close(self):
        if self.runtime is not None:
            self.runtime.close()
