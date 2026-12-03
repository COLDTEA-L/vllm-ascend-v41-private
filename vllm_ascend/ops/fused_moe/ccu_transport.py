# SPDX-License-Identifier: Apache-2.0
"""Persistent CCU runtime owned by one EP dispatcher, never a process singleton.

HCCL is used to bootstrap registrations only. Native-layout callers supply the
already gathered expert counts. Hierarchical callers exchange counts in CCU.
"""

import ctypes as C

import torch
import torch.distributed as dist

from vllm_ascend import envs


class CcuRuntime:
    def __init__(self, config, cpu_group, rank, world, width, topk, quantized=False, raw=False):
        if not config.producer_sync and not envs.VLLM_ASCEND_CCU_TASK_QUEUE_DISABLED:
            raise RuntimeError(
                "CCU ctypes submission requires TASK_QUEUE_ENABLE=0 before Python starts, "
                "or ccu_moe.producer_sync=true (synchronizing diagnostic mode)."
            )
        self.config, self.rank, self.world = config, rank, world
        self.width, self.topk, self.raw = width, topk, raw
        self.stream = torch.npu.current_stream()
        self.device = torch.device("npu", torch.npu.current_device())
        self.handle = C.c_void_p()
        self.pending = []
        self.lib = C.CDLL(config.library, mode=C.RTLD_GLOBAL)
        p, u, q = C.c_void_p, C.c_uint32, C.c_uint64
        self.lib.hep_last_error.restype = C.c_char_p
        self.lib.hep_root_bytes.restype = u
        self.lib.hep_get_root.argtypes = [p]
        self.lib.hep_transport_abi.restype = C.c_int
        if self.lib.hep_transport_abi() != 1:
            raise RuntimeError("Rebuild the companion CCU transport library (ABI 1 required)")
        self.lib.hep_create_v2.argtypes = [u] * 6 + [p] * 3 + [u] * 2 + [C.c_char_p, p, p, u, u, p]
        self.lib.hep_configure.argtypes = [p, u, u, u]
        self.lib.hep_transport_configure.argtypes = [p]
        self.lib.hep_transport.argtypes = [p] * 5 + [q] * 3 + [u] * 2
        self.lib.hep_prepare_iteration.argtypes = [p, u, u]
        self.lib.hep_dispatch_v2.argtypes = [p] * 12
        self.lib.hep_combine.argtypes = [p] * 4 + [u, p]
        self.lib.hep_synchronize.argtypes = [p, p]
        self.lib.hep_close.argtypes = [p]
        self.lib.hep_execution_metrics_v3.argtypes = [p, p]
        if dist.get_world_size(cpu_group) != world or dist.get_rank(cpu_group) != rank:
            raise ValueError("CCU bootstrap CPU group must use the EP rank ordering")
        # Compare all integration settings before any variable-sized collective.
        signature = (config, width, topk, quantized, raw)
        signatures = [None] * world
        dist.all_gather_object(signatures, signature, group=cpu_group)
        if any(s != signature for s in signatures):
            raise ValueError("CCU configuration differs between EP ranks")
        roots = []
        for _ in range(2):
            root = C.create_string_buffer(self.lib.hep_root_bytes())
            if rank == 0:
                self.check(self.lib.hep_get_root(root))
            payload = [root.raw if rank == 0 else None]
            source = dist.get_global_rank(cpu_group, 0)
            dist.broadcast_object_list(payload, src=source, group=cpu_group)
            C.memmove(root, payload[0], len(payload[0]))
            roots.append(root)
        # One deduplication group per physical node, including noncontiguous maps.
        topology = [(u * world)(*a) for a in (config.nodes, config.nodes, config.dies)]
        self.check(
            self.lib.hep_create_v2(
                rank,
                world,
                config.token_bound,
                width,
                topk,
                config.capacity,
                *topology,
                config.max_paths,
                int(config.enable_l1),
                config.manifest.encode() if config.manifest else None,
                *roots,
                2 if quantized else 1,
                1,
                C.byref(self.handle),
            )
        )
        self.check(self.lib.hep_configure(self.handle, config.aiv_blocks, config.aiv_blocks, 1))
        if raw:
            self.check(self.lib.hep_transport_configure(self.handle))
        print(
            f"CCU_MOE_RUNTIME rank={rank} world={world} backend={config.backend} "
            f"layout={'native' if raw else 'hierarchical'} cross_node_transport=ccu "
            f"producer_sync={int(config.producer_sync)} context_creations=1",
            flush=True,
        )

    def check(self, result):
        if result:
            raise RuntimeError(self.lib.hep_last_error().decode())

    def submit_stream(self):
        stream = torch.npu.current_stream()
        if stream.npu_stream != self.stream.npu_stream:
            raise RuntimeError("CCU dispatcher is bound to one stream; graph/multistream replay is unsupported")
        if self.config.producer_sync:
            stream.synchronize()
        return stream.npu_stream

    def synchronize(self):
        status = (C.c_uint64 * 8)()
        self.check(self.lib.hep_synchronize(self.handle, status))
        self.pending.clear()
        return list(status)

    def transfer(self, tensor, matrix, input_splits, output_splits, transpose=False):
        if not tensor.is_contiguous() or tensor.device != self.device:
            raise ValueError("CCU payload must be contiguous on this rank's NPU")
        if matrix.dtype != torch.int64 or matrix.shape != (self.world, self.world) or not matrix.is_contiguous():
            raise ValueError("CCU matrix must be contiguous device int64 [EP, EP]")
        if matrix.device != self.device:
            raise ValueError("CCU matrix is on a different device")
        send, recv = sum(map(int, input_splits)), sum(map(int, output_splits))
        if len(input_splits) != self.world or len(output_splits) != self.world:
            raise ValueError("CCU split vector length must equal EP size")
        if any(int(n) < 0 for n in (*input_splits, *output_splits)):
            raise ValueError("Negative CCU split")
        if send != tensor.shape[0] or max(send, recv) > self.config.capacity:
            raise ValueError("CCU row count/capacity mismatch")
        row_bytes = tensor.element_size()
        for size in tensor.shape[1:]:
            row_bytes *= size
        if row_bytes % 32:
            raise ValueError("CCU native row width must be a multiple of 32 bytes")
        output = torch.empty((recv, *tensor.shape[1:]), dtype=tensor.dtype, device=tensor.device)
        self.check(
            self.lib.hep_transport(
                self.handle,
                self.submit_stream(),
                tensor.data_ptr(),
                output.data_ptr(),
                matrix.data_ptr(),
                send,
                recv,
                row_bytes,
                int(transpose),
                int(self.config.direct_only),
            )
        )
        # Enqueued local copies and the AIV Done wait live on this same stream.
        # record_stream protects allocator reuse; no D2H payload or host wait.
        tensor.record_stream(self.stream)
        matrix.record_stream(self.stream)
        output.record_stream(self.stream)
        return output

    def metrics(self):
        words = (C.c_uint64 * 23)()
        self.check(self.lib.hep_execution_metrics_v3(self.handle, words))
        return list(words)

    def close(self):
        if self.handle:
            self.check(self.lib.hep_close(self.handle))
            self.handle = C.c_void_p()
            self.pending.clear()
