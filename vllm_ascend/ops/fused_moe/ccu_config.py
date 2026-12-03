# SPDX-License-Identifier: Apache-2.0
"""Validated, immutable settings for the opt-in prefill CCU backend."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CcuMoeConfig:
    backend: str
    library: str
    nodes: tuple[int, ...]
    dies: tuple[int, ...]
    token_bound: int
    capacity: int
    max_paths: int = 8
    enable_l1: bool = True
    manifest: str | None = None
    aiv_blocks: int = 16
    producer_sync: bool = False

    @property
    def hierarchical(self):
        return len(set(self.nodes)) > 1

    @property
    def direct_only(self):
        return self.backend == "ccu_direct"

    @classmethod
    def parse(cls, options, world, topk):
        options = dict(options)
        options.pop("prefill_worker", None)
        allowed = set(cls.__dataclass_fields__)
        if set(options) - allowed:
            raise ValueError(f"Unknown ccu_moe options: {sorted(set(options) - allowed)}")
        if options.get("backend") not in ("ccu_direct", "ccu_multipath"):
            raise ValueError("ccu_moe.backend must be native, ccu_direct or ccu_multipath")
        if world < 2 or not 1 <= topk <= 8:
            raise ValueError("CCU requires EP>=2 and top-k in 1..8")
        for field in ("nodes", "dies"):
            entries = options.get(field)
            if not isinstance(entries, (list, tuple)) or len(entries) != world:
                raise ValueError(f"ccu_moe.{field} must have one entry per EP rank")
            if any(type(v) is not int or v < 0 for v in entries):
                raise ValueError(f"ccu_moe.{field} requires nonnegative integers")
            options[field] = tuple(entries)
        if any(d > 1 for d in options["dies"]):
            raise ValueError("CCU IO die must be 0 or 1 on each rank")
        # Canonicalize node labels without assuming contiguous rank assignment.
        labels = {n: i for i, n in enumerate(sorted(set(options["nodes"])))}
        options["nodes"] = tuple(labels[n] for n in options["nodes"])
        bound = options.get("token_bound")
        if type(bound) is not int or bound <= 0 or world * bound * topk >= 2**32:
            raise ValueError("Specify a positive common token_bound; record indices must fit uint32")
        options.setdefault("capacity", world * bound * topk)
        for field in ("capacity", "max_paths", "aiv_blocks"):
            value = options.get(field, cls.__dataclass_fields__[field].default)
            if type(value) is not int or not 0 < value < 2**32:
                raise ValueError(f"Invalid ccu_moe.{field}")
        if options.get("aiv_blocks", 16) not in (1, 2, 4, 8, 16):
            raise ValueError("aiv_blocks must be 1/2/4/8/16")
        if not isinstance(options.get("library"), str) or not options["library"].startswith("/"):
            raise ValueError("ccu_moe.library must be an absolute shared-library path")
        for field in ("enable_l1", "producer_sync"):
            if field in options and type(options[field]) is not bool:
                raise ValueError(f"ccu_moe.{field} must be boolean")
        return cls(**options)


def ccu_options(vllm_config):
    options = (getattr(vllm_config, "additional_config", None) or {}).get("ccu_moe", {})
    if not isinstance(options, dict):
        raise ValueError("additional_config.ccu_moe must be an object")
    backend = options.get("backend", "native")
    if backend == "native":
        return None
    if backend not in ("ccu_direct", "ccu_multipath"):
        raise ValueError("Unknown ccu_moe backend")
    # This initial integration is for dedicated prefill workers. Do not change
    # decode's MC2/graph path or infer prefill from a local token-count threshold.
    kv = getattr(vllm_config, "kv_transfer_config", None)
    if getattr(kv, "kv_role", None) != "kv_producer" or options.get("prefill_worker") is not True:
        raise ValueError("CCU requires a dedicated kv_producer and ccu_moe.prefill_worker=true")
    pc = vllm_config.parallel_config
    if not pc.enable_expert_parallel or pc.tensor_parallel_size != 1:
        raise ValueError("Initial CCU integration requires expert parallel and TP=1")
    if getattr(pc, "pipeline_parallel_size", 1) != 1 or getattr(pc, "prefill_context_parallel_size", 1) != 1:
        raise ValueError("Initial CCU integration requires PP=PCP=1")
    if getattr(vllm_config, "lora_config", None) or getattr(pc, "enable_eplb", False):
        raise ValueError("CCU currently requires no LoRA and static contiguous expert placement")
    if not getattr(vllm_config.model_config, "enforce_eager", False):
        raise ValueError("CCU registration/submission is not graph-capturable; set enforce_eager=true")
    return options
