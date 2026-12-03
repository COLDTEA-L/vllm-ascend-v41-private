# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests, runnable without importing vLLM/torch_npu or an NPU.

Execute real dispatcher hook methods with an isolated native boundary double.
C++ transport-plan tests separately verify matrix offsets at EP2..128. Hardware
replay verifies the actual native preprocessing, quantization and CCU transfer.
"""

import ast
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "vllm_ascend/ops/fused_moe"


def load_config():
    spec = importlib.util.spec_from_file_location("ccu_test_config", SOURCE / "ccu_config.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class NativeBoundary:
    def __init__(self, **kwargs):
        self.num_experts = kwargs["num_experts"]
        self.num_local_experts = kwargs["num_local_experts"]
        self.ep_size = kwargs["world"]
        self.ep_rank = 0
        self.ep_group = object()
        self.lora_context = None

    def _gather_expert_counts(self, counts):
        self.gathers += 1
        return self.global_counts

    def token_dispatch(self, value):
        self._gather_expert_counts(value)
        for data in self.wire:
            self._all_to_all(data, self.recv, self.send, self.ep_group)[2].wait()
        return SimpleNamespace(combine_metadata=object())

    def token_combine(self, tensor, metadata, bias):
        return self._all_to_all(tensor, self.send, self.recv, self.ep_group)[1]


def load_dispatcher():
    tree = ast.parse((SOURCE / "ccu_dispatcher.py").read_text())
    classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in ("_Submitted", "TokenDispatcherWithCcu")
    ]
    namespace = {
        "TokenDispatcherWithAll2AllV": NativeBoundary,
        "torch": torch,
        "envs": SimpleNamespace(DYNAMIC_EPLB="false"),
    }
    exec(compile(ast.Module(body=classes, type_ignores=[]), str(SOURCE / "ccu_dispatcher.py"), "exec"), namespace)
    return namespace["TokenDispatcherWithCcu"]


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.module = load_config()
        self.options = dict(
            backend="ccu_direct", library="/tmp/lib.so", nodes=[0] * 8, dies=[0] * 4 + [1] * 4, token_bound=32
        )

    def test_ep_sizes_and_physical_nodes(self):
        for size in (8, 16, 32, 64, 128):
            # Interleaved EP ranks are valid; labels need not be consecutive.
            nodes = [100 + r % max(1, size // 8) for r in range(size)]
            config = self.module.CcuMoeConfig.parse(dict(self.options, nodes=nodes, dies=[0] * size), size, 6)
            self.assertEqual(config.hierarchical, size > 8)
            self.assertEqual(config.capacity, size * 32 * 6)
        config = self.module.CcuMoeConfig.parse(dict(self.options, nodes=[20, 30] * 4), 8, 6)
        self.assertTrue(config.hierarchical)  # EP8 can span physical nodes too.

    def test_invalid_configs_fail_before_registration(self):
        for field, value in (
            ("nodes", [0]),
            ("dies", [2] * 8),
            ("token_bound", 0),
            ("token_bound", 2**32),
            ("aiv_blocks", 3),
            ("capacity", -1),
            ("backend", "typo"),
            ("library", "relative.so"),
            ("enable_l1", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.module.CcuMoeConfig.parse(dict(self.options, **{field: value}), 8, 6)

    def test_native_default_is_untouched(self):
        self.assertIsNone(self.module.ccu_options(SimpleNamespace()))
        self.assertIsNone(
            self.module.ccu_options(SimpleNamespace(additional_config={"ccu_moe": {"backend": "native"}}))
        )

    def test_only_dedicated_eager_prefill(self):
        config = SimpleNamespace(
            additional_config={"ccu_moe": dict(self.options, prefill_worker=True)},
            kv_transfer_config=SimpleNamespace(kv_role="kv_producer"),
            lora_config=None,
            parallel_config=SimpleNamespace(enable_expert_parallel=True, tensor_parallel_size=1, enable_eplb=False),
            model_config=SimpleNamespace(enforce_eager=True),
        )
        self.assertIsNotNone(self.module.ccu_options(config))
        for obj, field, bad, good in (
            (config.kv_transfer_config, "kv_role", "kv_consumer", "kv_producer"),
            (config.model_config, "enforce_eager", False, True),
            (config.parallel_config, "enable_eplb", True, False),
            (config.parallel_config, "tensor_parallel_size", 2, 1),
        ):
            setattr(obj, field, bad)
            with self.assertRaises(ValueError):
                self.module.ccu_options(config)
            setattr(obj, field, good)


class DispatcherBoundaryTests(unittest.TestCase):
    def test_native_statistics_scale_payload_and_inverse_counts(self):
        config = load_config().CcuMoeConfig.parse(
            dict(backend="ccu_multipath", library="/tmp/lib.so", nodes=[0] * 8, dies=[0] * 8, token_bound=32), 8, 6
        )
        dispatcher = load_dispatcher()(
            ccu_config=config, hidden_dim=5120, cpu_group=object(), world=8, num_experts=384, num_local_experts=48
        )
        matrix = torch.arange(64).reshape(8, 8) % 7
        matrix[0] = 0  # zero local tokens does not imply zero incoming rows
        counts = torch.zeros(8, 8, 48, dtype=torch.int64)
        counts[:, :, 0] = matrix
        dispatcher.global_counts = counts.flatten()
        dispatcher.gathers = 0
        dispatcher.send, dispatcher.recv = matrix[0].tolist(), matrix[:, 0].tolist()
        dispatcher.wire = (torch.empty(0, 80, 2, dtype=torch.uint8), torch.empty(0, 5120, dtype=torch.uint8))
        calls = []

        def transfer(tensor, actual_matrix, send, recv, transpose):
            torch.testing.assert_close(actual_matrix, matrix)
            calls.append((tensor.shape, tuple(send), tuple(recv), transpose))
            return torch.empty((sum(recv), *tensor.shape[1:]), dtype=tensor.dtype)

        dispatcher.runtime = SimpleNamespace(transfer=transfer)
        dispatcher._validate_input = lambda value: None
        dispatcher._ensure_runtime = lambda quantized: None
        value = SimpleNamespace(quant=SimpleNamespace(dispatch_with_quant=True))
        result = dispatcher.token_dispatch(value)
        output = dispatcher.token_combine(
            torch.empty(sum(dispatcher.recv), 5120, dtype=torch.bfloat16), result.combine_metadata
        )
        self.assertEqual(dispatcher.gathers, 1)
        self.assertEqual([v[3] for v in calls], [False, False, True])
        self.assertEqual(calls[0][0], (0, 80, 2))  # preserve native 3D MX scales
        self.assertEqual(calls[2][1:3], (tuple(dispatcher.recv), tuple(dispatcher.send)))
        self.assertEqual(output.shape, (0, 5120))
        with self.assertRaises(RuntimeError):
            dispatcher.token_combine(output, result.combine_metadata)
        with self.assertRaises(RuntimeError):
            dispatcher._all_to_all(output, [], [], object())


if __name__ == "__main__":
    unittest.main()
