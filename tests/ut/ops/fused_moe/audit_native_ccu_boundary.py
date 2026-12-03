# SPDX-License-Identifier: Apache-2.0
"""Prove the native dispatcher changed only at the overridable transport hooks."""

import ast
import subprocess
from pathlib import Path


def audit(root):
    relative = "vllm_ascend/ops/fused_moe/token_dispatcher.py"
    before = subprocess.check_output(
        ["git", "show", "f171c530052a51c5341b34d071ed95d63f750477:" + relative], cwd=root, text=True
    )
    original = ast.parse(before)
    current = ast.parse((root / relative).read_text())
    dispatcher = next(
        node for node in current.body if isinstance(node, ast.ClassDef) and node.name == "TokenDispatcherWithAll2AllV"
    )
    hooks = {
        node.name: node
        for node in dispatcher.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_all_to_all", "_gather_expert_counts")
    }
    if set(hooks) != {"_all_to_all", "_gather_expert_counts"}:
        raise AssertionError("Missing native transport boundary")
    expected_hooks = ast.parse("""
def _all_to_all(self, tensor, output_splits, input_splits, group):
    return async_all_to_all(tensor, output_splits, input_splits, group)
def _gather_expert_counts(self, counts):
    return gather_from_sequence_parallel_region(counts, group=self.ep_group)
""")
    for method in expected_hooks.body:
        if ast.dump(method) != ast.dump(hooks[method.name]):
            raise AssertionError("Native default hook no longer delegates unchanged")
    dispatcher.body = [node for node in dispatcher.body if node not in hooks.values()]

    class RestoreCalls(ast.NodeTransformer):
        def visit_Call(self, node):
            self.generic_visit(node)
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == "self" and node.func.attr == "_all_to_all":
                    node.func = ast.Name(id="async_all_to_all", ctx=ast.Load())
                elif node.func.value.id == "self" and node.func.attr == "_gather_expert_counts":
                    node.func = ast.Name(id="gather_from_sequence_parallel_region", ctx=ast.Load())
                    node.keywords = [
                        ast.keyword(
                            arg="group",
                            value=ast.Attribute(
                                value=ast.Name(id="self", ctx=ast.Load()), attr="ep_group", ctx=ast.Load()
                            ),
                        )
                    ]
            return node

    RestoreCalls().visit(dispatcher)
    if ast.dump(current) != ast.dump(original):
        raise AssertionError("Native source differs beyond the reviewed transport hooks")
    print("NATIVE_BOUNDARY_AUDIT_PASS baseline=f171c530 native_prepost_unchanged=1")


if __name__ == "__main__":
    audit(Path(__file__).resolve().parents[4])
