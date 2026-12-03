# SPDX-License-Identifier: Apache-2.0
"""NPU raw transport correctness before any MoE integration/performance run.

Run with torchrun, TASK_QUEUE_ENABLE=0 and HCCL_OP_EXPANSION_MODE=CCU_SCHED.
No host producer synchronization is inserted before the transfer under test.
"""

import argparse
import os
from dataclasses import replace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 -- register the NPU backend

from vllm_ascend.ops.fused_moe.ccu_config import CcuMoeConfig
from vllm_ascend.ops.fused_moe.ccu_transport import CcuRuntime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--dies", required=True)
    args = parser.parse_args()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    config = CcuMoeConfig.parse(
        dict(
            backend="ccu_direct",
            library=args.library,
            nodes=[0] * world,
            dies=[int(d) for d in args.dies.split(",")],
            token_bound=16,
            capacity=world * 16,
        ),
        world,
        6,
    )
    runtime = CcuRuntime(config, dist.group.WORLD, rank, world, 5120, 6, raw=True)
    sequence = 0
    for repeat in range(3):
        for width in (32, 160, 5120, 10240):
            for transpose in (False, True):
                # Alternates zeros and asymmetric counts, including self.
                matrix = torch.tensor(
                    [[0 if s % 3 == 0 else (s + 2 * d + repeat) % 5 for d in range(world)] for s in range(world)],
                    dtype=torch.int64,
                )
                if repeat == 2:
                    matrix.zero_()  # all-empty call after nonempty reuse
                actual = matrix.T.contiguous() if transpose else matrix
                send, recv = actual[rank].tolist(), actual[:, rank].tolist()
                records = []
                for dst, rows in enumerate(send):
                    for row in range(rows):
                        records.append((torch.arange(width) + rank * 17 + dst * 3 + row + repeat) % 251)
                source = torch.stack(records).to(torch.uint8) if records else torch.empty(0, width, dtype=torch.uint8)
                # CPU oracle includes source-rank ordering, exact row bytes,
                # tails smaller than 64B and the transposed Combine exchange.
                wanted = []
                for src, rows in enumerate(recv):
                    for row in range(rows):
                        wanted.append((torch.arange(width) + src * 17 + rank * 3 + row + repeat) % 251)
                expected = torch.stack(wanted).to(torch.uint8) if wanted else torch.empty(0, width, dtype=torch.uint8)
                runtime.config = replace(config, backend="ccu_multipath" if repeat == 1 else "ccu_direct")
                result = runtime.transfer(source.npu(), matrix.npu(), send, recv, transpose)
                # Reading only AFTER the tested transfer also verifies its
                # stream ordering. Do not add a pre-transfer synchronize.
                torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
                sequence += 1
                status = runtime.synchronize()
                if status[7] != sequence:
                    raise RuntimeError(f"sequence mismatch {status[7]} != {sequence}")
                print(
                    f"CCU_TRANSPORT_ROUND_PASS rank={rank} width={width} "
                    f"transpose={int(transpose)} sequence={sequence}",
                    flush=True,
                )
    runtime.close()
    dist.barrier()
    if rank == 0:
        print(f"CCU_TRANSPORT_SMOKE_PASS world={world} rounds={sequence}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
