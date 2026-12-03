# DeepSeek v4.1 prefill CCU integration

This is an opt-in integration based on vLLM Ascend commit
`f171c530052a51c5341b34d071ed95d63f750477`. Default/native behavior remains unchanged.
The companion transport is in `COLDTEA-L/sgl-kernel-npu`, branch
`feature/dsv41-ccu-transport`; this repository's integration branch is
`feature/dsv41-prefill-ccu-integration`.

**Validation status:** server Docker CPU checks and CANN compilation only.
New raw transport registration, stream ordering, MXFP8 scale transport and model
execution require the NPU checks below. Neither EP8 nor EP32 hardware correctness
or speedup is claimed for this integration before those checks pass. CANN 9.3.0
in `yuanwen_dsk` is supported as the validation target; do not downgrade to 9.2.0.

## Behavior and comparison boundary

| Physical topology | Preparation and reduction | Statistics | Payload and scales |
| --- | --- | --- | --- |
| Native | Unchanged native operators | Unchanged | Original AllToAllV/MC2 selector |
| CCU, one physical node | Native permutation, quantization, expert sorting, inverse permutation, weighted reduction | Native HCCL AllGather retained; its matrix is reused | CCU direct or multipath |
| CCU, multiple physical nodes | Hierarchical node deduplication/fanout and node reduction; native quantization and expert-layout primitives | CCU phase protocol | CCU across nodes **and** within nodes |

Single-node CCU does not reimplement native data processing. Native MX scales
are transferred separately, preserving shape/dtype (A5 commonly uses
`[rows, hidden/64, 2]` E8M0). Combine transposes the saved count matrix from its
own Dispatch. A later Dispatch cannot reuse an unconsumed reverse mapping.
The native count AllGather is intentionally retained: it does not conflict with
CCU payload transport and is not repeated inside the raw CCU profile.

`nodes` is the physical-node map **in EP rank order**. An EP8 group can span nodes;
EP size alone never selects the single-node specialization. Multi-node mapping
supports EP16/32/64/128 (subject to available CCU resources and real topology).
A group never spans physical nodes. Rank labels can be interleaved.

CCU raw transport currently copies native buffers asynchronously into/out of a
registered arena. These local D2D copies, matrix preparation, planning and CCU
completion are included in operator timings. This is not zero-copy. Multi-node
expert output has a dynamic row count; the adapter currently synchronizes to
allocate the native expert layout and to surface legacy fused-kernel errors.
Those waits are also timed. Microbenchmark speedup is not an end-to-end claim.

## Supported model configuration

Initial support is dedicated prefill workers (`kv_role=kv_producer`), EP enabled,
TP=PP=PCP=1, eager execution, contiguous static expert placement, no EPLB/LoRA,
BF16 activations, BF16 or MXFP8 E4M3/E8M0 Dispatch, BF16 weighted Combine.
`MX scale_alg=0` is required. Single-node MXFP8 requires hidden width divisible
by 1024 so native E8M0 scale rows meet the 32-byte transport alignment (5120 qualifies). Unsupported configurations fail explicitly.
Decode workers keep native configuration. Graph replay and concurrent forwards
on multiple streams are not supported by this first integration.

Merge the following into the prefill worker's existing `--additional-config`;
do not replace other model settings. The example is one physical EP8 node:

```json
{
  "ccu_moe": {
    "backend": "ccu_multipath",
    "prefill_worker": true,
    "library": "/absolute/sgl-kernel-npu/examples/a5_hierarchical_ep/build_vector/libhierarchical_ep.so",
    "nodes": [0, 0, 0, 0, 0, 0, 0, 0],
    "dies": [0, 0, 0, 0, 1, 1, 1, 1],
    "token_bound": 4096,
    "aiv_blocks": 16,
    "enable_l1": true
  }
}
```

Set `--enforce-eager`, `--enable-expert-parallel`, and the existing dedicated
prefill KV-transfer configuration. `token_bound` is a common maximum per EP rank,
including dummy/profile calls; it must cover the actual scheduler configuration.
It does not pad real tokens. Optional `capacity` bounds expert/wire records per
rank; the default `EP * token_bound * top_k` is conservative and can consume large
HBM. Measure memory before raising bounds. Oversized real calls fail, not truncate.

Select `native`, `ccu_direct`, or `ccu_multipath` via the same `backend` key.
For model-level comparisons, start separate runs with identical environment and
workload; do not mutate the backend mid-forward. Native keeps its actual selector;
CCU opt-in uses the AllToAll MoE interface even below the native MC2 threshold.
Report which native algorithm was selected for every workload.

Before starting Python for **all comparison groups**, set:

```bash
source /usr/local/Ascend/cann/set_env.sh
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export TASK_QUEUE_ENABLE=0
```

The existing torch_npu task queue must be disabled because the CCU C API submits
to the same stream outside torch_npu's host queue. Alternatively,
`producer_sync: true` provides a slower diagnostic mode with producer waits.
Do not compare the two queue modes as a routing speedup. HCCL bootstrap is setup
only; it does not replace cross-node CCU payload transmission.

## Step 1: build and CPU checks

Use clean checkouts, preserving any local experiments. Record both actual HEADs:

```bash
git -C "$VLLM_ASCEND" fetch ccu-fork \
  +refs/heads/feature/dsv41-prefill-ccu-integration:refs/remotes/ccu-fork/feature/dsv41-prefill-ccu-integration
git -C "$VLLM_ASCEND" switch feature/dsv41-prefill-ccu-integration
git -C "$SGL_KERNEL" fetch origin \
  +refs/heads/feature/dsv41-ccu-transport:refs/remotes/origin/feature/dsv41-ccu-transport
git -C "$SGL_KERNEL" switch feature/dsv41-ccu-transport
```

If branches already exist locally, update them with `git merge --ff-only` from
the corresponding fetched remote branch. On first checkout, `git switch` may
need `--track` and the explicit remote branch. `ccu-fork` must point to
`https://github.com/COLDTEA-L/vllm-ascend-v41-private.git`.

```bash
export HEP_DIR="$SGL_KERNEL/examples/a5_hierarchical_ep"
export PYTHONPATH="$VLLM_ASCEND:$HEP_DIR:${PYTHONPATH:-}"
python3 "$VLLM_ASCEND/tests/ut/ops/fused_moe/audit_native_ccu_boundary.py"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 \
  "$VLLM_ASCEND/tests/ut/ops/fused_moe/test_ccu_prefill.py" -v
HEP_PAYLOAD_IMPL=vector BUILD_DIR="$HEP_DIR/build_vector" bash "$HEP_DIR/build.sh"
python3 "$HEP_DIR/native_replay_runtime.py"
```

Require unit tests, `NATIVE_TRANSPORT_PLAN_PASS`, `ABI_CHECK PASS`, `BUILD PASS`,
and `NATIVE_REPLAY_RUNTIME_PASS`. Both shared libraries must come from this build
(device protocol version 3, raw transport ABI 1). Do not mix an old device library.
The preflight prints the imported source path; verify it is this checkout.

## Step 2: raw CCU transport correctness

On idle devices, first run two cards, then all eight:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  "$VLLM_ASCEND/tests/e2e/ccu_prefill/ccu_transport_smoke.py" \
  --library "$HEP_DIR/build_vector/libhierarchical_ep.so" --dies 0,0
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc_per_node=8 \
  "$VLLM_ASCEND/tests/e2e/ccu_prefill/ccu_transport_smoke.py" \
  --library "$HEP_DIR/build_vector/libhierarchical_ep.so" --dies 0,0,0,0,1,1,1,1
```

Require `CCU_TRANSPORT_SMOKE_PASS rounds=24`. Checks cover asymmetric counts,
zero-token ranks, an entirely empty call, source-rank output ordering, transpose,
repeated epochs, 32/160/5120/10240-byte rows and exact bytes. The 160-byte case
covers native scale rows that are not 64-byte aligned. This is a transport test,
not a claim that every fixture should choose an alternate path.

On failure, preserve both repo SHAs, full command, first failing rank/API,
CANN/plog logs and queue settings. Do not widen numerical tolerances or treat
other ranks' connection errors as the root cause. Do not continue performance
runs with a failed correctness check.

## Step 3: real f3long full Dispatch/Combine correctness

Use the existing restored route archive and its source hash; **do not replace it
with the aggregate matrix**, pad empty ranks or change expert placement. The
existing replay adapter loads the bundled archive by default. To select a copy,
pass `--archive /absolute/path/to/the/same/archive`. This tests real top-k routing,
not only communication. Synthetic tagged activations and weighted expert outputs
verify expert multiplicity, payload/scale bytes, token identities and reductions.

From `$HEP_DIR`, run each dtype in a fresh process:

```bash
for dtype in bf16 mxfp8; do
  torchrun --standalone --nproc_per_node=8 benchmark_moe_replay.py \
    --integrated-ccu --nodes 0,0,0,0,0,0,0,0 --dies 0,0,0,0,1,1,1,1 \
    --steps 0 243 2 --dtype "$dtype" --native-quant-type W4A8MXFP \
    --width 5120 --dispatch-aiv 16 --combine-aiv 16 \
    --library "$HEP_DIR/build_vector/libhierarchical_ep.so" \
    --warmup 2 --iterations 3 --output-dir "logs/ccu_integration/smoke_$dtype" || break
done
```

Require `MOE_REPLAY_SUITE_PASS`, summary `COMPLETE`, all six native/direct/multipath
rounds per call, and no probe failure. `CCU_MOE_RUNTIME layout=native` and
`schedule.integration=native_layout` distinguish this from the old custom HEP
processing path. Count/control rounds inside raw CCU must be zero. Native HCCL
statistics remain included in Dispatch timing. The runtime is reused across calls;
initialization is recorded separately. MXFP8 has two Dispatch transfers (scale,
payload) and one Combine transfer, BF16 has one each.

## Step 4: matched operator performance

Only after Step 3 passes, repeat Step 3 with `--warmup 10 --iterations 100` and new
output directories. Then replace `--steps 0 243 2` with `--all-steps` for all 259
calls. Use `--resume` only with the same source/library/config/data signature.
The script checks the actual native AllToAll/MC2 decision; if requested, supply
`--mc2-capacity` from the model's runtime, never guess it to force AllToAll.

Report per-call native/direct/multipath Dispatch, Combine and pair P50, plus
`multipath_vs_direct` and `multipath_vs_native` percentages. Initialization,
oracles and expert GEMM are excluded, while packing, native statistics, scale
transfer, staging, expert layout and weighted reduction are included. A sum of
call P50s is not a single operator latency. Require actual published alternate
bytes before attributing a speedup to multipath; zero alternate bytes is valid
for a workload with no useful alternate route.

## Step 5: multi-node and model validation

For EP32 use four physical nodes with eight cards each. Supply 32 `nodes` entries
(eight 0s, eight 1s, eight 2s, eight 3s), and the actual 32 local die IDs. Launch
Step 3's replay with a shared torchrun rendezvous (`--nnodes=4`, each node's
`--node_rank`, common master address/port), **not** four independent standalone
groups. All nodes must load the same library/source/archive and configuration.
EP16/64 use their actual node maps. Cross-node UB_CTP endpoints must exist;
missing paths fail catalog verification rather than falling back to HCCL payload.

Require `CCU_MOE_RUNTIME layout=hierarchical cross_node_transport=ccu` and
`schedule.single_group=0`. Check BF16/MXFP8 expert multisets, weighted Combine,
empty ranks and repeated calls before performance. The supplied real archive
supports EP8/16/32/64 expansion; EP128 requires a matching route fixture instead
of silently reshaping this archive. CPU topology/offset tests cover EP128, which
is not equivalent to a hardware run. EP8 cannot prove physical EP32 behavior.

Finally run the actual dedicated prefill model with the config above, first
`ccu_direct`, then `ccu_multipath`, and compare with `native`. Keep model weights,
requests, scheduler limits, quantization and queue mode identical. Confirm real
model output correctness and no runtime creation per layer/iteration, then
measure prefill latency and throughput. Operator replay is not a substitute for
this model-level acceptance step.
