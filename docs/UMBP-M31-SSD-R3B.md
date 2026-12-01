# UMBP MiniMax-M3.1 SSD config "r3b": MoRI side

This branch is the MoRI that ran the r3b point (TP4 MiniMax-M3.1-Flash MXFP4,
1 x MI355X node, AgentX c96, 1 h): **119,604 tok/s/GPU** with a 64 GB DRAM
tier + 2 TB SSD tier, against 120.9k tok/s/GPU with a 2 TB DRAM-only pool.
The vLLM side (UMBP connector overlay, engine flags, how to run) is on the
`umbp-m31-ssd-r3b` branch of github.com/ChengYM5685/vllm, file
`docs/umbp_m31_ssd_r3b.md`.

## What is on the branch

| commit | what |
|---|---|
| `94c7f60f7` | upstream main (#1089) |
| 8 x `fix(umbp): ...` up to `607ad2392` | the "ssdfix1127" fixes (io_uring EAGAIN/drain, standalone server heap buffers, GPU ordinal by PCI bus id, PID-namespace isolation, SSD write-failure reason + reclaim ahead of writers) |
| `feat(umbp): say who holds the SSD staging arena when a put is refused` | staging occupancy metrics (write vs read pages), diagnostics only |
| `feat(umbp): keep part of the SSD staging arena for puts (opt-in)` | `UMBP_SSD_STAGING_WRITE_RESERVE_PCT`, `UMBP_SSD_LOCAL_READ_BUDGET_PCT`; both default 0 = unchanged behaviour; **r3b does not set them** |
| `feat(umbp): count SSD keys asked for again after eviction, ...` | `UMBP_SSD_EVICTED_TRACK_KEYS=N` opt-in diagnostics; r3b sets 2000000 (~100 MB table) |

Every git-tracked file outside `3rdparty/` is byte-identical to the source
tree the image's wheel was built from (`amd_mori-1.2.6.dev0+g94c7f60f.ssdfix1127ssdw`,
image `local/vllm-rocm:m31-75bc8cf1-mori-ssdw`). Submodule commits were not
re-verified (the build tree was not a git checkout).

BatchPrefetch (#823) and BatchTouch (#779, #882), which the vLLM overlay
uses for `prefetch_on_enqueue` and `touch_gpu_hits`, are already in
`94c7f60f7`.

## Build

```bash
BUILD_UMBP=ON MORI_GPU_ARCHS=gfx950 pip wheel --no-build-isolation --no-deps -w out .
pip install --no-deps --force-reinstall out/amd_mori-*.whl   # into the vLLM image
```

## Pool settings used by r3b

The pool is `umbp_standalone_server` started inside the engine container
(endpoint `unix:///tmp/umbp/standalone.grpc.sock`) with:

```bash
UMBP_STANDALONE_ADDRESS=unix:///tmp/umbp/standalone.grpc.sock
UMBP_DRAM_CAPACITY=64000000000 UMBP_DRAM_USE_HUGEPAGES=0 UMBP_SSD_ENABLED=0
UMBP_BACKEND_POLICY=/path/to/policy-r3b.json
UMBP_SSD_SEGMENT_SIZE=67108864
UMBP_EMBEDDED_DRAM_PAGE_SIZE=65536 UMBP_DISTRIBUTED_DRAM_PAGE_SIZE=65536
UMBP_SSD_DURABILITY=relaxed UMBP_SSD_DIRECT_IO=1 UMBP_SSD_VERIFY_CRC=1
UMBP_SSD_EVICTED_TRACK_KEYS=2000000
UMBP_DISTRIBUTED_CACHE_REMOTE_FETCHES=0 UMBP_DISTRIBUTED_RANGED_LOCALITY_PREFETCH=0
```

(`UMBP_SSD_ENABLED=0` only turns off the legacy single-SSD switch; the SSD
tier comes from the policy file.) The run also set the `UMBP_HBM_COPY_DEBUG*` /
`UMBP_RANGED_CALL_DEBUG*` summary loggers, which only log.

`policy-r3b.json` (8 comma-separated directories on one XFS volume = one
ShardedSsdTier with 8 shards; `staging_slots` 1048576 x 64 KiB = 64 GiB):

```json
{
  "backends": {
    "dram": {"type": "dram", "capacity": "64000000000B"},
    "ssd": {"type": "ssd", "capacity": "2000000000000B",
            "path": "/ssd/s0,/ssd/s1,/ssd/s2,/ssd/s3,/ssd/s4,/ssd/s5,/ssd/s6,/ssd/s7",
            "staging_slots": 1048576}
  },
  "tiers": [
    {"name": "hot", "backends": {"dram": 1}, "offload_to": ["ssd"],
     "offload_trigger": "on_evict", "high_watermark": 0.95, "low_watermark": 0.9},
    {"name": "cold", "backends": {"ssd": 1},
     "high_watermark": 0.95, "low_watermark": 0.9}
  ]
}
```

## r3b pool counters (timed 1 h window)

- Prompt tokens: GPU hit 0.693, external hit 0.255 (DRAM 0.018 + SSD 0.237), recompute 0.052.
- Pool reads: DRAM 1,694 GiB + SSD 22,309 GiB (avg 6.61 GB/s, minute peak 20.9 GB/s).
- SSD writes 3,060 GiB (avg 0.91 GB/s); `SSD write failed` lines: 0; connector load/store failures: 0.
- DRAM -> SSD demotions 26.2 M keys; demote failures 1.66 M over the whole run
  (pool counter; the engine saw no load/store failure).
