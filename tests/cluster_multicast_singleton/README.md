# Single-block `ctaMask 1` multicast on GB10 (`cluster_multicast_singleton`)

This fixture replays GB10 gpuq job 4032 (CUDA 13.5, sm_121, `probe.cu` unchanged). Four explicit `1x1x1` clusters of 32 threads each run with 256 B of dynamic shared memory, twice (nominal repetitions 0 and 1).

- **`encode_1x1x1_mask1`:** `__cluster_map_shared_multicast(p, 1)` at bytes 0, 32 and 255 gives `{0x400 + offset, 1}`. `__clusterSizeInBlocks()` is 1, `__clusterRelativeBlockRank()` is 0, and the shared address of `smem` is 0x400.
- **`deliver_1x1x1_mask1`:** each block writes guard words over words 4..63 and arms its mbarrier with 32 expected bytes. It then issues one 32-byte `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster` with `ctaMask 1` to words 16..23, using a per-block payload. All 60 words are dumped, so the guards around the slot are checked as well.

On GB10, both repetitions are identical. The payload lands only in the slot: 0 differing words against the expected layout, and 64 against the wrong-target layout.

`check.cpp` does 3 things:
1. It requires `gb10-4032.txt` to be well formed, with its two repetitions identical.
2. It replays both kernels on the emulator through `__cluster_map_shared_multicast` and `emu::cluster_multicast_target`, under 4 block/warp schedules, and compares all 276 words bit for bit.
3. It runs a **wrong-target control**: the same delivery into words 24..31 has to differ from GB10 in exactly 64 words.

The replay adds one `__syncwarp()` before the mbarrier wait, as `tests/cluster_multicast_2x2x1_probe` does, because the emulator only switches lanes at sync points. It changes no data.

`installed.py` runs the same replay from a relocated installed package and consumer.

**Not measured.** Delivery with an empty `ctaMask` (0) is not run on GB10. It stays a CPU-only contract in `tests/cluster_multicast_bounds` and says nothing about native behaviour.

Probe build: `gb10-probe --owner <owner> --name mcast-singleton --max-minutes 5 probe.cu` (nvcc 13.5, `-arch=sm_121`). ptxas emits an advisory that `.multicast::cluster` should be used on sm_90a/sm_100a-class targets for performance; the result is unaffected.
