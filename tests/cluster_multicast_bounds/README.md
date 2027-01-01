# Cluster Multicast Boundary Fixture (`cluster_multicast_bounds`)

Standalone CPU boundary fixture registered under `CUDA_EMULATOR_FIXTURES` with label `standalone_fixture`:

- `cluster_multicast_bounds`: runs all 20 boundary cases directly against `cuda_emulator::cuda_emulator`.
- `cluster_multicast_bounds_installed`: installs `cuda_emulator` to a staging prefix, relocates the package, validates it with `tools/check_core.py --package`, builds `check.cpp` in an isolated `find_package(cuda_emulator 0.2 REQUIRED)` consumer in matching `Debug`/`Release` mode, relocates the consumer binary, deletes both consumer source and build trees, and runs all 20 boundary cases.

## CPU-only expectations

All 20 cases are **CPU-only emulator contract checks**:

- Out-of-range CTA masks, out-of-range ranks, fabricated `uint2` multicast addresses, `sm_size == 0` dynamic targets, and host-side `emu::cluster_multicast_target` calls are undefined on hardware and fail closed on the emulator.
- Dynamic shared-memory multicast address encoding (`rank * 16 MiB + 0x400 + offset`) follows the retained GB10 layout verified in [tests/cluster/gb10.json](../cluster/gb10.json).
- No merged emulator or scheduler behavior is modified by this fixture.

## What it checks (20 cases)

- **Single-block clusters (`SIZE == 1`, both `1x1x1` specified and `0x0x0` unspecified):** dynamic (`0` and `sm_size - 1`) and static (`0` and `72`) shared memory with `mask == 0` (`nullptr`) and `mask == 1` (own pointer and exact dynamic encoding `0x400 + offset`), plus fail-closed rejections for `mask == 2` and `rank == 1`.
- **Portable 2D cluster (`2x2x1`, `SIZE == 4`):** peer-mapped dynamic and static `__shared__` pointers with empty (`0`), single-bit, sparse (`0x5`, `0xA`), and full (`0xF`) masks verifying exact `to.x` rank/window/offset encoding and exact per-rank target resolution.
- **Non-portable 12-block cluster (`3x4x1`, `SIZE == 12`):** valid 12-bit mask boundaries (`0`, `1 << 11`, `0xFFF`) across all 12 ranks, plus fail-closed rejections for `mask == 0x1000` (bit 12), `mask == 0x80000000` (MSB), and `rank == 12`.
- **Fabricated / zero-smem address & host rejections:** `to.x` with encoded `rank == SIZE`, `offset == 0x3FF`, `offset == 0x400 + sm_size`, `sm_size == 0` rejecting dynamic `{0x400, 1}` while still accepting static `__shared__` multicast, and host-side `cluster_multicast_target` rejection.
- **Multi-schedule byte delivery & wrong-mask control:** `2x2x2` (`SIZE == 8`) asymmetric multicast (`mask = 0x5A`, 16-byte payload) across 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`), plus a 1-bit mutated-mask control (`0x5A ^ (1 << 2)`) detecting all 16 corrupted bytes on rank 2.
