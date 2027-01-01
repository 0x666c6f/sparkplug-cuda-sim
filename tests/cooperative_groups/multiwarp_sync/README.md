# Multi-warp tile synchronization fixture

The same kernel body covers 64- and 128-thread tiles. In each of two
rounds, every thread writes a tag that identifies its width, block,
round and logical lane. After the tile synchronization, each lane
reads the corresponding lane in every warp of its tile. Separate
shared-memory banks keep the two rounds independent. Odd tiles make
one extra tile barrier call between rounds. The other tiles skip it.

The CUDA path forms two or four sibling tiles in each of two
256-thread blocks and uses the public `tile.sync()` operation. The
positive CUDA fixture is compiled with CUDA 13.5 for `sm_121a`.
The CPU harness runs each logical tile in its own simulator block, so
the simulator's block barrier waits for exactly that tile's lanes.
This models write visibility within a tile. It cannot verify that
sibling tiles in a single simulator block advance independently.

The CPU-only stale control replaces the tile-sized rendezvous with
`__syncwarp()`. The checker independently derives the expected word
and its source warp for all 6,144 reads. The control must produce an
unwritten sentinel in a cross-warp read at each tile width. Same-warp
reads and other values still have to match. The stale control cannot
run in the CUDA executable.

## GB10 results

Spark A job 481 captured the sibling-tile kernel in one nonexclusive gate
job capped at two minutes. Both static widths completed with two tile
barriers in even tiles and three in odd tiles. The first 2,048 words
are the 64-thread case and the next 4,096 are the 128-thread case.
They include 1,024 and 3,072 cross-warp reads respectively. All words are
little-endian unsigned 32-bit values in block, lane, round and source-warp
order within each width. The 24,576-byte capture `sibling-sync-gb10.bin`
has SHA-256 `372514de710845384ae5f1e2c0b23a1eb0499e955bcb36822cf6b17acef66882`.

CTest checks the digest and validates the hardware records against the
oracle. It compares all CPU bytes with the same capture under ascending,
descending and seeded:17. The CPU-only stale control still runs separately.

## Scheduler dependency

A production implementation requires a barrier scoped to one tile
inside a block. It must identify members, separate arrival generations,
and release only the participating lanes once all have arrived. Different
tiles at the same source site must advance independently. Visibility of
shared writes before a barrier must extend to the other warps in that tile.
The shared-memory race checker needs the same participant set and ordering.
The current block rendezvous covers all block lanes, and the warp
rendezvous covers one warp. At width 64 the scheduler must keep four sibling tile rendezvous distinct;
at width 128 it must keep two distinct. A block-wide substitute would
combine distinct tile generations or leave the odd tiles' extra arrivals
unmatched. The CPU stale control demonstrates why warp-only synchronization
does not provide visibility at either width. The fixture leaves both primitives intact.

## Run

From the repository root, use the existing configured build directory for
each configuration. Set `CACHE` to the shared compiler launcher and
`build` to the configured build directory.

```bash
cmake --build "$build" --target cg_multiwarp_sync_fixture
ctest --test-dir "$build" -R '^cg_multiwarp_sync_fixture$' -V
"$CACHE" /usr/local/cuda-13.5/bin/nvcc -std=c++17 -O3 -arch=sm_121a \
  -x cu -c tests/cooperative_groups/multiwarp_sync/sync.cpp \
  -o "$build/cg-multiwarp-sync-gb10.o"
```

## Standalone sibling reference

`python3 -IB tests/cooperative_groups/multiwarp_sync/sibling_reference.py`
runs without building the simulator. Each logical block has one shared
array per round and eight independently scheduled warps. Ascending,
descending, sibling-interleaved and two seeded schedules all replay job
481. The interleaved schedule must overlap different barrier generations
of sibling tiles within each block. A fault mode discards the tile identity
from the barrier key while retaining the tile-sized arrival count. It must
mix arrivals and expose stale reads at both widths. The ordinary checker
must reject that output. This reference steps whole warps and does not
exercise lane divergence or the production scheduler.

### Production scheduler acceptance criteria

- Scope each arrival and release by block, tile membership and generation.
  Release exactly the two or four warps in that tile after all its lanes
  arrive, and account for each member once.
- Allow siblings to advance independently. In the 256-thread fixture,
  four 64-thread siblings or two 128-thread siblings have different
  barrier counts. Each even tile has two generations and each odd tile
  has three. Completion and reuse of a barrier must not consume arrivals
  from a sibling or a different generation.
- Order the writes before each tile barrier with the reads after it in
  the scheduler and shared-memory race checker. Do not grant ordering to
  other tiles. Replay all 6,144 retained reads and preserve the stale-read
  and conflated-generation detections.

## Installed replay

Configure this directory as a standalone CMake project with
`CMAKE_PREFIX_PATH` set to the relocated emulator install. Build the
consumer and run CTest. The C++ replay uses the installed simulator
for the per-tile CPU harness and its stale-read control. The sibling
reference CTest uses the same capture and conflated-generation control
as the in-tree test. It runs in Python independently of the package.
