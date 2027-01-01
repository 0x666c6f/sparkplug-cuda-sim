# Races on `__shared__` variables

The [race check](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory) on arrays like `__shared__ float3 sums[16];`, which are not in the memory of the launch. Before, it said nothing about them.

- **`check.cpp`:** 28 kernels in five orders of the lanes, at `-O0`, `-O1` and `-O3`, and two about fences. Each one with a race must stop with `a data race in a __shared__ variable`. Its twin has a barrier, or keeps to its own bytes, and must run to the end with the right values.
- **The first kernel** adds up like `colorSums` in NVIDIA's sample `dxtc`: `sums[T] += sums[T ^ 8]` without a barrier between the reads and the writes. A device whose lanes go in step has the right sums, and here they were wrong without a word.
- **Also there:** variables of a function and of the file, single bytes, `memcpy`, atomics, the same variable in several blocks, that of another block of the cluster, block votes, and `blockIdx`, which the emulator keeps in the same kind of memory.
- **`falsify.py`** puts seven faults into the check and the headers, and each must be noticed.

These kernels are synthetic, and no GPU ran them.

## Arrays, from an installed package

[arrays/](arrays) has six fixed-size arrays in two files of unchanged CUDA source: elements of 1 to 12 bytes, a second row, a namespace, an alignment, one array of the other file, and structs that two lanes share field by field.

- **Alone:** each lane keeps to elements of its own, without any barrier. The kernels must run to the end and give the 1,152 words of a GB10 (CUDA 13.5, `sm_121`, the same in two runs).
- **One access more,** a read or a write of an element of the other warp, must stop with the whole message: the byte that `nm -C` gives for the element, both accesses, both threads and the block.
- **[check.py](arrays/check.py)** installs and moves the package and runs both in four orders of the lanes, at `-O0`, `-O2`, with `-no-pie`, and without the race check, where all run to the end. Three faults must be noticed. One of them, a wrong byte in the message, passes `check.cpp`.
