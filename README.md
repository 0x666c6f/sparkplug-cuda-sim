# CUDA Functional Emulator

Runs supported CUDA kernels on a CPU and checks what they compute. No GPU, CUDA
toolkit or model is needed. It says nothing about speed: it models neither
timing, caches nor occupancy.

Blocks and warps run as fibers, with selected shuffles, barriers, shared
memory, async copies, FP16 and MXFP4 operations. [Supported CUDA](docs/CUDA_SCOPE.md)
has the list and its limits. A kernel that needs more does not compile, or stops with
a message.

## Coverage of CUDA 13.5.1

<!-- coverage:begin, written by tools/coverage.py -->
Measured against the headers of CUDA 13.5.1 for `sm_121a`. [What each column means, and the evidence for each entry](coverage/README.md).

| Family | Counted | Compiles | Exercised | Equal to a GB10 | Gaps |
|---|---|---:|---:|---:|---|
| Runtime API, `cuda_runtime_api.h` | names | 306 / 338 (90.5%) | 306 / 338 (90.5%) | 264 / 338 (78.1%) | 32 absent, 34 without GB10 answers, 8 that the driver of the test machine lacks |
| Driver API, `cuda.h` | names | 428 / 487 (87.8%) | 426 / 487 (87.4%) | 386 / 487 (79.2%) | 59 absent, 2 not exercised, 18 without GB10 answers, 22 that the driver of the test machine lacks |
| Scalar functions: integers, conversions, rounding modes, FP32 and FP64 | names | 314 / 314 (100.0%) | 314 / 314 (100.0%) | 296 / 314 (94.2%) | 18 without GB10 answers |
| Fast math and debugging: `__sinf`, `__powf`, `__brkpt` | names | 14 / 18 (77.7%) | 14 / 18 (77.7%) | 11 / 18 (61.1%) | 4 absent, 3 without GB10 answers |
| Device math of `<math.h>`, FP32 | names | 82 / 88 (93.1%) | 82 / 88 (93.1%) | 82 / 88 (93.1%) | 6 absent |
| Device math of `<math.h>`, FP64 | names | 0 / 88 (0.0%) | 0 / 88 (0.0%) | 0 / 88 (0.0%) | 88 absent |
| FP16 and BF16 functions | names | 274 / 274 (100.0%) | 274 / 274 (100.0%) | 274 / 274 (100.0%) | none |
| Warps, votes, barriers, atomics, fences, address spaces | names | 100 / 104 (96.1%) | 100 / 104 (96.1%) | 75 / 104 (72.1%) | 547 of 587 overloads, 4 absent, 25 without GB10 answers |
| Clusters | names | 16 / 16 (100.0%) | 16 / 16 (100.0%) | 16 / 16 (100.0%) | none |
| Texture functions | names | 23 / 23 (100.0%) | 23 / 23 (100.0%) | 23 / 23 (100.0%) | none |
| Surface functions | names | 14 / 14 (100.0%) | 14 / 14 (100.0%) | 14 / 14 (100.0%) | none |
| FP4, FP6 and FP8 conversions | names | 56 / 56 (100.0%) | 56 / 56 (100.0%) | 56 / 56 (100.0%) | none |
| FP4, FP6 and FP8 classes: constructors, conversions, assignments | declarations | 315 / 315 (100.0%) | 308 / 315 (97.7%) | 308 / 315 (97.7%) | 7 not exercised |
| FP16 and BF16 classes and operators | declarations | 174 / 174 (100.0%) | 168 / 174 (96.5%) | 168 / 174 (96.5%) | 6 not exercised |
| Vector types and `make_` functions | declarations | 120 / 120 (100.0%) | 120 / 120 (100.0%) | 120 / 120 (100.0%) | none |
| WMMA, `nvcuda::wmma` of `mma.h` | declarations | 185 / 185 (100.0%) | 185 / 185 (100.0%) | 185 / 185 (100.0%) | none |
| Cooperative Groups | declarations | 103 / 144 (71.5%) | 83 / 144 (57.6%) | 81 / 144 (56.2%) | 41 absent, 20 not exercised, 2 without GB10 answers |
| Pipelines and barriers, `cuda_pipeline.h` and `cuda_awbarrier.h` | declarations | 35 / 36 (97.2%) | 31 / 36 (86.1%) | 31 / 36 (86.1%) | 1 absent, 4 not exercised |
| PTX `sm_121a`: statements of `<cuda/ptx>` | statements | 672 / 1,170 (57.4%) | not counted | not counted | 498 refused |
| PTX `sm_121a`: `tex`, `tld4` and `txq` | statements | 426 / 1,105 (38.5%) | not counted | not counted | 679 refused |
| PTX `sm_121a`: the whole instruction set | forms | unknown | unknown | unknown | no list of all forms |
| libcu++, `<cuda/...>` and `<cuda/std/...>` | headers | 152 / 176 (86.3%) | 30 / 176 (17.0%) | not counted | 24 do not compile, their functions are not counted |

The hardware is one GB10 with a driver of CUDA 13.0. It lacks 30 functions that 13.5 declares: they are tested on the CPU only and are not counted as equal. There is no second GPU: the 24 functions for peers, multicast and several devices that count as equal are known by their answers on one device alone. The rows count different things and have no total. cuBLAS, cuDNN and cuFFT are outside of the scope.
<!-- coverage:end -->

## Quickstart

Use Linux with GNU C++, CMake 3.16 or newer and Make.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build/quickstart
```

[examples/quickstart](examples/quickstart) runs
[a small kernel](examples/quickstart/block_sum.cu) from its `.cu` file and
compares every result.

CPU CI adds `-DCUDA_EMULATOR_FIXTURES=ON` to the first CMake command.
This enables five more checks on little-endian Linux with glibc, g++ and Python 3.8+.
Run just these checks after building with
`ctest --test-dir build -L standalone_fixture --output-on-failure`.

For three additional checks, select [Fast standalone CPU fixtures](.github/workflows/standalone-fixtures.yml)
in Actions and choose **Run workflow**. One Arm Linux job runs `shadow_draft`,
`columns_exponent` and `mma_exact` in sequence, with two minutes per step and
six minutes total. These synthetic checks need only this checkout and say nothing
about a device. Pushes and pull requests do not start them.

## Unchanged CUDA source

`g++ -include nvcc.h` gives a `.cu` file the names that nvcc gives it, with no switch and no header of the emulator. [What still differs](docs/CUDA_SCOPE.md#unchanged-source) is short.

## Block order

Blocks run one after the other, by default in ascending order (x changes fastest). [An opt-in](docs/CUDA_SCOPE.md#blocks-side-by-side) has several there at once, for blocks that wait for each other.
To run them in another order, set `CUDA_EMU_BLOCK_ORDER` before starting the program:

| Value | Order |
|---|---|
| `ascending` | The default |
| `descending` | From the last block to the first |
| `seeded:17` | Shuffled, with a decimal unsigned 32-bit seed |

Each grid restarts its traversal without drawing from the warp and lane random stream.
Different seeds can give the same order. Invalid settings and seeded grids larger than
2^64 − 1 blocks stop the launch.

A later block can hide a stray write by overwriting it with the expected
value. Compare results with an oracle in each order. Blocks still run one
at a time, so this cannot check overlap or device memory ordering.

## Use it in a project

Install the package, then build the same example against it:

```sh
cmake --install build --prefix "$PWD/build/package"
cmake -S examples/quickstart -B build/example -DCMAKE_PREFIX_PATH="$PWD/build/package"
cmake --build build/example
build/example/quickstart
```

`find_package(cuda_emulator REQUIRED)` gives these targets, and so does `add_subdirectory`:

| Target | What it is |
|---|---|
| `cuda_emulator::cuda_emulator` | The emulator. Link this one |
| `cuda_emulator::races` | The emulator with the [race check for shared memory](docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory). Link it instead |
| `cuda_emulator::sim` | The static library `libcuda_emulator_sim.a` behind the first one |

The headers are in `include/cuda-emulator`, which the targets put on the include path, so
a source file includes `"cuda_emu.h"`. For `add_subdirectory`, set `BUILD_TESTING=OFF` for the library
alone. With a different build system, use the floating-point, aliasing and fiber
flags of the CMake target. The `cuda_runtime.h` and `cuda_fp16.h` stubs belong on
the include path only for emulator translation units.

## API and ABI

[emu/api.h](emu/api.h) has both numbers.

- **API 1** is [this list](docs/CUDA_SCOPE.md), checked by [tests/api.cpp](tests/api.cpp). A new name keeps the
  number. A removed name, or another type or meaning, takes the next one.
- **ABI 2** is the memory that a caller shares with the built library. Call
  `emu::require_build()` before the first `run_grid`, in every source file that
  includes a kernel: each call checks only the file it is in.

`require_build()` stops the program if that file and the library differ in the API or
ABI number, or in the sizes and offsets listed in `emu/api.h`, or if the file fuses a
product and a sum. It sees nothing else. Headers that differ in another way pass, and
so does a file built without `-fno-strict-aliasing`, `-U_FORTIFY_SOURCE` or
`-fno-extern-tls-init`. The CMake target sets these three, and `-ffp-contract=off`
against fused sums.

[The CPU workflow](.github/workflows/cpu.yml) runs the commands above in Release and
Debug, on x86-64 and Arm. Nothing is released yet: see [the plan](docs/RELEASES.md).

The package certifies nothing about a consumer's kernels: its own tests cover only the
emulator. The repository also has a checker for a consumer's
[proof manifest](docs/PROOF_MANIFEST.md), which is not installed. It compares records and
signatures, and runs no kernel.

## CPU concurrency diagnostics

The emulator can expose scheduling-sensitive functional bugs without a GPU. Strict block and masked-warp rendezvous reject missing participants and inconsistent sites/masks for supported operations. The existing opt-in race-check target also checks byte conflicts in explicitly registered global buffers and dynamic shared memory; atomics do not imply an unrelated memory fence. Adversarial scheduling can compare complete output bytes across fixed and seeded block/warp permutations.

See the [concurrency checks](docs/CUDA_SCOPE.md#adversarial-scheduling-and-byte-comparison) and the [race-check scope](docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory). These diagnostics are useful on CPU-only CI but do not establish device timing, physical scheduling, or absence of all hardware data races.

## License

[LICENSE](LICENSE) is Apache-2.0. [NOTICE](NOTICE) names the one third-party source: the MXFP4
operand layout in `emu/mxf4_emu.h` derives from CUTLASS, under the
[BSD-3-Clause terms](LICENSES/BSD-3-Clause-CUTLASS.txt). The package installs all three files in
`share/licenses/cuda-emulator`.

`python3 tools/check_core.py` checks that the core has the listed files, that the license files
are there, and that the core includes nothing from outside itself but the C and C++ libraries.
