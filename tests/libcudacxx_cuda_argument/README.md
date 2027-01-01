# `<cuda/argument>` in a kernel, with the answers of a GB10

`argument.cu` takes, in a kernel and for 2,048 rows: `cuda::args::bounds` at compile time and at run time, `runtime_bounds` with its defaults, `static_bounds`, and the wrappers `immediate`, `deferred`, `deferred_sequence` and `constant` with their deduction guides.

- **GB10:** gate 2504, twice the same, every bit. **Python:** each word is what CCCL 3.5.0 documents for it.
- **Control:** `-DFAULT_ORDER` passes the bounds as they come instead of ordered, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a argument.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_argument_replay` holds the answers to gb10.txt, `libcudacxx_cuda_argument_faults` builds the program with each of -DFAULT_ORDER and requires that each misses them,
and `libcudacxx_cuda_argument_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
