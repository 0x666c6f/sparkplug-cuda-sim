# `<cuda/version>` alone, in a kernel and on the host, with the answers of a GB10

`version.cu` includes only `<cuda/version>` and gives, in a kernel and on the host for 256 rows: `CCCL_VERSION` (3005000) and its major, minor and patch numbers, how many of the 82 `__cccl_lib_*` macros are defined (69), and a hash of all their values.

- **GB10:** gate 2504, twice the same, every bit. **Python:** the numbers of CCCL 3.5.0.
- **Control:** `-DFAULT_STD_VER` defines one more feature macro, as a C++20 build would, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a version.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_version_replay` holds the answers to gb10.txt, `libcudacxx_cuda_version_faults` builds the program with each of -DFAULT_STD_VER and requires that each misses them,
and `libcudacxx_cuda_version_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
