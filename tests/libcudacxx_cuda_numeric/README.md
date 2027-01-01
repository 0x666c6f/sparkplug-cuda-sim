# `<cuda/numeric>` in a kernel, with the answers of a GB10

`numeric.cu` calls, in a kernel and for 4,096 rows: `cuda::isclose` of `float`, `double` and `complex<float>`, with the default and with given tolerances; `cuda::narrow_cast` to `int8_t`, `uint16_t`, `int32_t` and `float`; and `cuda::narrow` of values that fit.

- **Inputs:** NaNs, infinities, signed zeros, subnormals and values one ulp apart, in both sides of `isclose`.
- **GB10:** gate 2504, twice the same, every bit. **Python:** each word is what libcu++ documents.
- **Not here, and not coverage:** `narrow_cast<float>` of a NaN `double`, a NaN word that the host converts (EMU-LCX-HOST-FLOAT-OPERATOR-NAN-01, unsupported); `cuda::narrow` that does not fit, which traps; and the overflow functions (`add_overflow` and the others), which need the PTX carry forms of lane 5.
- **Control:** `-DFAULT_STRICT` puts equality in place of `isclose`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a numeric.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_numeric_replay` holds the answers to gb10.txt, `libcudacxx_cuda_numeric_faults` builds the program with each of -DFAULT_STRICT and requires that each misses them,
and `libcudacxx_cuda_numeric_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
