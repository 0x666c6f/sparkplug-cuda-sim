# `<cuda/mdspan>` in a kernel, with the answers of a GB10

`mdspan.cu` reads and writes, in a kernel and for 2,048 rows: `cuda::layout_stride_relaxed` views with an offset and negative or zero strides (reversed, broadcast, transposed, plain), `cuda::strides`, `required_span_size`, `is_unique`, `is_exhaustive` and `is_strided`, `device_mdspan`, `restrict_mdspan` and `shared_memory_mdspan`. The last word is a hash of a `host_mdspan` on the host.

- **GB10:** gate 2504, twice the same, every bit. **Python:** each element and property is what the layout gives.
- **Not here, and not coverage:** the DLPack conversions, because neither CUDA 13.5 nor the bundled headers have `<dlpack/dlpack.h>`.
- **Control:** `-DFAULT_FLIP` reads column `C-1-j` instead of `j`, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a mdspan.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_mdspan_replay` holds the answers to gb10.txt, `libcudacxx_cuda_mdspan_faults` builds the program with each of -DFAULT_FLIP and requires that each misses them,
and `libcudacxx_cuda_mdspan_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
