# `<cuda/stream_ref>`, with the answers of a GB10

`stream_ref.cu` makes 64 streams with priorities and takes, of each `cuda::stream_ref`: `get`, `==`, `!=`, `invalid_stream`, `priority` (clamped to the device range, 0 to -5 on a GB10), `device`, `id`, `query(get_stream)`, `cuda::get_stream`, `sync`, `is_done` and `record_event`, around a kernel launched on it.

- **GB10:** gate 2493, twice the same, every bit. **Python:** each word is what CUDA documents.
- **Control:** `-DFAULT_SAME_ID` compares a copy with the id of another stream, and misses.
- For a GB10: `nvcc -O3 -std=c++17 -arch=sm_121a stream_ref.cu`, `python3 -IB check.py --inputs IN`, `./a.out IN OUT`, `python3 -IB check.py OUT --digests`.

CTest: `libcudacxx_cuda_stream_ref_replay` holds the answers to gb10.txt, `libcudacxx_cuda_stream_ref_faults` builds the program with each of -DFAULT_SAME_ID and requires that each misses them,
and `libcudacxx_cuda_stream_ref_installed` does what replay does from the package of a build that was moved. All three run through `tests/libcudacxx_replay.py`, by the steps of docs/CCCL.md.
They need libcu++: `-DCUDA_EMULATOR_LIBCUDACXX=` a toolkit's include/cccl, or `-DCUDA_EMULATOR_FIXTURES=ON`, which takes the archive in tests/cccl_headers as hosted CI does.
