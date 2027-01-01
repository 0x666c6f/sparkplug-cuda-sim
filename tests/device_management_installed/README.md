# Runtime device management on the installed runtime

`program.cu` is the unchanged source of Spark A GPU gate 2405, and `bounds.cu` that of gate 2410 (CUDA 13.5.79, driver 580.196.07, GB10). Each ran twice with identical output:
`gb10.txt`, 181 lines, SHA-256 `eb86153332d1236e1d19a6e075110cde7700017f40862c039188af27748fbca6`; `gb10-bounds.txt`, 39 lines, SHA-256 `44119fabbdf05f13fe79cac9cfc3ee6401d6ba6bb86a8a3b21275f612167356f`.
`replay.cpp` and `bounds-replay.cpp` make the same calls on the installed emulator. `installed.sh BUILD CONFIG SECTION` compares one part, then runs the replay with `--wrong`, which must differ.

| Test | What a GB10 does |
|---|---|
| `device_ordinal_edges_installed` | `cudaSetDevice` of -1, 1, 2, INT_MAX and INT_MIN gives 101 and keeps device 0; `cudaGetDevice(nullptr)` gives 1 |
| `device_limit_defaults_installed` | the first value of each `cudaLimit` 0 to 12 and of the cache setting, and the same again after `cudaDeviceReset` |
| `device_limit_roundtrip_installed` | `cudaDeviceSetLimit` and then `cudaDeviceGetLimit` for each limit and 9 sizes from 0 to SIZE_MAX |
| `device_cache_config_installed` | `cudaDeviceSetCacheConfig` takes 0 to 3, refuses 4 and -1 with 1 and keeps the setting; a null output gives 1 |
| `device_reset_installed` | `cudaDeviceReset` succeeds and keeps an earlier error for `cudaGetLastError`; device 0 stays selected |
| `device_priority_range_nulls_installed` | `cudaDeviceGetStreamPriorityRange` with either or both outputs null succeeds and fills the other one |
| `device_limit_bounds_installed` | the largest stack (523,712 bytes) and persisting L2 size (18,874,368) and one byte more, and the printf FIFO, heap and stack sizes near SIZE_MAX |

Gate 2405 showed four behaviors the emulator did not have, now fixed in its limit setter, which the driver's `cuCtxSetLimit` shares:
- a stack above 523,712 bytes or a persisting L2 size above 18,874,368 bytes is `cudaErrorInvalidValue` and keeps the old size;
- the printf FIFO and the heap take their least size first, then round up, and that rounding wraps to 0 near SIZE_MAX;
- the FIFO has 2 GiB at most.
A GB10 cuts heap sizes of 2^40 and more to its free memory at the time. Those three lines of gate 2410 are not compared.
