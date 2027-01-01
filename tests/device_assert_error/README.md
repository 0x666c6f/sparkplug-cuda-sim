# A failed assert in a kernel, against a GB10

`program.cu` is unchanged CUDA source that ran on a GB10 (CUDA 13.5, driver 580.196.07, GPU gate 2663). It ran twice with the same output: `gb10.txt` is its stdout with its exit status, and `gb10.err` is its stderr.

What the GB10 does:
- It prints `program.cu:8: void fails(int): block: [3,0,0], thread: [5,0,0] Assertion `...` failed.` and the process goes on.
- The launch returns 0, and the last error stays 0 until a synchronization. `cudaStreamSynchronize` and `cudaDeviceSynchronize` then return `cudaErrorAssert` (710).
- `cudaGetLastError` gives 710 once. The device stays broken: later launches and synchronizations give 710 again, while `cudaGetDeviceCount` still works.

The emulator does the same:
- The assert prints that line and stops the grid, including blocks on other host threads and blocks that wait at a grid barrier.
- From then on, launches (`cudaLaunchKernel`, `cudaLaunchKernelEx`, `<<<>>>`) and the two synchronizations give 710 until `cudaDeviceReset`.
- `emu::rt::device_assert_error()` in `runtime_state.h` tells other parts of the runtime.

Not compared yet, with their owners:
- `cudaMalloc`, `cudaMemcpy` and `cudaStreamCreate` after the assert. A GB10 gives 710 there; the emulator runs them. They belong to the runtime core (lane 6), which can refuse them with `emu::rt::device_assert_error()`.
- Everything after `cudaDeviceReset`. That GB10 gave 46 (`cudaErrorDevicesUnavailable`) for every later call; the emulator gives a fresh device.

The emulator builds `program.cu` with `-include nvcc.h -include last_error.h -include launch_ex.h`. The last two supply `cudaGetLastError`, `cudaPeekAtLastError` and the typed `cudaLaunchKernel` until the installed runtime has them by itself.

| Test | What it checks |
|---|---|
| `device_assert_error_replay` | `program.cu` against `gb10.txt` and `gb10.err`, and `probe.cpp`, built from the source tree. `probe.cpp` checks the emulator's ways of running blocks: one block, the default stream, two blocks on two host threads, and a cooperative grid whose other block waits at the barrier |
| `device_assert_error_faults` | `program.cu -DNDEBUG` must differ from the GB10, and `probe.cpp` with `-DNDEBUG` or `-DPASSING` must be rejected by the fault checker |
| `device_assert_error_installed` | both, from a relocated install, with the core package roster |
