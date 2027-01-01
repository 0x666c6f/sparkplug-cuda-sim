# Copies, rows and mbarriers in `__shared__` arrays with a size of their own

Before, `cp.async`, `ldmatrix`, `stmatrix` and mbarriers took only the shared memory of the launch. In an array like `__shared__ uint4 rows[64];` they stopped with "outside shared memory", and `memcpy_async` of `cuda_pipeline.h` was a plain copy there, so the race check did not see a read that came before the wait.

- **[main.cu](main.cu)** is one file for nvcc and g++, with seven forms: `__nv_memcpy_async_shared_global_16`, `memcpy_async` of a pipeline, two bytes of four with zeros behind them, `cp.async`, `ldmatrix` and `stmatrix` as inline PTX, and an mbarrier that waits for copies.
- **[check.py](check.py)** works out the 1,792 words. A GB10 gave them (CUDA 13.5, `sm_121`), the same in two runs. The emulator does from an installed and moved package, in four orders of the lanes, at two levels, with and without the race check.
- **Too early:** a read before the wait, and a row used without a barrier, must stop with the whole message: the bytes, the thread, the group, and the place in the variable.
- **Control:** the same places in the shared memory of the launch, on the GB10 too. A copy into global memory still stops.
- **Five faults** must be noticed.
