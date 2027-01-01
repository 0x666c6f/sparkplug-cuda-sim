# Constant memory in a CCCL build

`cuda::device::is_address_from(p, space)` and the builtins `__isGlobal`, `__isShared`, `__isConstant` and `__isLocal` for eight pointers. Five point into `__constant__` variables: the first, second and last word of an array, a `double`, and a byte inside a struct. Then come one pointer into global memory, one into a `__shared__` array, and one into a local array.

A GB10 answers "constant" for the five, and the own space for each of the others, in both ways. CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2435, two equal runs. `gb10.txt` holds the SHA-256 of the 65 bytes, and `check.py` also holds them to that rule.

The emulator knows a `__constant__` variable only by the marks of [tools/constant_memory.py](../../tools/constant_memory.py). The CCCL steps of docs/CCCL.md did not make them, so this program answered "global" for each of the five. Now those steps, and with them `tests/libcudacxx_replay.py` and `tests/cccl/check.py`, preprocess with `-DCUDA_EMU_MARK_CONSTANTS` and run the tool. In a CCCL build without the marks, `cccl.h` makes each `__constant__` an error that names the missing step, so the wrong answer cannot come back silently.

| Test | What |
|---|---|
| `libcudacxx_constant_space_replay` | the GB10 answers, through the steps of docs/CCCL.md |
| `libcudacxx_constant_space_faults` | `FAULT_POINTER` (the first pointer into global memory) and `FAULT_SPACE` (constant asked as global) must each miss them |
| `libcudacxx_constant_space_installed` | as replay, from the package of a build that was moved |
| `libcudacxx_constant_space_unmarked` | the same source without `-DCUDA_EMU_MARK_CONSTANTS` does not compile, and the message names the step |

A synthetic CPU test of the address spaces: nothing is claimed about a device's caches or timing.
