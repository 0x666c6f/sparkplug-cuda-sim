# 32-bit elements in 64-bit registers

`tests/ptx_cop_types` and `tests/ptx_global_hints` hold every cache-operator, `.nc` and L2-hint spelling to a GB10.
Both put elements of `.b32`, `.u32` and `.s32` only in 32-bit registers. PTX also lets a load write a 32-bit element
into a 64-bit register (sign-extended for `.s32`, zero-extended otherwise) and a store take its low 4 bytes from one.
This test checks that composition for all 2,358 spellings of the two tests with 32-bit integer elements:

- **1,154** are taken and equal the GB10 and the model of `oracle.py`, byte for byte. A scalar load runs once from a
  positive and once from a negative word; a vector's lanes alternate in sign. A store's registers have nonzero upper
  halves, which must not land in memory.
- **100** plain, `.weak` and `.volatile` spellings, listed in `refused.txt`, are refused by name. Most are `.u32`
  spellings whose lowering takes only a 32-bit register (the `.b32` and `.s32` spellings of the same form are taken).
- **1,080** ordered spellings (`ld.relaxed`, `ld.acquire`, `st.relaxed`, `st.release`) are refused by name: their
  memory-order lowering takes only 32-bit registers.
- **24** `.v8` loads are left out. ptxas 13.5 stops with an internal compiler error (C7907) on a `.v8` load of
  32-bit elements into 64-bit registers once its results are used, at -O0 and -O3, with or without a cache operator.
  So no GB10 row can exist for them.

Controls: `mutant.cu` spells one `.s32` load as `.u32`, and only that record changes, on the GB10 as on the
emulator. A copy of the headers whose load helpers zero-extend signed elements must be detected (it changes the
records of the spellings lowered through those helpers).

GB10 (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3284, normal and mutant twice each, all equal. Digests are in
`gb10.json`.
