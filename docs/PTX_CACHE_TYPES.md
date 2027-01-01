# Cache operators and `.nc` on global loads and stores, in every type

The translator lowers `ld.global.{ca,cg,cs,lu,cv}.T`, `ld.global.{ca,cg,cs}.nc.T` and
`st.global.{wb,cg,cs,wt}.T` for every type `T` that ptxas 13.5 takes for `sm_121a`:
- scalars `b8` to `b64`, `u`, `s`, `f32`, `f64`, and `b128`;
- `v2` and `v4` of every scalar, including the 32-byte `v4` of 64-bit types;
- `v8` of `b32`, `u32`, `s32` and `f32`.

`.lu` and `.cv` take no `.nc`. `v8` of a 16-bit type crashes ptxas 13.5 (segmentation fault). That is all of ptxas's
rule over the 705 candidates ([tests/ptx_cop_types/forms.py](../tests/ptx_cop_types/forms.py)); it takes 611.

**Coverage.** Before this, main lowered 298 of the 611: each cache operator in 29 types and `.nc` in 37. Now it lowers 601. The
303 new ones are:
- 18 types for each of the nine cache operators;
- all 47 types for each of `.ca.nc`, `.cg.nc` and `.cs.nc`.

Plain `ld.global.nc` keeps its 37 types: `tests/ptx_global_nc_displacement`, a fixture of another lane, counts that set
exactly. Its other 10 types (`v2.b16`, `v4.b16`, `v4.b8`, the 32-byte `v4` and the `v8` forms) still stop by name.
They are listed for its owner.

They take the existing lowering of the family: the operator and `.nc` change where a GB10 keeps the line, not the
bytes. A `.nc` load still needs read-only memory (`emu::weights`). Generic `ld.{cop}` without `.global` is not changed.

**Ordering is not modeled.** ptxas compiles some of these operators to ordered machine accesses:

| PTX | GB10 SASS (u32) |
|---|---|
| `ld.global.ca` | `LDG.E.STRONG.SM` |
| `ld.global.cg` | `LDG.E.STRONG.GPU` |
| `ld.global.cv` | `LDG.E.STRONG.SYS` |
| `st.global.wb` | `STG.E.STRONG.SM` |
| `st.global.cg` | `STG.E.STRONG.GPU` |
| `st.global.wt` | `STG.E.STRONG.SYS` |

For the other operators the machine code is not ordered: `ld.global.cs` and `st.global.cs` compile to `.EF`,
`ld.global.lu` to `.LU`, and every `.nc` form to `.CONSTANT`. The emulator lowers all of them as one access with
no ordering. The tests here run on one thread and check bytes only. They claim nothing about how these accesses order
between threads.

**Evidence.**
- **GB10 (gpuq gate 2597, CUDA 13.5):** the generated `hints.cu` runs each of the 601 in scope once, against fixed bytes:
  - 8- and 16-bit elements go into 16-, 32- and 64-bit registers in turn, FP values into FP and integer registers;
  - the input is bound read-only for `.nc`;
  - its 19,232 bytes were equal in two runs, and so were those of a mutant that reads one `.nc` `.s8` as `.u8`.
- **`inline_ptx_cop_types` requires:**
  - the rule's accepted list to have ptxas's digest;
  - every spelling in scope to be taken, and none that ptxas refuses;
  - the emulator's bytes to equal the GB10's and an independent model's (`oracle.py`);
  - the mutant to change its one record;
  - 18 spellings to stop by name, the 10 plain `.nc` types among them;
  - a lowering that drops sign extension to be caught.

## On a generic address

The same operators without `.global` (`ld.{ca,cg,cs,lu,cv}`, `st.{wb,cg,cs,wt}`; 261 spellings) take a generic address,
which may be in global, shared or local memory. A GB10 reads and writes all three, and the operator does not change the
bytes. Each spelling lowers as its plain generic twin (`GENERIC_COP` of tools/inline_ptx.py, on the generic ld/st of
`emu/ptx_generic_ldst.h`). Before this they were lowered as global accesses and stopped at a shared address.

**Evidence.**
- **GB10 (gpuq gate 3307):** `tests/ptx_generic_cache_operators` runs every spelling in each space, and its 783 records
  were equal in two runs. A misaligned shared address gives 716.
- **`inline_ptx_generic_cache_operators` requires:**
  - the emulator's bytes to equal the GB10's and an independent model's;
  - every spelling's three spaces to give three different records (each space holds other bytes);
  - the old global lowering to be caught;
  - 4 operand shapes, and the misaligned address, to stop by name.
- **`inline_ptx_generic_cache_operators_installed`** requires the same bytes from a relocated install.
