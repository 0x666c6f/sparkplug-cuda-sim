# Surface reductions as a GB10 does them

`emu::surface::reduce` (emu/surface.h) is the engine side of `sured.b` of PTX: one atomic add, min, max, and or or
of a surface element with an operand. The PTX translator is not changed here; wiring `sured.b` to this function is
for the lane that owns it.

[capture.cu](capture.cu) runs every `sured.b` form that `ptxas` 13.5 takes for an `sm_121a` as inline PTX on a GB10
(gpuq gate job 2548, driver 580.196.07, `nvcc -std=c++17 -arch=sm_121a capture.cu`): 117 forms, the 13 operations and
types `add.u32`, `add.s32`, `add.u64`, `min`/`max` of `u32`, `s32`, `u64` and `s64`, `and.b32` and `or.b32`, in 1D,
2D and 3D, with `.trap`, `.clamp` and `.zero`. [probes.inc](probes.inc) holds the forms, the starting cells and the
probes: two inside, with operands that tell signed from unsigned and wrap an add, and one past each end of each axis.
The array is seeded before and copied back after every probe; each Trap probe outside runs alone and ends with error
700. [gb10_results.txt](gb10_results.txt) has all 585 records.

On the GB10, an add wraps, min and max compare as the type says, Zero drops a reduction outside, Clamp reduces the
edge element, and Trap faults. `check.py` checks each record against that before it compares the emulator.

Each of the 13 tests, `surface_reduce_add_u32_installed` to `surface_reduce_or_b32_installed`, replays one operation
and type from a relocated installed package: every in-range and Zero and Clamp record element for element, every
Trap outside as a stop with `surface boundary trap`, and a one-bit change of every element of every answer rejected.
