# Cache operators on generic addresses

`ld.{ca,cg,cs,lu,cv}` and `st.{wb,cg,cs,wt}` without a state space take a generic address (PTX ISA 9.5 Sections
9.7.9.8 and 9.7.9.10), which may be in global, shared or local memory. A GB10 reads and writes all three, and the
operator changes where it keeps the line, not the bytes. The translator had these 261 spellings since #248, but
lowered them as global accesses, so they stopped at a shared address. They now lower as their plain generic twins.

`run.cu` includes the generated `generic.cu` and runs each spelling at a generic address in each space. Global,
shared and local memory hold the input XOR 0x00, 0x5a and 0xc3. So an access that reached another space would give
another record, and the check requires the three records of every spelling to differ. `oracle.py` derives every
byte from the PTX rules alone. Registers rotate as in `tests/ptx_cop_types`.

- `inline_ptx_generic_cache_operators` checks:
  - the translator's table against `forms.py`;
  - 4 operand shapes refused by name;
  - 783 records (261 spellings in 3 spaces) against the GB10 and the model;
  - the old global lowering, which must stop at the first shared address;
  - a misaligned shared address, which stops by name (a GB10 gives 716).
- `inline_ptx_generic_cache_operators_installed` builds the same source from a relocated install and checks the
  records.

GB10 (NVIDIA GB10, sm_121a, CUDA 13.5): gpuq gate 3307, the rows twice with identical bytes. Digests are in
`gb10.json`.
