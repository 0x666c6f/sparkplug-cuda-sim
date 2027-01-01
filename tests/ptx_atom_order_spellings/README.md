# The other spellings of ordered and scoped atom and red

PTX ISA 9.5 Section 9.7.12 lets `atom` and `red` drop the scope (it is then `.gpu`) or the `.sem` (it is then `.relaxed`), and take `.cluster`
scope. ptxas 13.5 accepts all of them for sm_121a. tools/inline_ptx.py lowered the integer scalar forms of global, shared and shared::cta
memory only with both a `.sem` and a scope of cta, gpu or sys (`ATOM_ORDER`, 1,170 forms), and the plain form with neither.
`ATOM_ORDER_SPELLINGS` adds the other 1,284: atom 23 operations and types x 12 spellings x 3 spaces = 828, red 19 x 8 x 3 = 456. Each is
lowered as the form it names: `.cluster` as `.gpu`, because the emulator orders every scope alike as one device, which a cluster is in.

The ordered-atomic polling implementation from #1393 in `emu/ptx_atom_order.h` gives the other warps their turn (`emu::polled`) when an ordered atom leaves its word as it was: add or xor with 0, an and/or
that changes no bit, exch, min, max, inc or dec with the same value, and a cas that fails or writes what was there. This is the rule of
`emu::nv_atomics` and of the scalar atoms. Before, a loop that waited on one of these forms never let the warp that sets the word run.

[forms.py](forms.py) makes one case for each spelling, as one block of 32 lanes. Each lane works on a word of its own, global or in shared memory;
32-bit words carry a guard in their upper half. The values include 0, all ones, the sign bit, 0x7FFFFFFF, 0x80000000 and 1, and every fourth
lane's operand equals its word, so that cas compares equal and inc and dec meet their bound. A lane records its old value (the guard for a red)
and the word after. `handoff` passes a payload and a flag from warp 1 to warp 0 through the spellings, in global memory and in shared memory,
and warp 0 waits in a loop with no `__nanosleep`.

**GB10:** CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2794, three equal runs (657,408 bytes, sha256 a510d0bd; handoff
4e950852). [gb10.txt](gb10.txt) has the SHA-256 of each spelling's 32 lanes and of the handoff. `check.py` also works them out by the rule of
Section 9.7.12, and the GB10 is that rule.

| Test | What |
|---|---|
| `inline_ptx_atom_order_spellings` | the 1,284 spellings in 3 orders of warps and blocks: the bytes of the GB10 |
| `inline_ptx_atom_order_spellings_handoff` | the handoff ends with the GB10's bytes in the same orders |
| `inline_ptx_atom_order_spellings_faults` | four faults, each caught: no spellings in the translator (the program and every spelling refused); signed min and max taken as unsigned in the new spellings (exactly their 240 cases miss); ordered atom add giving the new value (exactly the 108 atom add spellings miss); ordered atoms without a turn (the handoff never ends, stopped by 5 s of processor time) |

A synthetic CPU test: it holds values, widths, the order of the handoff and that the waits end, and claims nothing about a device's memory order or
timing beyond that.
