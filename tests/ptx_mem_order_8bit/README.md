# Memory-ordered 8-bit ld/st

`tools/inline_ptx.py` lowers `ld.relaxed`, `ld.acquire`, `st.relaxed` and `st.release` of `b8`, `u8` and `s8` at `cta`, `cluster`, `gpu` and
`sys` scope in `global`, `shared` and `shared::cta` memory: 144 forms. The data register may have 16, 32 or 64 bits (or be a `.b8` register of
the asm). A load extends the byte into it: by its sign for `s8`, by zeros for `b8` and `u8`. A store writes the low byte and nothing else. Each
load is a load of `emu/ptx_mem_order.h`, so a loop that waits on it gives the other warps their turn (`emu::polled`).

[forms.py](forms.py) makes 432 cases: each form with a 16-, 32- and 64-bit register. Each is one block of 32 lanes. A lane loads its own byte, or
stores a register whose low byte is its byte below bits that must not be stored, into one of 64 bytes that hold a guard. The bytes include 0x80,
0xFF, 0x7F, 0x00 and 0x01 in every case. `spin` waits, with no `__nanosleep`, for a flag byte that the other warp sets with a release store after
a relaxed payload byte: in global memory at gpu scope (u8 flag in 32 bits, s8 payload in 64), and in shared memory at cta scope (s8 flag and b8
payload in 16 bits).

**GB10:** CUDA 13.5 (V13.5.79), sm_121a, driver 580.196.07, gpuq gate job 2611, two equal runs: ptxas takes all 432 cases. [gb10.txt](gb10.txt)
has the SHA-256 of each case's 32 lanes and of the waits. `check.py` also works them out by the rule above, and the GB10 is that rule.

| Test | What |
|---|---|
| `inline_ptx_mem_order_8bit` | the 432 cases in the orders legacy, descending and interleaved:3 (and three block orders): the bytes of the GB10 |
| `inline_ptx_mem_order_8bit_spin` | the two waits end in those orders with the GB10's bytes |
| `inline_ptx_mem_order_8bit_hinted` | the 1,392 hinted spellings (`.L1::`, `.L2::evict_*`, `.L2::cache_hint`, `.L2::64B/128B/256B`) of the 48 global bases ([hinted.txt](hinted.txt), from the ptxas-accepted set) each lower to the code of their base |
| `inline_ptx_mem_order_8bit_faults` | four faults, each caught: no 8-bit forms (the program and every hinted spelling refused); s8 loads that zero-extend (exactly the 72 s8 load cases miss); stores of the second byte (exactly the 216 store cases miss); ordered loads without a turn (the waits never end, stopped by 5 s of processor time) |

A synthetic CPU test: it holds values, widths and that the waits end, and claims nothing about a device's order or timing.
