# reduce_store_async into a plain pointer

CUDA 13.5 declares `reduce_store_async(const TyGroup&, TyVal* dst, TyInputVal&& val, TyFn&& op)` in
`cooperative_groups/details/reduce.h`: the group reduces, and its thread of rank 0 writes the result with an ordinary
store. The emulator declares it in `cooperative_groups/reduce.h`; this folder holds it to a GB10 over every tile
size, coalesced masks, `float` and `__shared__` destinations, which the 13 sparse pointer replays do not reach.

Spark A GB10 job 2799 (CUDA 13.5.79, driver 580.196.07) compiled `fixture.cu` unchanged for sm_121a and captured the
46,080 bytes of `gb10.bin`, SHA-256 `31b79bec74b988504dfc2e0f2ef2592b37823aa12e7587360ae627c9d958e571`. A second
run in the same job was identical.

- Twelve blocks of 64 threads. Warp 0 of blocks 0 to 5 forms tiles of 1, 2, 4, 8, 16 and 32 threads with
  `tiled_partition<N>`; warp 0 of blocks 6 to 11 forms a coalesced group of the lanes of 0xffffffff, 0x81040102,
  0x40000820, 0x00020000, 0xaaaaaaaa and 0x7ffffffe.
- Each group runs 15 cases, once into global memory and once into `__shared__` memory: `int` and `unsigned` with
  `plus`, `less`, `greater`, `bit_and`, `bit_or` and `bit_xor`, and `float` with `plus`, `less` and `greater`. The
  floats include signed zeros and magnitudes from 2^-15 to just below 2^17, so the order of the additions shows.
- Every lane passes a pointer to its own word, filled with a sentinel. Only the word of the thread of rank 0 of each
  group changes, so the capture also shows which thread stores.
- Warp 1 fills the `__shared__` words and copies them out after the block barrier.

`check.py` holds an independent oracle in Python with CUDA's order: tiles and a full coalesced group combine by an xor
butterfly, `op(own, partner)`, and a partial coalesced group takes the inclusive scan of its last rank,
`op(own, earlier)`. The GB10 capture equals the oracle. The emulator's bytes equal the capture in the ascending,
descending and seeded:17 orders.

Controls, all of which must be refused:

- `early`: warp 1 copies the `__shared__` words before the barrier, so every word keeps its sentinel. The GB10 job
  captured the same bytes (SHA-256 `c7de4a2f6b88a9f3700bfe3b69d9fc8231c92e45a5194bb85bf09c11c2ca9cdb`), and the
  oracle predicts them.
- Injected errors: one flipped bit in a stored word, a store into the word of a lane outside the group, and the words a
  store from rank 1 would give.
- `cg_reduce_store_pointer_installed` installs the package into a relocated prefix, builds this folder against it with
  `find_package`, and replays it. It then changes the installed header so that rank 1 stores; the replay gives the
  oracle's rank-1 words in all three orders and is refused.

Build this folder against an installed cuda-emulator prefix with `CMAKE_PREFIX_PATH`, then run CTest.
