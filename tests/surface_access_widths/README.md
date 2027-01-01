# Surface accesses of every width, with and without a cache operator

What a GB10 (`sm_121a`, CUDA 13.5) does with every `suld.b` and `sust.b` spelling that `ptxas` takes: 5 geometries
(1d, 2d, 3d, a1d, a2d), 11 register shapes (`.b8` to `.b64`, `.v2`, `.v4`, up to 16 bytes), 3 modes, plain and with
each cache operator (`.ca`, `.cg`, `.cs`, `.cv` for loads, `.wb`, `.cg`, `.cs`, `.wt` for stores): 1,650 spellings.
Each runs on arrays of 8-bit, 16-bit, 32-bit, 2 x 32-bit and 4 x 32-bit texels, every row 64 bytes, at a place inside,
one after and one before the row, below the last row and after the last layer or slice. A load gives the bytes it read,
a store the FNV-1a 64 of the whole array after it.

What the GB10 does (gate job 2855, two identical runs; job 2847 the same for 16-byte texels):
- An access of 1 to 16 bytes moves the bytes at byte x of the row, narrower or wider than a texel. The bounds are the
  bytes of the row; Clamp takes the last whole access of it (x = row - size) or byte 0, Zero reads zeros and drops a
  store, Trap faults (700).
- A cache operator never changes a byte.
- 16 bytes on 1-byte texels fault (716 on 2d, 3d and a2d; 700 in `.trap` on 1d and a1d) or read zeros and store nothing.
  The emulator stops there ("surface access of 16 bytes on 1-byte texels"), and also on rows that are no whole number of
  accesses and on offsets that are not a multiple of the access, which were not measured.

`emu::surface::transfer` is held to it through a relocated install ([consumer](consumer/consumer.cpp)), the way
`tools/inline_ptx.py` lowers a `suld.b` or `sust.b`: one transfer of the bytes of all its registers.

| Test | What it holds |
|---|---|
| `surface_access_widths_loads_installed` | 4,559 loads of the 825 `suld.b` spellings equal the GB10 bytes |
| `surface_access_widths_stores_installed` | 4,559 stores of the 825 `sust.b` spellings give the GB10 array |
| `surface_access_widths_faults_installed` | 60 forms of 16 bytes on 1-byte texels and 50 `.trap` places outside the row stop |

Controls in [check.py](check.py): one changed nibble, an engine that clamps to the last texel instead of the last
access, and one that still refuses accesses narrower than a texel are each detected. check.py also checks that
`forms.inc` is what [gen.py](gen.py) writes. To capture again on a GB10:

```sh
python3 -IB tests/surface_access_widths/gen.py out && cp tests/surface_access_widths/places.h out/
nvcc -std=c++17 -gencode arch=compute_121a,code=sm_121a out/capture.cu -o out/capture
for e in 1 2 4 8 16; do out/capture $e; done   # then out/capture E FORM for each wider form, out/capture trap FORM
```
