# FP16 and BF16 add, sub, mul and fma on GB10

`generate.py` writes `half_arith.cu` from `template.cu` with the 75 forms in
`forms.json`: `add`, `sub` and `mul` on `.f16` and `.f16x2` (default or `.rn`,
with `.ftz` and `.sat`), on `.bf16` and `.bf16x2`, and `fma.rn` on all four
types (with `.ftz`, `.sat` and `.relu` for FP16, `.relu` for BF16). Each of
262,144 rows has three operands per lane: every word as the first low operand,
a quarter of the rows with edge words of both formats as second and third
operands and a quarter with a near negative of the first as the second. GB10
gate 2369 (CUDA 13.5, `-O3 -arch=sm_121a --fmad=false`) ran it twice in fresh
processes with the same output.

What a GB10 does, as `oracle.py` states it from exact fractions:

- One rounding to nearest even of the exact result; every NaN result is `0x7fff`.
- `.ftz` flushes subnormal inputs to zeros of their sign, rounds the result with the
  full 11-bit significand at its own exponent and then flushes it if it is below the
  first normal. A result just below 2^-14 is therefore zero, not the first normal.
- `.sat` clamps to [+0, 1]: NaN and every negative word, `-0` included, become `+0`.
- `.relu` makes a negative result `+0` and leaves NaN as `0x7fff`.

`fma.rz`, `fma.rm` and `fma.rp` on BF16 (12 spellings with `.relu` and `x2`) are
invalid PTX: PTX ISA 9.5 Section 9.7.4.4 gives half-precision `fma` only `.rn`.
ptxas (CUDA 13.0 and 13.5) rejects the FP16 equivalents but accepts these without a
diagnostic and emits code that is not BF16 arithmetic in the named mode. They stay
refused and outside the coverage count.

`check.py FAMILY` runs one of five literal CTests, `inline_ptx_half_arith_{f16,f16x2,bf16,fma_f16,fma_bf16}`.
Each translates the whole file, requires the GB10 digest in `gb10.json`, checks
its family against the exact rules on 13,507 sampled rows, requires exact counts
for wrong rules (a NaN keeping its payload; `.ftz` without the input flush; `.ftz`
rounding at subnormal precision without the output flush) and two wrong sources,
and checks that two invalid neighbours stay refused.

To repeat the capture on a GB10:

```sh
python3 tests/ptx_half_arith/generate.py half_arith.cu tests/ptx_half_arith/template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false half_arith.cu -o half_arith
gpuq run --class dev --owner "$USER" --name ptx-half-arith -- ./half_arith half_arith.out
sha256sum half_arith.out
```
