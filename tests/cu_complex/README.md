# Complex numbers

[cuComplex.h](../../emu/include/cuComplex.h) against a GB10. nvcc compiles the functions of CUDA's header with fused products and sums, and `ptxas` chooses which of two products it fuses in a difference. Both products were tried: a GB10 has `fma(a, c, -(b * d))` for `a * c - b * d`.

| Part of `check.py` | What it holds |
|---|---|
| `replay` | [functions.cu](functions.cu): 23 functions as nvcc compiles them by default, and with `-fmad=false` 25 kernels, two of which are functions of functions. 65,536 sets of operands each, against the 48 digests of [gb10.txt](gb10.txt), 50,331,648 bytes |
| `faults` | Four changes of `cuComplex.h`, one at a time. Each shows in the functions named with it |

The operands are zeros, infinities, NaNs and the ends of the format in pairs, numbers of about the same size, and others of 40 powers of two. One more draw of 2²⁰ sets for each kernel, compared word by word, had no difference.

One GB10 (`sm_121a`, CUDA 13.5) gave the digests on 30 December 2026, twice the same. From this folder:

```sh
nvcc -O3 -std=c++17 -arch=sm_121a functions.cu -o fused && ./fused all 1 16 a
nvcc -O3 -std=c++17 -arch=sm_121a -fmad=false -DCUDA_EMU_NO_FMAD functions.cu -o apart && ./apart all 1 16 b
python3 -IB check.py digests a b      # the lines of gb10.txt
```
