# cuda::std::lerp against GB10 at nvcc -O0 and -O3

libcu++'s `__lerp` writes `t * b + (1 - t) * a` and `a + t * (b - a)` with plain
operators, and its `__half` and `__nv_bfloat16` overloads take the float one.
nvcc of CUDA 13.0 and 13.5 fuses both for sm_121 at -O0 and at -O3 alike:

    u = -t + 1   m = a * u   r = fma(t, b, m)     a and b not of strictly one sign
    d = -a + b   x = fma(t, d, a)                 else, when t is not 1

g++ fuses them only where its options and the host let it: on an Arm host the
header's own half and bf16 lerp equalled GB10 at -O3 and not at -O0. The
emulator's `emu/include/cuda/std/__cmath/lerp.h` stands in front of libcu++'s
and gives its float and double `__lerp` the GB10's sequence, each step rounded
once in integers, with GB10 NaNs (FP32 makes its one NaN; FP64 passes the NaN of
the operand its instruction takes first, quiet, with its own sign) and, with
`CUDA_EMU_FTZ`, the `-ftz=true` flushes of the steps and comparisons. A
constant expression keeps the source's operators.

`gb10.cu` is the unchanged probe of GB10 gpuq gate job 3072: 32 programs, nvcc
13.0 and 13.5, `-arch=sm_121a`, `-O0` and `-O3`, `-ftz=false` and `-ftz=true`,
of float, double, `__half` and `__nv_bfloat16`. Both optimisation levels and
both toolkits gave the same bytes; `-ftz=true` changed float and bf16 alone.
`rows.py` makes the 64304 to 66912 rows of each type: all pairs of ends from
ordinary values, signed zeros, subnormals, the largest numbers, infinities and
NaNs with payloads and signs, with t inside [0, 1], at 0, -0 and 1, and outside,
then 40000 random rows. `gb10.txt` holds the SHA-256 of the rows and, for each
type, `-ftz` and level, that of the answers and of every chunk of 4096.

`check.py` builds `check.cpp` as Debug (-O0) and Release (-O3), with and without
`CUDA_EMU_FTZ`, and requires the answers of all 16 builds to equal GB10 at both
nvcc levels. `libcudacxx_lerp_gb10_installed` does the same with the headers of
the installed package after it has been moved. Its `__half` overload needs
CCCL 3.5: with CCCL of CUDA 13.0 and the emulator's headers it does not compile.

Controls that have to be refused, in Debug and Release and for each type: the
emulator's header with both fused steps made a product and a sum (no
contraction), and libcu++'s header alone in Debug. Its Release build is only
reported, since what g++ fuses depends on the host. A flipped bit of one answer
is refused too.
