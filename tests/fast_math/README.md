# FP32 functions

`fast_math.h` (`fast`), `device_math.h` with one operand (`accurate`), with several operands or results (`several`) and its Bessel functions (`bessel-13.0`, `bessel-13.5`), its `expm1f` and `erff` of CUDA 13.5 (`accurate-13.5`), and `approx_unit.h` under all of them, against the
answers of a GB10, by CUDA's own functions. `golden.txt` has two digests for each function, both with subnormals kept (`keep`, nvcc's default) and with `-ftz=true` (`ftz`):

| Digest | Inputs | Checked by |
|---|---|---|
| sample | 2^20: the 9 words around each power of two, then every 4,097th word. For `__powf` 64 edges against each other, then random pairs. For `several` the first of those below | CTest, `fast_math_keep`, `accurate_math_keep`, `several_math_keep` and the same with `_ftz`, `bessel-13.0_math_keep` and so on |
| all | all 2^32 words. For `__powf` the 2^32 pairs of 65,536 words each, one for every upper half. For `several` 2^32 sets of operands: random words, edges, near each other, near 1, whole numbers, up to 24 exponents apart | `--every`, below |

CTest also compares 0, -0, 1, -1 and the infinities with values that follow from the definitions, and requires that the C library's `sinf`, `expf` and the others,
put in their place, miss every digest. Left out of that are those with one right answer, such as `sqrtf` and `floorf`.
`edges.txt` has 136 more inputs of 23 functions, with a GB10's answers in both modes: the nearest ones on each side of a comparison with a constant for which another place of that constant gives another answer,
and more of `tgammaf` around 1.5 and of `erfcf` where its results become subnormal and 0. The sample alone passes with `tgammaf` going over to its other method 2,048 words too early or too late, and -1.5 then gives -1.18 for 2.36.
The answers are 13.0's: the build sets `CUDA_EMU_MATH_TOOLKIT=13000`. Those of 13.5 are the same but for one input of `expm1f` and two of `erff`.
For `fmaxf` and `fminf` the program checks pairs with signaling NaNs and with both zeros by name.
The Bessel functions have a file of digests for each toolkit, `bessel-13.0.txt` and `bessel-13.5.txt`, made by its own `nvcc`.
`bessel-edges.txt` has 71 inputs by name, on both sides of the constants at which they go over to another method, with a GB10's answers for 13.0 in both modes and then for 13.5.
The first that the sample does not cover is that of `y0f` at 3EE4C176 (0.4468): its nearest inputs are 873 words below and 3,224 above.
`accurate-13.5.txt` has `expm1f` and `erff` of CUDA 13.5. Its test asks the two names, which are 13.5's by default, and also requires that `expm1<13000>` and `erf<13000>` give the digests of 13.0, and that those miss.
It has 24 inputs of `erff` by name, at the ends of the two ranges in which the toolkits take another polynomial or saturate.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target fast_math_keep fast_math_ftz accurate_math_keep accurate_math_ftz several_math_keep several_math_ftz
ctest --test-dir build -R '^(fast|accurate|several)_math_' --output-on-failure --no-tests=error
python3 -IB tests/fast_math/check.py build/fast_math_keep fast keep --every
python3 -IB tests/fast_math/check.py build/accurate_math_keep accurate keep --every
```

The last two take minutes, and for `accurate` and `several` more than ten, on 20 cores. With a CUDA toolkit and a GB10, the same program asks the GPU. Nothing of the emulator is in it:

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -DWITH_DEVICE tests/fast_math/device.cu tests/fast_math/check.cpp -o gpu
python3 -IB tests/fast_math/check.py ./gpu fast keep --freeze 6
```

For the lines of `ftz`, add `-ftz=true` to the first command and write `ftz` in the second. For those of `accurate` and `several`, add `-DACCURATE` or `-DSEVERAL` and write that
name for `fast`. For the Bessel functions add `-DBESSEL`, take the `nvcc` of the toolkit, and write `bessel-13.0` or `bessel-13.5`. For `accurate-13.5` add `-DACCURATE_13_5`
and take that of 13.5. That of 13.0 gives the lines of `golden.txt`.

## Where the coefficients come from

The sequences and constants of the accurate functions are those in the PTX that nvcc of CUDA 13.0 (V13.0.88) makes of a call.

The unit's answers over one period of each function were fitted, segment by segment, with a parabola in integers. With the plain square, 1 to 4 answers in 100 miss
by one place. With the square whose low columns are left out, integers exist that give all of them, and least squares finds them. Then every input was compared on the GPU.

The digests are of one GPU and one toolkit, CUDA 13.0 (V13.0.88), and say nothing about speed.

## Other toolkits

The answers of the accurate functions belong to a toolkit, since its library has the sequences. The same comparison on the GPU with CUDA 13.5 (V13.5.79), over the
same inputs, gave the answers of 13.0 for all of `fast` and for all others but two:

| Function | Inputs of 2^32 with another answer in 13.5 |
|---|---:|
| `expm1f` | 22,758,778 |
| `erff` | 353,987,744, and 352,939,182 with `-ftz=true` |

The names of the emulator have these two as 13.5 does, like its `CUDART_VERSION` of 13050, and as 13.0 does in a build with `CUDA_EMU_MATH_TOOLKIT=13000`. Both are there as `expm1<13000>(x)`, `expm1<13050>(x)` and so on of `emu::device_math::Device<false>`, `true` for `-ftz=true`.
The answers of the two `expm1f` are 1 place apart for 22,634,790 inputs and 2 for 123,988, all between 2^-24 and 88.72. Zeros, subnormals, infinities, NaNs and the first
input that gives infinity are the same. The two `erff` are never more than 1 place apart. 13.0 gives 1 from 407A807F (3.9141) on and 13.5 from 407AA81C (3.9165) on. Zeros, infinities and
NaNs are the same, and subnormals differ only where they are kept. Versions between the two were not compared.

Of the Bessel functions it has both, `j0<13000>` and `j0<13050>` in `emu::device_math::Device`, each with the digests of its own toolkit. `j0f` and the other names
are 13.5's, or 13.0's with `CUDA_EMU_MATH_TOOLKIT=13000`, which `bessel-13.0` sets. `j1f` and `y1f` have the same answers in both. The others differ:

| Function | Inputs of 2^32 with another answer in 13.5 | What 13.5 does |
|---|---:|---|
| `j0f` | 1,880,350,670 | returns 1 up to 2^-11.5, where 13.0 gives 1.0000001 for many inputs, 0 among them |
| `y0f` | 940,175,334, and 931,786,727 with `-ftz=true` | has that `j0f` inside |
| `cyl_bessel_i0f` | 2,815,206 | has the `expm1f` of 13.5 inside, from 9 on |
| `cyl_bessel_i1f` | 2,905,464 | the same, from 8.085 on |

## Opt-in full-domain CUDA 13.5 sinf replay

Configure a Release build with testing enabled, then run
`cmake --build BUILD --target sinf_full_replay`. This target verifies all
2^32 raw input words in each of keep and FTZ. It resumes verified chunks
under `BUILD/sinf-full-replay/Release` when the emitter and reference
hashes match, and saves the first mismatching chunk there.

`sinf-full.json` records the CUDA 13.5 GB10 reference and the frozen tree
that passed the Release emulator replay. Both modes use 16 contiguous
input ranges and 256 ordered chunk digests. The replay checks a one-bit
output mutation for the first chunk in each mode.

For a bounded run, configure with `-DCUDA_EMULATOR_SINF_REPLAY_PART=0`
and build the same target. Parts 0 through 15 each select 16 chunks
per mode. Part 0 also exercises both one-bit controls. An empty
setting selects the full domain.
