# Scalar video minimum, maximum, clamped shifts, multiply-add and compare (`sm_121a`)

The sixth batch of PTX video instructions (PTX ISA 9.5 Section 9.7.17): 12 scalar forms that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change: `vmin` and `vmax` on `.u32.u32.u32` and `.s32.s32.s32` with and without `.sat`, `vshl.u32.u32.u32.clamp`, `vshr.u32.u32.u32.clamp`, `vmad.u32.u32.u32` and `vset.u32.u32.eq`, on whole words (no byte or half selectors, no secondary operation, no `.scale`).

GB10 GPU job 2863 (two fresh processes, byte-identical) gives the PTX ISA rules:

- `vmin`/`vmax`: `a` and `b` read as 32-bit words by the type, the smaller or the larger; `.sat` cannot change it;
- `vshl`/`vshr` with `.clamp`: the shift count is clamped to 32, so a count of 32 or more gives 0;
- `vmad`: the low 32 bits of `a * b + c`;
- `vset.eq`: 1 if `a == b`, else 0.

## Inputs

65,536 rows of `a, b, c`: rows below 4,096 take every pair of 64 boundary 32-bit words; rows 4,096 to 8,191 take shift counts 0 to 63 and boundary addends; rows 8,192 to 12,287 have `b == a`; the other words are seeded random.

## Checks

`check.py` regenerates `video_scalar_minmax.cu`, checks its SHA-256 against the source run on the GB10, then:

1. translates it with `--strict` (all 12 lowered, none refused), runs it on the emulator and matches the GB10 output digest;
2. matches the GB10 words against `oracle.py`, exact rules written from PTX ISA 9.5;
3. checks that three wrong rules differ on the exact number of words: signed words read unsigned (122,860), the shift count taken modulo 32 (121,400), `vmad` without the addend (65,408);
4. replaces each of the 12 forms in turn by a wrong sibling (or, for `vmad`, swaps `b` and `c`) and checks that exactly the number of words in `gb10.json` changes, each count also derived from the oracle;
5. checks that two spellings `ptxas` rejects (`vmin.u16.u16.u16`, `vshl` with an unknown mode) stay refused.

## Reproducing the GB10 digest

```sh
python3 generate.py video_scalar_minmax.cu template.cu
nvcc -std=c++17 -O3 -arch=sm_121a --fmad=false video_scalar_minmax.cu -o video
./video out.bin
sha256sum out.bin
```
