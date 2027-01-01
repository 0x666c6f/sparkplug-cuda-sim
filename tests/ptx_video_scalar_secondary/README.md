# Scalar video instructions with a secondary operation (`sm_121a`)

PTX ISA 9.5 Section 9.7.17: `vadd`, `vsub`, `vabsdiff`, `vmin` and `vmax` `d, a, b, c` with a secondary operation `.add`, `.min` or `.max`, on every `.u32`/`.s32` type triple, with and without `.sat`: 240 spellings that `ptxas sm_121a` accepts and `tools/inline_ptx.py` refused before this change. 178 of them are lowered here; the other 62 stay refused.

## The rule for the 178 forms

GB10 gives the PTX ISA rule, on every row:

1. `a` and `b` are read as 32-bit words by their own types and combined exactly (`vabsdiff` the absolute difference, `vmin`/`vmax` the smaller and the larger);
2. `.sat` clamps that result to the destination type;
3. `c` is read by the destination type, and the secondary operation adds it or takes the smaller or the larger exactly;
4. the low 32 bits are kept (the secondary operation is not saturated).

## The 62 refused forms

For the forms in `refused.json` (mostly unsigned destinations with `.min` or `.max`, and some `.sat.add` with mixed types), GB10 job 3183 gives other words than this rule on some rows, and no single alternative rule (intermediate cut to 32 bits or not, read signed or unsigned, `c` signed or unsigned, `.sat` before or after the secondary operation) explains all 62. They come from how ptxas 13.5 lowers these spellings, not from PTX ISA, so the emulator keeps refusing them (fail closed) and they are not counted as coverage. The translator lists them in `VIDEO_SECONDARY_REFUSED`; the test checks that this list equals `refused.json` and that each of the 62 is refused.

## Evidence

- GB10 jobs 3183 and 3187: all 240 forms on the same 16,384 rows, two fresh processes, byte-identical; the rule above holds on every row of the 178 forms.
- GB10 jobs 3229 and 3230 (this source, 178 forms, gb10-probe gate jobs): two fresh processes, byte-identical, equal to the digest in `gb10.json` and to the same words of jobs 3183 and 3187.

Inputs: 16,384 rows of `a, b, c`; rows below 8,192 take every pair of 64 boundary words for `a` and `b`, rows below 4,096 also a boundary `c`; the rest are seeded random words.

## Checks

`check.py` regenerates `video_scalar_secondary.cu` and checks its SHA-256 against the GB10 source, then:

1. translates it with `--strict` (178 lowered, none refused), runs it on the emulator and matches the GB10 digest;
2. matches the words against `oracle.py` (the rule above);
3. checks that three wrong rules differ on the exact number of words: `b` read unsigned (442,134), `c` read signed (278,332), `.sat` after the secondary operation (297,655);
4. replaces ten forms in turn by a wrong sibling and checks that exactly the number of words in `gb10.json` changes, each count from the oracle;
5. checks that `vadd.u16.u16.u16.add` (rejected by ptxas) and all 62 forms of `refused.json` are refused.

## Reproducing the GB10 digest

```sh
python3 generate.py video_scalar_secondary.cu template.cu
gb10-probe --owner OWNER --nvcc-flag --fmad=false video_scalar_secondary.cu -- out.bin   # a gpuq gate job
sha256sum out.bin
```
