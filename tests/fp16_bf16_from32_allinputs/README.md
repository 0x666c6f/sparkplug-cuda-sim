# FP32 and 32-bit integers to `__half` and `__nv_bfloat16`, every input word

`allpairs.cu` is unchanged CUDA source. For one type it converts every 32-bit word `w` to that type, as 19 results:
- from `float`: `__float2half` and `__float2half_rn`, `_rz`, `_ru`, `_rd`;
- both lanes of `__float2half2_rn(w)`, `__floats2half2_rn(w, R(w))` and `__float22half2_rn({w, R(w)})`, where `R` is an odd affine permutation of the 32-bit words;
- from `int` and `unsigned`: `__int2half_rn`, `_rz`, `_ru`, `_rd` and `__uint2half_rn`, `_rz`, `_ru`, `_rd`;
- the same names of `__nv_bfloat16` for that type.

A row is the high 16 bits of `w`. Each row is hashed as it is computed (on the GB10 by the thread that computes it) over the 65,536 low halves, as 16-bit words, so NaN payloads and signed zeros count bit for bit. Only one SHA-256 per result and row is kept, never a matrix of all results.

On a GB10 (nvcc 13.5, `-arch=sm_121`, through `gb10-probe`: gpuq gate jobs 3128 and 3134 for `__half`, 3136 and 3140 for `__nv_bfloat16`, the same bytes in both runs of a type) these are the row digests. `gb10.txt` holds, for each of the 38 results, the SHA-256 of its row digests over the CTest rows, the opt-in subset, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `fp16_bf16_from32_allinputs` | about 115 rows per type equal GB10 for all 38 results: ±0, ±infinity and NaN payloads, the smallest and largest FP32 subnormal rows and 32 between, the rows at the type's overflow, subnormal and normal edges, at 2^23 and 2^31, at the integers' edges, `0x3C00`, and 64 seeded rows. Four controls are refused in exactly the results they change, on the control rows: one bit changed in every result (`FAULT_FLIP`), `__float2half_rn` rounded toward zero (`FAULT_RZ`), `ru` and `rd` exchanged from `float` and from the integers (`FAULT_DIRECTION`), and the lanes of the x2 forms exchanged (`FAULT_LANES`) |
| `fp16_bf16_from32_allinputs_installed` | the control rows and the four controls, with the headers of the build's package, installed and then moved |

The claim over every input rests on the opt-in runs, not on CI; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/fp16_bf16_from32_allinputs/check.py subset g++   # every row whose FP32 exponent field is all zeros or all ones, 0x3C00, 256 seeded rows
    python3 -IB tests/fp16_bf16_from32_allinputs/check.py full g++     # all 4,294,967,296 words of each of the 38 results
