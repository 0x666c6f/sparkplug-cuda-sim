# FP32 to CUDA's FP8, FP6, FP4, E8M0 and UE5M3, every input word

`allinputs.cu` is unchanged CUDA source. It converts every 32-bit word `w` as `float`, in every mode the headers expose, as 64 results:
- `__nv_cvt_float_to_fp8` to E4M3 and E5M2, with `__NV_NOSAT` and `__NV_SATFINITE` (4);
- `__nv_cvt_float_to_fp6` to E2M3 and E3M2, and `__nv_cvt_float_to_fp4` to E2M1, each with `cudaRoundNearest`, `cudaRoundZero`, `cudaRoundPosInf` and `cudaRoundMinInf` (12);
- `__nv_cvt_float_to_e8m0` and `__nv_cvt_float_to_ue5m3`, each with both saturations and the four roundings (16);
- the same 32 from the float2 forms (`__nv_cvt_float2_to_fp8x2` and the others) of `(w, R(w))`, where `R` is an odd affine permutation of the 32-bit words; their result is the whole storage word of both lanes.

A row is the high 16 bits of `w`. Each row is hashed as it is computed (on the GB10 by the thread that computes it) over the 65,536 low halves, each result stored as a 16-bit word, so NaN codes and signed zeros count bit for bit. Only one SHA-256 per result and row is kept, never a matrix of all results.

On a GB10 (nvcc 13.5, `-arch=sm_121`, through `gb10-probe`: gpuq gate jobs 3168 and 3169, the same bytes in both runs) these are the row digests. `gb10.txt` holds, for each of the 64 results, the SHA-256 of its row digests over the CTest rows, the opt-in subset, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `small_float_from32_allinputs` | 110 rows equal GB10 for all 64 results: ±0, ±infinity and NaN payloads, the smallest and largest FP32 subnormal rows and 16 between, the rows at each format's largest finite value, its overflow and its smallest subnormal, both signs of the fp8 edges, E8M0's lowest and highest scales, ±1.0, and 44 seeded rows. Four controls are refused in exactly the results they change, on the control rows: one bit changed in every result (`FAULT_FLIP`, 64), every `__NV_SATFINITE` asked as `__NV_NOSAT` (`FAULT_SAT`, 20), `cudaRoundZero` and `cudaRoundPosInf` exchanged (`FAULT_ROUND`, 28), and the lanes of the float2 forms exchanged (`FAULT_LANES`, 32) |
| `small_float_from32_allinputs_installed` | the control rows and the four controls, with the headers of the build's package, installed and then moved |

The claim over every input rests on the opt-in runs, not on CI; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/small_float_from32_allinputs/check.py subset g++   # every row whose FP32 exponent field is all zeros or all ones, 0x3F80, 256 seeded rows
    python3 -IB tests/small_float_from32_allinputs/check.py full g++     # all 4,294,967,296 words of each of the 64 results
