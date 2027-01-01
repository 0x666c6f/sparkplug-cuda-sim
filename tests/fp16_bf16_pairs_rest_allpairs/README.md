# `__hadd` and the x2 `_rn` and `_sat` forms of `__half` and `__nv_bfloat16` over all ordered pairs

The two-operand functions that [fp16_bf16_arith_allpairs](../fp16_bf16_arith_allpairs/README.md) leaves out. `allpairs.cu` is unchanged CUDA source. For one type and each first word `a` it computes, for every `b` of 0 .. 65535, 13 results: `__hadd`, and both lanes of `__hadd2_rn`, `__hsub2_rn`, `__hmul2_rn`, `__hadd2_sat`, `__hsub2_sat` and `__hmul2_sat`.

The x2 forms get `(a, b)` in their low lane and `(P(a), Q(b))` in their high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once. Each row is hashed as it is computed (on the GB10 by the thread that computes it), as 16-bit words, so NaN payloads and signed zeros count bit for bit. Only one SHA-256 per result and first word is kept, never a matrix of all results.

On a GB10 (nvcc 13.5, `-arch=sm_121`, through `gb10-probe`: gpuq gate jobs 3158 and 3159 for `__half`, 3160 and 3162 for `__nv_bfloat16`, the same bytes in both runs of a type) these are the row digests. `gb10.txt` holds, for each of the 26 results, the SHA-256 of its row digests over the CTest rows, the opt-in subset, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `fp16_bf16_pairs_rest_allpairs` | 108 rows per type equal GB10 for all 26 results: ±0, ±infinity, the smallest and largest subnormal and 32 between, 4 NaN payloads (quiet and signalling, both signs), `0x3C00`, the largest finite word, and 64 seeded rows. Four controls are refused in exactly the results they change, on the control rows: one bit changed in every result (`FAULT_FLIP`), the x2 `_sat` forms without their clamp (`FAULT_SAT`), `__hmul2_rn` rounded toward zero (`FAULT_RZ`), and the lanes of the x2 inputs exchanged (`FAULT_LANES`) |
| `fp16_bf16_pairs_rest_allpairs_installed` | the control rows and the four controls, with the headers of the build's package, installed and then moved |

The claim over all pairs rests on the opt-in runs, not on CI; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/fp16_bf16_pairs_rest_allpairs/check.py subset g++   # 4,338 rows of __half and 767 of __nv_bfloat16
    python3 -IB tests/fp16_bf16_pairs_rest_allpairs/check.py full g++     # all 4,294,967,296 pairs of each of the 26 results
