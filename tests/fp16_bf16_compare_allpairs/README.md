# The comparisons of `__half` and `__nv_bfloat16` over all ordered pairs

`allpairs.cu` is unchanged CUDA source. For one type and each first word `a` it computes, for every `b` of 0 .. 65535, the 72 comparison results of that type:
- the 12 scalar comparisons `__heq`, `__hne`, `__hlt`, `__hle`, `__hgt`, `__hge` and the unordered `__hequ`, `__hneu`, `__hltu`, `__hleu`, `__hgtu`, `__hgeu`;
- both lanes of the 12 `x2` comparisons `__heq2` .. `__hgeu2`;
- the 12 `bool` forms `__hbeq2` .. `__hbgeu2`;
- both 16-bit lanes of the 12 masks `__heq2_mask` .. `__hgeu2_mask`.

The `x2` forms get `(a, b)` in their low lane and `(P(a), Q(b))` in their high lane, two odd affine permutations modulo 65,536, so each lane sees every ordered pair once: NaN and signed-zero pairs included, compared as words. Each row is hashed as it is computed (on the GB10 by the thread that computes it), so only one SHA-256 per result and first word is kept, never a matrix of all results. `__hmax_nan` and `__hmin_nan` are in [fp16_bf16_arith_allpairs](../fp16_bf16_arith_allpairs/README.md).

On a GB10 (nvcc 13.5, `-arch=sm_121`, through `gb10-probe`: gpuq gate jobs 3078 and 3080 for `__half`, 3081 and 3084 for `__nv_bfloat16`, the same bytes in both runs of a type) these are the row digests. `gb10.txt` holds, for each of the 144 results, the SHA-256 of its row digests over the CTest rows, the opt-in subset, the control rows and all 65,536 rows.

| Test | Holds |
| --- | --- |
| `fp16_bf16_compare_allpairs` | 108 rows per type equal GB10 for all 144 results: ±0, ±infinity, the smallest and largest subnormal and 32 between, 4 NaN payloads (quiet and signalling, both signs), `0x3C00`, the largest finite word, and 64 seeded rows. Four controls are refused in exactly the results they change, on the control rows: one bit changed in every result (`FAULT_FLIP`), the unordered comparisons with the ordered rule (`FAULT_ORDERED`), `__heq` as equality of the words, so that -0 and +0 differ (`FAULT_SIGNEDZERO`), and mask lanes of 1 instead of 0xFFFF (`FAULT_MASK`) |
| `fp16_bf16_compare_allpairs_installed` | the control rows and the four controls, with the headers of the build's package, installed and then moved |

The claim over all pairs rests on the opt-in runs, not on CI; `evidence.json` records their command, time and exit code next to each result's capture digest and its refused controls:

    python3 -IB tests/fp16_bf16_compare_allpairs/check.py subset g++   # 4,342 rows of __half and 765 of __nv_bfloat16: every zero, subnormal, infinity and NaN first word, 0x3C00, 256 seeded rows
    python3 -IB tests/fp16_bf16_compare_allpairs/check.py full g++     # all 4,294,967,296 pairs of each of the 144 results
