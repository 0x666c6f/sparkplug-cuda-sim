# FP64 negative fractions to uint64 in all four rounding modes

Twelve FP64 inputs cover negative zero, values on both sides of -0.5 and
-1.0, the ties -1.5 and -2.5, the values around -2^63, and a +0.5
control. `words.tsv` holds the input, the four unsigned results
(rd, ru, rn, rz) and the four signed `__double2ll_*` results.

Every negative input clamps to zero in every mode. Ten rows match the
retained GB10 rounding columns exactly (`gb10-rounding`). `bfe0000000000001`
and `c3e0000000000001` were captured directly on GB10 (gpuq gate job 2257,
`nvcc -arch=sm_121a -O2`, raw SHA-256 `69381d9c31f4ce1104ad68cd19743823aaabbd968fa381b78605b8d1c5ed2c9a`) and match the
exact-fraction reference in all eight words (`gb10-2257`).

The installed replay checks all 48 unsigned words, then substitutes the
signed conversion. That substitution must change 10 round-down, 6 round-up,
8 nearest-even and 6 toward-zero results.
