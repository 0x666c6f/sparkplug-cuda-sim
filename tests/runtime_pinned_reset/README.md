# Pinned allocation cleanup and invalid mapping flags

Spark A GB10 gate 3217 compiled `probe.cpp` with CUDA 13.5 for sm_121a and ran
both reset modes twice. The captures were byte-identical. SHA-256 of
`gb10.txt` is `6aa4b86801281eb0e9f5b8b1f7b7441ff2c4fc857f55456b240f16d91e029d9f`.

- With a non-null host address, invalid flags clear the device pointer
  output. A null host address leaves the output untouched, even with bad flags.
- Both explicit resets of the primary context release its pinned allocations,
  including portable runtime allocations and allocations made by the driver.
  The probe queries attributes of the former addresses without accessing them.
- Three negative controls check what happens if bad flags leave the output,
  if all failures clear it, or if reset keeps pinned allocations.
