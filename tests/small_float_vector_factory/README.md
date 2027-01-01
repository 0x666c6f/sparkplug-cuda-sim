# Default `cuda_fp8.h` Visibility of `make_double4_32a`

Verifies that unchanged CUDA source (`probe.cu`, including only `<cuda_fp8.h>`)
compiles and matches all 256 packed `__nv_fp8x4_e4m3(make_double4_32a(...))`
words (1,024 bytes) captured on GB10 (`sm_121a`, `nvcc -std=c++17 -arch=sm_121a`,
SHA-256 `761896bc45c00d91847fc0311328d60ede0f2fef82ce73255732889d573b8b47`):

- Relocated `find_package(cuda_emulator CONFIG REQUIRED)` consumer in default
  mode (no `CUDA_EMU_ENABLE_VECTORS`) and opt-in `-DCUDA_EMU_ENABLE_VECTORS`
  mode, with zero source-tree header leaks.
- Preserved default vector layouts (`alignof(uint2) == 4`, `alignof(float2) == 4`,
  `alignof(double4_32a) == 32`) and opt-in vector layouts (`alignof(uint2) == 8`,
  `alignof(float2) == 8`, `alignof(double4_32a) == 32`), plus companion
  `make_double2`, `make_double4`, `make_double4_16a`, and `make_double4_32a`.
- Preserved include-order semantics (`<vector_functions.h>` before `<cuda_fp8.h>`
  succeeds; `<cuda_fp8.h>` before `<vector_types.h>` or `<vector_functions.h>` in
  default mode fails closed with the ABI guard error).
- Deliberately wrong control: swapping the upper two lane bytes in the captured
  stream is rejected by the byte-for-byte comparator.
