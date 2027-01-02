# Cubemap Clamp-mode negative-face writes

Standalone installed-consumer fixture (`surface_cubemap_clamp_face_low_write_installed`) for `surfCubemapwrite` with `cudaBoundaryModeClamp` below the first face on a
`cudaSurfaceTypeCubemap` surface of six 3 x 3 `uint32_t` faces. `probe.cuh` holds the unchanged CUDA kernels;
`capture.cu` runs them on a GB10 and `consumer/consumer.cpp` runs the same kernels on the installed emulator.
The emulator must match `gb10_results.txt` (gpuq gate job 2418, `nvcc -std=c++17 -arch=sm_121a capture.cu`,
CUDA 13.5) bit for bit.

## What Is Verified

1. **Probes:** the legal edge cell (X = 4 B, Y = 1, face 0) and the out-of-range coordinates (X = 4 B, Y = 1, face -1), (X = 4 B, Y = 1, face -2), (X = 4 B, Y = 1, face -32768). Each write lands in the edge cell. GB10 wraps the face index to 16 bits before applying the boundary mode, so these negative faces are out of range above the last face and Clamp selects the last face.
2. **CUDA contract:** `check.py` first checks the GB10 capture against CUDA's documented `cudaBoundaryModeClamp` behaviour,
   then compares every emulator field with it.
3. **Controls:** The Zero substitution matches GB10 and is rejected by the Clamp expectation. A one-bit change in each compared result must fail the comparison. `corrupt_guard` flips one prefix guard byte and must exit with code 4.

## Replay

```sh
ctest --test-dir <build-dir> -R '^surface_cubemap_clamp_face_low_write_installed$' --output-on-failure
```

To recapture, run `capture <case>` for each case in `gb10_results.txt` on a GB10 through `gpuq run --class gate`.
