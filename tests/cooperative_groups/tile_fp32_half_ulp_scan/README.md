# Explicit FP32 scan across four lanes

The first tile of a 32-thread block uses `plus<float>` for inclusive
and exclusive scans. Its input bits in rank order are `0x3f800000`,
`0x33800000`, `0x33800000`, and `0xbf800000`. Spark A GB10 gate 4033
captured two identical nominal results and a control that rotates the
input ranks. The probe was built with CUDA 13.5.79 for `sm_121a`.

The test requires byte equality with both nominal records and with the
rotated-rank record in its control run. The latter must change all four
inclusive prefixes and the exclusive prefixes at ranks 1–3. Every
record retains all 64 guards and all 28 inactive rows. These observed
prefixes apply to this input and launch.

The same literal CTest is available at the repository root and in this
standalone consumer with CMAKE_PREFIX_PATH set to an installed emulator.
