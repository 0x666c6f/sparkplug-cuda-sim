# PTX tld4 of cubemaps

[tld4.cu](tld4.cu) reads cubemaps (`.cube`, 4 x 4 texels a face) in directions that sweep each face from -1 to 1 by 1/8, corners and edges too with `tld4.r`, `.g`, `.b` and `.a` (`.v4.u32.f32`) as inline PTX, through [../texture/tld4_cases.cuh](../texture/tld4_cases.cuh): six formats (unsigned 8-bit x4, FP32, signed 16-bit x2, unsigned 32-bit x4, FP16, signed 8-bit x2), each in six modes: element and normalized floats, point and linear filtering, with and without `seamlessCubemap`. 36 lines, each with the digest of 2,048 reads for each component and the words of three of the red ones.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a tld4.cu`), the same in two runs. What it shows: `tld4` of a cubemap gives the four texels of the filter on the face. Without `seamlessCubemap` they stay on the face, as clamp; with it they go over the edge to the next face, also with point filtering. At a corner of the cube one of the four is on no face: a GB10 gives for it the blend of the other three, 85/256 of each beside it and 86/256 of the one across, in the arithmetic of a filter. An emulator that read that texel as the filter does (with weight 0) got 18 of the 36 lines wrong.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)), where each tld4 is a call of `emu::read_texture`, and asks for every line of the GB10, bit for bit. Main has no tld4 of cubemaps. Faults that must be noticed:

| Fault | Lines that change, of 36 |
|---|---|
| Every place one further (`replay move`) | 36 |
| The next component (`replay component`: g for r, and so on) | 36 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
