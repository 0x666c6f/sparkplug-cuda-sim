# Texture objects: pitch edges

[memory.cu](memory.cu) makes texture objects over pitched memory with the pitches 0, 1, 16, 31, 32, 33, 48, 96 and 128, widths of 0, 1, 8 and 33 and heights of 0, 1 and 4 texels, with one and four channels of bytes, and reads them with `tex2D`. It also reads with `tex1Dfetch`, `tex1D`, `tex2DLod` and `tex2Dgather` at pitches 0 and 32, and tries the limits with a pitch of 0 and at 2,097,120 bytes, through [../texture/memory_cases.cuh](../texture/memory_cases.cuh): 240 cases. A line has what `cudaCreateTextureObject` answers and, when it makes the object, the first word of uint4 reads at 40 places one after the other, and the digest of all four words. The texels are bytes (i * 37 + 11) mod 256 of a buffer of the device, so each word names the texel it came from.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a memory.cu`), the same in two runs. What it shows:

- **A pitch of 0 is taken**, and every row is the first one: a read at row 1 gives the texels of row 0.
- Pitches of 1, 16, 31, 33 and 48 are refused with `cudaErrorInvalidValue`; multiples of 32 are taken.
- The limits are those of other pitches: a width over 131,072, a height over 65,000 or a pitch over 2,097,120 is refused.
- `tex1Dfetch` of pitched memory reads 0.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Faults that must be noticed:

| Fault | Lines that change, of 240 |
|---|---|
| Every place one further (`replay move`) | 85 |
| A pitch of 0 refused, as the emulator did before (`replay refused`) | 34 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
