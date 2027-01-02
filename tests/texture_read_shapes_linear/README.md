# Texture objects: read shapes linear

[memory.cu](memory.cu) makes texture objects over the same resources and 23 read functions with normalized coordinates, linear filtering, wrap and normalized floats, through [../texture/memory_cases.cuh](../texture/memory_cases.cuh): 100 cases. A line has what `cudaCreateTextureObject`
answers and, when it makes the object, the first word of uint4 reads at 40 places one after the other, and the digest of all four words. The texels are bytes (i * 37 + 11) mod 256 of a
buffer of the device, so each word names the texel it came from.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a memory.cu`), the same in two runs. What it shows: The same families as texture_read_shapes, with the blends of linear filtering and wrap across the edge where the read takes the resource. Main stopped at the first such read. Linear memory and tex1Dfetch are here for every resource and give zeros where they do not fit. A GB10 gives zeros for the other reads of another number of dimensions too (`tex3D` of a plane, a cubemap read of a volume, ...); those are left out, since the emulator still stops at them as tests/ptx_texture asks (EMU-TEXTURE-READ-SHAPES-ZEROS-01).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 100 |
|---|---|
| Every place one further (`replay move`) | 70 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | it stops at the first case it cannot read (all lines) |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
