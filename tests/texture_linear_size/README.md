# Texture objects: linear size

[memory.cu](memory.cu) makes texture objects over linear memory with sizeInBytes from 0 to past 2^28 texels, also sizes that are not whole texels, with one, two and four channels of bytes, through [../texture/memory_cases.cuh](../texture/memory_cases.cuh): 63 cases. A line has what `cudaCreateTextureObject`
answers and, when it makes the object, the first word of uint4 reads at 40 places one after the other, and the digest of all four words. The texels are bytes (i * 37 + 11) mod 256 of a
buffer of the device, so each word names the texel it came from.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a memory.cu`), the same in two runs. What it shows: A texture over linear memory has floor(sizeInBytes / texel) texels, and more than 2^30 is refused with `cudaErrorInvalidValue` (the largest sizes taken were measured apart: 2^30 texels and a part of one, for texels of 2 and 4 bytes). Less than one texel is one texel, except that a size of 0 with texels of one byte reads every texel that is asked for (the emulator gives it 2^30).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 63 |
|---|---|
| Every place one further (`replay move`) | 60 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 10 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
