# Texture objects: pitch size

[memory.cu](memory.cu) makes texture objects over pitched memory with widths and heights of 0, 1 and more, pitches below the width of a row, up to and past 131,072 by 65,000 texels and a pitch of 2,097,120 bytes, with one and four channels of bytes, through [../texture/memory_cases.cuh](../texture/memory_cases.cuh): 267 cases. A line has what `cudaCreateTextureObject`
answers and, when it makes the object, the first word of uint4 reads at 40 places one after the other, and the digest of all four words. The texels are bytes (i * 37 + 11) mod 256 of a
buffer of the device, so each word names the texel it came from.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a memory.cu`), the same in two runs. What it shows: A pitch below the width of a row (in bytes) is taken, and texels run on into the next rows; a height of 0 is one row; a width of 0 reads every texel that is asked for (the emulator gives it the widest width, 131,072). The limits stay those of a GB10: a width over 131,072, a height over 65,000 or a pitch over 2,097,120 is refused.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 267 |
|---|---|
| Every place one further (`replay move`) | 241 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | 140 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
