# PTX tld4 of layers of planes

[tld4.cu](tld4.cu) reads layers of planes (`.a2d`, 5 x 3 texels, 4 layers) at places from 2 texels outside each edge and at layers -2 to 5 with `tld4.r`, `.g`, `.b` and `.a` (`.v4.u32.f32`) as inline PTX, through [../texture/tld4_cases.cuh](../texture/tld4_cases.cuh): six formats (unsigned 8-bit x4, FP32, signed 16-bit x2, unsigned 32-bit x4, FP16, signed 8-bit x2), each in six modes: element and normalized floats, point and linear filtering (which tld4 does not look at), border, wrap and mirror at normalized coordinates. 36 lines, each with the digest of 2,048 reads for each component and the words of three of the red ones.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a tld4.cu`), the same in two runs. What it shows: `tld4` of a layer gives the four texels that a linear filter takes at the place, as `tex2Dgather` does on a plane: (0, 1), (1, 1), (1, 0), (0, 0), of the component it names, in every address mode; the layer is cut to the layers there are. Normalized integers read as normalized floats, whole numbers as they are, floats as they are with every bit.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)), where each tld4 is a call of `emu::read_texture`, and asks for every line of the GB10, bit for bit. Main has no tld4 of layers: these forms of PTX stopped in the emulator. Faults that must be noticed:

| Fault | Lines that change, of 36 |
|---|---|
| Every place one further (`replay move`) | 36 |
| The next component (`replay component`: g for r, and so on) | 36 |
| The next layer (`replay layer`) | 36 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
