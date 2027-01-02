# Texture objects: read shapes

[memory.cu](memory.cu) makes texture objects over linear memory, pitched memory and CUDA arrays of every shape (lines, layers of lines, planes, layers of planes, volumes, cubemaps, layers of cubemaps and planes for tex2Dgather), each read with the read functions that a GB10 reads it with, of all 23: coordinates in texels, point filtering, clamp, through [../texture/memory_cases.cuh](../texture/memory_cases.cuh): 100 cases. A line has what `cudaCreateTextureObject`
answers and, when it makes the object, the first word of uint4 reads at 40 places one after the other, and the digest of all four words. The texels are bytes (i * 37 + 11) mod 256 of a
buffer of the device, so each word names the texel it came from.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a memory.cu`), the same in two runs. What it shows: Each read takes a family of resources: tex1D, tex2D, tex2DLayered, tex2Dgather and their Lod and Grad take pitched memory, lines, planes, layers of planes and planes for tex2Dgather (a layered read of a plane leaves the layer out, other reads of layers read layer 0); tex1Dfetch takes linear memory and the first layer of layers of a line; tex1DLayered takes layers of lines; tex3D takes volumes; the cubemap reads take cubemaps and their layers. Main stopped at the first such read. Linear memory and tex1Dfetch are here for every resource and give zeros where they do not fit. A GB10 gives zeros for the other reads of another number of dimensions too (`tex3D` of a plane, a cubemap read of a volume, ...); those are left out, since the emulator still stops at them as tests/ptx_texture asks (EMU-TEXTURE-READ-SHAPES-ZEROS-01).

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, bit for bit. Controls that must be noticed:

| Fault | Lines that change, of 100 |
|---|---|
| Every place one further (`replay move`) | 70 |
| The emulator of main before these rules (`emu/texture.cpp` as it was) | it stops at the first case it cannot read (all lines) |

[installed.py](installed.py) does the same with an emulator that is installed and moved.

[layers.cu](layers.cu) reads a layered 2D array of FP32 with reads of another number of dimensions; [layers.txt](layers.txt) is its output on a GB10 (gb10-probe, gpuq 3202 and 3203, the same). tex2D reads layer 0 (5 at (1, 1), 14 at (2.5, 3.5)), tex1DLayered and tex3D give 0, and tex2DLayered of layer 1 is the control (105). The emulator reads tex2D as here and still stops at tex1DLayered and tex3D of layers (`reject_layers` holds tex1DLayered).
