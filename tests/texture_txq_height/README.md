# PTX txq.height

[txq.cu](txq.cu) asks `txq.height.b32` and `txq.level.height.b32` at the levels -1 to 6 and 100, as inline PTX, of 24 textures of each of three formats (8, 32 and 128 bits a texel), through [../texture/txq_cases.cuh](../texture/txq_cases.cuh): lines, planes up to 65,536 wide, volumes, layers of lines and of planes, cubemaps and their layers, planes for gather, mipmapped planes, lines, volumes, layers and cubemaps, views of levels 1 to 2, linear memory of 1,000 to 2^20 bytes and pitched memory. 72 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a txq.cu`), the same in two runs. What it shows: a line answers 1, layers of a line their number, linear memory 0, pitched memory its height, a cubemap the side of a face; levels halve down to 1, and a level that is not there answers 0. The other attributes of `txq` (`channel_data_type`, `channel_order`, `normalized_coords`, `array_size`, `num_mipmap_levels`, `num_samples`, `memory_layout`, `filter_mode`, `addr_mode_0` to `2`) make a GB10 refuse to launch the kernel with `cudaErrorSymbolNotFound`, so they are not here.

[check.py](check.py) runs the same source on the emulator ([replay.cpp](replay.cpp)), where each txq is a call of `emu::query_texture`, and asks for every line of the GB10, bit for bit. Main has no txq. Faults that must be noticed:

| Fault | Lines that change, of 72 |
|---|---|
| The answer of the next level (`replay level`) | 63 |
| A level is the first one halved, without the least of 1 (`replay halved`) | 51 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
