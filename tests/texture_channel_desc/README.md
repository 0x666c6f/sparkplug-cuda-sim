# The format of a CUDA array: `cudaGetChannelDesc`

[channel.cu](channel.cu) asks `cudaGetChannelDesc` about arrays of `cudaMallocArray` in every plain format: signed, unsigned and float, of 8, 16 and 32 bits, with 1, 2 and 4 channels. It also asks about arrays of `cudaMalloc3DArray` of each kind (1D, 2D, 3D, layered 1D and 2D, cubemap, layered cubemap, surface load and store, texture gather) in `float4` and `half2`, and about the three levels of two mipmapped arrays. Then the errors: a null desc, a null array, and both. 55 lines: the number, what is asked, the error, the five fields of the desc (filled with 0x5a before the call), and `cudaGetLastError` after it.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a channel.cu`), the same in two runs (and again with the calls of lines 51 and 53 put in their order before printf, gpuq 3303 and 3304, byte for byte the same: as two arguments of printf their order was the compiler's, and GCC on x86-64 asked cudaGetLastError first). What it shows:

- The desc is the one the array was made with, for every kind of array and for each level of a mipmapped array. A float of 8 bits makes no array (`cudaErrorInvalidChannelDescriptor`, 20).
- A null desc is `cudaErrorInvalidValue` (1), also with a null array. A null array with a desc is `cudaErrorInvalidResourceHandle` (400) and leaves the desc as it was. `cudaGetLastError` gives the same error.
- **Handles that are no live array** ([handles.cu](handles.cu), each case in a process of its own; [handles.txt](handles.txt), gpuq 2930 and 2934, the same):
  - The GB10's runtime reads whatever is behind the handle. It crashes the process (signal 11) for an array freed with `cudaFreeArray` (alone, among others, or after a new array), a level of a mipmapped array that is freed, memory of `cudaMalloc`, a texture object and a destroyed array of the driver. It answers 20 for a mipmapped array and 201 for memory of the host, pinned or not.
  - A level of a live mipmapped array and a live array of the driver give their format.
  - An earlier run in which the freed array was asked after other calls answered 709 (gpuq 2837), so the answer for a freed array depends on what the process did before.
  - The emulator keeps track of the arrays that live, and stops with the message `cudaGetChannelDesc of a handle that is no live CUDA array` for any other handle. It keeps them with the same lines as #1484 (`live_arrays`, `live_mipmaps`).

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10, and that a freed array, a level of a freed mipmapped array, memory of the device and a mipmapped array each stop with the message. Faults that must be noticed:

| Fault | Lines that change, of 55 |
|---|---|
| A null array is `cudaErrorInvalidValue`, as a null desc is (`replay null`) | 1 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
