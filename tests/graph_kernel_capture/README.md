# Kernel launches into a captured graph

`program.cu` is the unchanged source of Spark A GPU gate 3073 (CUDA 13.5, GB10, `nvcc -std=c++17 -arch=sm_121a`). Two runs gave the same 38 lines of `gb10.txt`.
It launches kernels with `cudaLaunchKernel` and `cudaLaunchCooperativeKernel` on streams from `cudaStreamCreate` while they capture, then reads and replays the graphs.

What a GB10 does:

| Part | What it shows |
|---|---|
| capture | a copy in, two kernels and a copy out give 4 nodes in a chain (memcpy, kernel, kernel, memcpy); nothing runs while the stream captures; `cudaStreamGetCaptureInfo` after a launch names the kernel node |
| kernel nodes | `cudaGraphKernelNodeGetParams` gives the function, grid, block, shared bytes, no `extra`, and `kernelParams` that is not the caller's array and whose slots are not the caller's variables: the values are copies, so a change of the caller's variable after the launch changes nothing |
| replay | each replay of the executable graph runs the nodes in order again (15 and 204, then 60 and 627) |
| new parameters | `cudaGraphKernelNodeSetParams` copies the new values (7, not the 70 written after it) and does not reach an executable graph made before; `cudaGraphExecKernelNodeSetParams` does (9, not 90) |
| lifetime | the executable graph runs after `cudaGraphDestroy` of its graph |
| clone | a clone of a captured graph keeps the nodes' copies and runs after the original is destroyed |
| fork and join | a kernel on a second stream joins the capture through `cudaEventRecord` and `cudaStreamWaitEvent`: edges 0>1, 0>2, 1>2, and the graph runs in that order on the second stream |
| struct argument | a 16-byte struct and a `char` are copied as well |
| cooperative | a cooperative launch records a kernel node with the cooperative attribute 1, and the node runs |
| refused | a launch refused for its configuration (1,025 or 0 threads, an empty grid, 49,153 bytes of shared memory) returns 1 and ends the capture: `cudaStreamEndCapture` returns 901 and no graph. A null function (98) or an address that is not a kernel (400) keeps the capture. A launch on the legacy stream returns 906 and ends the capture, also for a relaxed capture, and does not run. A refused launch in the middle discards the nodes before it, and the next launch returns 901 |

`replay.cpp` runs the same program on the installed emulator. Its kernels are host entries, and each launch goes through `launch()`, which does what the runtime's launch entry does
before it runs a kernel (the checks of `emu/launch_memory.cpp`), then calls lane 6's `emu::rt::register_kernel`, `emu::rt::capture_refused_launch` and `emu::rt::capture_kernel`
(`emu/runtime_state.h`). It stands in for `cudaLaunchKernel` until the launch entry makes these calls itself (Emu Runtime Launch & Devices).
The cooperative attribute is read with the driver's `cuGraphKernelNodeGetAttribute`, because the emulator has no runtime `cudaGraphKernelNodeGetAttribute` yet.

`installed.sh BUILD CONFIG` installs the package, moves it, builds the replay against it, checks that the replay calls the capture interface and the graph entry points, and compares 35
lines with `gb10.txt`. It leaves out 3 lines: `null function`, `not a kernel` and `other stream`. They come from the launch entry, which on main refuses every created stream with 801.
`replay --wrong` skips `capture_kernel`, as main did before: 28 of the 35 lines then differ, and the test requires a difference.
`check.py` derives 19 lines of the capture from the rules of kernel nodes (copied values, graph and executable graph updates, lifetime, join order, the refusals that end a capture)
without the emulator, and requires each of 6 wrong rules to disagree with the capture.

Not covered, and failing closed: a kernel that no typed binding registered. `cudaGraphAddKernelNode` still gives it a node, but `cudaGraphLaunch` refuses that node with
`cudaErrorNotSupported` and a message, and a launch of it into a capture returns `cudaErrorNotSupported` and ends the capture. Driver kernel nodes (`cuGraphAddKernelNode`) do the same.
