# Surface queries from inline PTX

[probe.cu](probe.cu) asks `suq.width`, `suq.height` and `suq.depth` of nine surfaces, then stores with
`sust.b.2d.cg` and `sust.b.2d.wt` and loads with `suld.b.2d.ca` and `suld.b.2d.cg`. `nvcc` compiles it unchanged for a
GB10; [check.py](check.py) runs it through [inline_ptx.py](../../tools/inline_ptx.py) against the emulator and compares
with [gb10_results.txt](gb10_results.txt) (gpuq gate job 2502, driver 580.196.07, `nvcc -std=c++17 -arch=sm_121a probe.cu`).

| Test | What it holds |
|---|---|
| `ptx_surface_suq_width` | The width in elements of all nine surfaces, 4 and 16 bytes wide. The changed PTX asks the height and must differ. `suq.array_size`, `.channel_order`, `.channel_data_type` and `.memory_layout` stay refused: `ptxas` takes them, but a GB10 does not load a kernel with any of them (error 801) |
| `ptx_surface_suq_height` | The height: 0 for 1D, the layers for 1D layered. Changed to ask the depth |
| `ptx_surface_suq_depth` | The depth: 0 for 1D, 2D and 1D layered, the layers for 2D layered, 6 faces for a cubemap and 12 layer-faces for two layers of them. Changed to ask the width |

To recapture: `nvcc -std=c++17 -arch=sm_121a probe.cu -o probe` and run `probe` on a GB10 through `gpuq run --class gate`.

The `cached` kernel of probe.cu (stores with `sust.b.2d.cg`/`.wt`, loads with `suld.b.2d.ca`/`.cg`) and the `cache` line of gb10_results.txt are the
GB10's too. check.py builds without that kernel (`-DPTX_SURFACE_QUERIES_ONLY`, which the GB10 program does not set): cache operators are
[tests/ptx_surface_cache](../ptx_surface_cache/README.md), and these four words are checked there once both are on main.
