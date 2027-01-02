# Surface channel formats as a GB10 takes them

`emu::Surface` can be made with the channel format of a CUDA array for surface loads and stores, and
`emu::surface::format` gives it back. This is the engine base for formatted surface stores and reductions; the PTX
translator and the runtime's surface objects are not changed here.

[capture.cu](capture.cu) asked a GB10 (gpuq gate job 2528, driver 580.196.07, `nvcc -std=c++17 -arch=sm_121a capture.cu`)
for 72 formats from [formats.inc](formats.inc): 18 bit layouts by the four kinds the emulator's `texture_types.h` has.
For each it made a 4-element array with `cudaArraySurfaceLoadStore`, asked `cudaGetChannelDesc` and made a surface
object. [gb10_results.txt](gb10_results.txt) holds the answers:

- 24 formats are taken: 1, 2 or 4 channels of one width filled from x, of 8, 16 or 32 bits; signed or unsigned, and
  float from 16 bits on. `cudaGetChannelDesc` gives each back unchanged, and a surface object is made over each.
- 48 are refused with `cudaErrorInvalidChannelDescriptor` (20): 3 channels, mixed or gapped widths, 24 or 64 bits,
  no channels, 8-bit float, and the kind None.

| Test | What it holds |
|---|---|
| `surface_channel_format_accepted_installed` | The 24 formats are taken, given back field for field, and the element is as wide as the format. A one-off change of any field of each GB10 answer is rejected |
| `surface_channel_format_rejected_installed` | The 48 others stop with `invalid channel format for a surface` |
| `surface_channel_format_legacy_installed` | A binding made with an element size alone has no format and stops with `surface binding has no channel format` when asked |

The CUDA kinds beyond these four (normalized, block-compressed, NV12) need names in `texture_types.h`, which this lane
does not own.
