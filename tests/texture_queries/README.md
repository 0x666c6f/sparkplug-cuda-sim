# The PTX queries of a texture object: `txq` and `istypep`

[queries.cu](queries.cu) asks, with the PTX instructions `txq.width`, `.height`, `.depth` and `txq.level.width`, `.height`, `.depth` for levels 0 to 4, about texture objects over:

- 2D arrays of 12 formats, read as elements and as normalized floats;
- a 2D array with both filters, normalized coordinates or not, and the four address modes;
- arrays of every kind: 1D, 2D, 3D, layered 1D and 2D, cubemap, layered cubemap, gather and surface;
- mipmapped arrays of 2D, 1D, 3D, layered 2D and cubemaps;
- linear and pitched memory.

It then asks `istypep.texref`, `.samplerref` and `.surfref` about texture objects and 20 other values. 87 lines: the number, the object and the answers.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121`, CUDA 13.5, built and run through gpuq with `Shared/fleet-ops/gb10-probe`, jobs 2971 and 2973, the same). What it shows:

- **Sides:** `txq.width` is the width of the array. `txq.height` is the height, 1 for a 1D array, and the number of layers of a layered 1D array. `txq.depth` is the depth of a volume or the number of layers of a layered 2D array; it is 0 for 1D and 2D arrays and cubemaps, and the number of cubes of a layered cubemap. The format, filter, address modes and read mode change nothing.
- **Memory:** linear memory is as wide as its texels (`sizeInBytes` over the bytes of a texel), 0 high and 0 deep. Pitched memory has its width and height.
- **Levels:** `txq.level` gives the sides of that level of a mipmapped array, each half the one before it, rounded down and at least 1. A level that the array does not have is 0, 0, 0, also above level 0 of an array that is not mipmapped. The plain `txq` is level 0.
- **`istypep`** looks at the value alone: `.texref` is bit 61, `.samplerref` bit 62 and `.surfref` bit 63. A texture object of CUDA is none of the three.

**Not there on a GB10:** `txq.channel_data_type`, `.channel_order`, `.normalized_coords`, `.array_size`, `.num_mipmap_levels`, `.num_samples`, `.force_unnormalized_coords`, `.filter_mode` and `.addr_mode_0` to `_2` of a texture object. ptxas takes them, but a kernel with one of them does not launch (`cudaErrorSymbolNotFound`, 500), each in a kernel of its own. See [refused.cu](refused.cu) and [refused.txt](refused.txt) (gpuq 2977 and 2978, the same). The `.level` forms of the other queries are refused by ptxas. In the emulator the PTX translator refuses these 11 by name when it builds; [refused_check.py](refused_check.py) (`texture_queries_refused`) holds that to refused.txt, with a lowered read as the control. The same 11 in `texmode_independent` fail on a GB10 too (at load with 801 or at launch with 500, Shared/backlog/EMU-TEXTURE-PTX-FORMS-VALIDATION-VCI-01); inline PTX of CUDA C++ cannot write that mode.

The engine has them as `emu::texture_size(object, axis, level)` and `emu::handle_is(value, kind)` in emu/texture.h. A read through a resource view stops with a message. The PTX translator does not lower `txq` and `istypep` yet; [replay.cpp](replay.cpp) calls the engine where the PTX is. [check.py](check.py) asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 87 |
|---|---|
| `txq.height` and `txq.depth` swapped (`replay field`) | 60 |
| `istypep.texref` and `.samplerref` on each other's bit (`replay bits`) | 6 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
