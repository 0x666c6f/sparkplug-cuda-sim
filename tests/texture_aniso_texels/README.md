# Several samples without normalized coordinates

`tex2DGrad` and `tex2DLayeredGrad` with `maxAnisotropy` over 1 and `normalizedCoords = 0`. [texels.cu](texels.cu) mixes all that matters, as [aniso_mixed.cu](../texture/aniso_mixed.cu) does with
normalized coordinates: 640 textures of 512 reads each. Twelve sizes from 1 x 1 to 8192 x 3 and 3 x 4099, arrays, mipmapped arrays, pitched memory and layers, ten kinds of texels with four
channels, each address mode, both filters, eighteen limits, far and strange coordinates, and derivatives from nothing to the whole texture. 49 of them take one sample. Each line has a
second digest, of the same places with `normalizedCoords = 1`. `gb10.txt` has the lines of a GB10 (`sm_121a`, CUDA 13.5), the same in two runs.

**The rule**: coordinates and derivatives are both in texels. The rest is as with normalized coordinates: the row of samples, their weights, and the level. An array with several mipmap levels
has shares of a side all the same. Wrap and mirror act as clamp.

The rule was found with one line of [aniso.txt](../texture/aniso.txt), 4888, and then held for the other 131 lines there that are like it, with 64 x 64 texels, FP32 and clamp. The emulator gave the 640 lines
here before they were taken, and all were right.

[check.py](check.py) wants all lines, and that one sample in place of several, and `normalizedCoords` 1 for 0, change as many lines as they must. [replay.cpp](replay.cpp) is the same program on the
emulator, and [installed.py](installed.py) does it with an emulator that is installed and moved.

**The boundaries of the limit**, as the 18 limits of `gb10.txt` have them: an odd limit is the even one under it, 14 and 15 are as 12, and from 16 on all are 16. Two wrong boundaries must be noticed:

| Fault (`replay odd`, `replay cap`) | Lines that change, of 640 | Their limits |
|---|---|---|
| An odd limit under 16 is rounded up, not down | 236 | 1, 3, 5, 7, 9, 11, 15 (13 to 14 changes none) |
| A limit from 16 on is 15 | 150 | 16, 17, 1000, 2^31, 2^32 - 1 |

**Not measured**, so that they stop with "a gradient read with maxAnisotropy over 1 is not there": resource views and cubemaps without normalized coordinates.

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_aniso_texels/texels.cu -o texels && ./texels > gb10.txt
```
