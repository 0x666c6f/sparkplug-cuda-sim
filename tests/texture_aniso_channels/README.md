# Several samples from one and two channels

Derivatives with `maxAnisotropy` over 1 from texels of one channel (320 lines), of two (320) and, beside them, of four (160): ten kinds of texels, planes, layers,
cubemaps and pitched memory, with mipmaps, filters and limits mixed. `gb10.txt` has a digest of all four words of 512 reads for each line, the same in two runs of
[channels.cu](channels.cu) on a GB10 (`sm_121a`, CUDA 13.5). Three more captures with other seeds agree; two of them were made after the rule was found.

The samples, their weights and their level are those of four channels. One thing depends on the channels: floating-point samples of texels of up to four bytes are added
four at a time and not across levels, those of larger texels two at a time. This was known of sRGB, whose four channels are four bytes. The last bit shows it.

[check.py](check.py) also makes textures of one channel for two, and of two for one. All 640 such lines must change, and none with four channels.
[installed.py](installed.py) does the same with an emulator that is installed and moved.

**The boundaries of the limit**: on the GB10 an odd `maxAnisotropy` is the even one under it, and from 16 on all are 16. [replay.cpp](replay.cpp) can move a boundary when it makes the
texture object, and check.py wants each of these faults noticed:

| Fault (`replay odd`, `replay cap`) | Lines that change, of 800 | Their limits |
|---|---|---|
| An odd limit under 16 is rounded up, not down | 170 | 3, 7 |
| A limit from 16 on is 15 | 131 | 16, 1000 |

```
nvcc -O2 -std=c++17 -arch=sm_121a -Xcompiler -ffp-contract=off tests/texture_aniso_channels/channels.cu -o channels && ./channels > gb10.txt
```
