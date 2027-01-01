# Installed device properties with the nvcc compatibility header

This fixture force-includes only the installed `nvcc.h`. Its
`__CUDACC__` definition selects the public CUDA header path in the
existing GB10 device-query probe. The consumer object must reference
the archive's C symbol `cudaGetDeviceProperties`. The unmodified
checker replays the saved 1,008-byte property results, attribute sweep
and refusal results with its three existing controls.

The companion consumer checks adjacent guard bytes on both sides of
the property object with two initial patterns. It exercises valid
device zero and three invalid ordinals. Two local controls change the
byte immediately before or after the property object and must be
detected. The merged runtime query fixtures already check the public
header and archive directly, including refusal preservation within
the property object.
