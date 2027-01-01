# Driver generic graph kernel nodes

GB10 gate 3243 used the CUDA 13.5 compiler and Driver 580.196.11. Two
identical captures matched the 10 lines in `gb10.txt`. The test creates a
kernel node through the generic Driver add call, queries the typed parameters,
updates through the generic setter, and queries the resulting node again.
Invalid geometry leaves the earlier state intact. The test also checks an
incorrect node type, a missing function and duplicate dependencies.

The relocated consumer compares all rows and rejects two live wrapper
mutations. The digest of `gb10.txt` is
`b7dd563b6e00bcf79b9fe7f71d0be8af129a057216a75eaae9cd42a76a10fe1b`.
This fixture exercises the earlier Driver entry points and observes graph
node state. Kernel execution and the CUDA 13.4 entry points need their own
behavior fixtures.

Gate 3247 captured 12 additional validation rows twice. Gate 3253 repeats
those cases and adds axis and total-thread boundaries, producing the 22 rows
in `validation-gb10.txt` twice. The cases include a missing kernel, block
dimensions beyond the device limits, nonzero reserved values, and an
explicitly supplied context. A rejected update leaves the typed node
parameters intact. The extended capture has SHA-256
`f5a8ac92ea61bc77b35d774af41835ecb4e861b58a6227c6e0c69474e1e9a41b`.
Three additional controls bypass oversized blocks, an oversized thread
product, or nonzero reserved fields before updating the node.

Both consumers encode the legacy v2 kernel payload into
`CUgraphNodeParams.asBytes`, which is available in the SDK and emulator
headers. This exercises the generic entry-point ABI independently of the
typed kernel member for the newer Driver variants.

Gate 3266 compiled the same two consumers using the existing union byte
member and ran each twice. Both outputs matched the retained captures
byte for byte.
