# Aligned eight-byte tile copy

Spark A GB10 gate 4178 captured the 64-byte destination after waiting for
one aligned eight-byte copy from the first of two 32-lane tiles. Both
native repetitions agreed. Offsets 16–23 contain the source payload.
The other 56 bytes retain the destination fill, including the second
tile's entire region.

The replay uses the public cooperative-groups byte-count overload and
explicit tile wait. Its two emulator controls separately request 16
bytes and move the eight-byte destination by eight bytes. The checker
validates each full control record and rejects it against the native
nominal record at offset 24 or 16, respectively.
