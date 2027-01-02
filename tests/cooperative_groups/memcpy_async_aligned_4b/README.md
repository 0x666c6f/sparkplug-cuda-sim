# Aligned four-byte tile copy

Spark A GB10 gate 4211 recorded two identical 64-byte windows after one
32-lane tile issued a four-byte aligned copy and waited. The payload is
at offsets 12–15. All other bytes retain their initial fill, including
the entire adjacent tile's region.

The replay also matches the separately captured eight-byte overcopy.
That control changes offsets 16–19 and is rejected as the nominal copy
at offset 16, where the guard is `0xd0` and the control byte is `0x58`.
