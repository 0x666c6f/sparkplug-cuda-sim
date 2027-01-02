# Aligned 12-byte tile copy

Spark A GB10 gate 4242 captured the full 64-byte destination after a tile
waited for one 12-byte request with a four-byte alignment hint. Both native
repetitions matched. The payload occupies offsets 12–23, and all 52 other
bytes retain their fill. The replay compares both length controls against
their own native records before requiring failure against the nominal
record. The eight-byte request first differs at offset 20 and the
16-byte request first differs at offset 24.
