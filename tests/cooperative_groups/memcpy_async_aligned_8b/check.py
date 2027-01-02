# SPDX-License-Identifier: Apache-2.0
"""Compare the aligned tile copy and both extent faults with the GB10 window."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def expected(offset, count):
    data = bytearray(range(0xC0, 0x100))
    data[offset:offset + count] = bytes(range(0x50, 0x50 + count))
    return bytes(data)


def compare(actual, reference):
    if len(actual) != len(reference):
        raise ValueError(f"{len(actual)} bytes, expected {len(reference)}")
    for offset, (got, want) in enumerate(zip(actual, reference, strict=True)):
        if got != want:
            raise ValueError(f"offset {offset}: expected {want:02x}, got {got:02x}")


def main(executable):
    native = Path(__file__).with_name("gb10.bin").read_bytes()
    if sha256(native).hexdigest() != "dbbcb6fb652921a5c52f0b8d13bba3a6ac1121c41354ef51816554363c469bea":
        raise ValueError("unexpected gate 4178 capture digest")
    compare(native, expected(16, 8))
    compare(subprocess.check_output([executable], timeout=30), native)
    print("All 64 post-wait bytes match GB10, including all 56 guards")
    for mode, offset, count, changed, diagnostic in (
        ("rounded-length", 16, 16, range(24, 32), "offset 24: expected d8, got 58"),
        ("shifted-destination", 24, 8, range(16, 32), "offset 16: expected 50, got d0"),
    ):
        result = subprocess.check_output([executable, mode], timeout=30)
        compare(result, expected(offset, count))
        differences = [i for i, (a, b) in enumerate(zip(result, native, strict=True)) if a != b]
        if differences != list(changed):
            raise ValueError(f"{mode}: unexpected differing offsets {differences}")
        try:
            compare(result, native)
        except ValueError as exc:
            if str(exc) != diagnostic:
                raise
            print(f"{mode} rejected, {exc}")
        else:
            raise ValueError(f"{mode} unexpectedly matched GB10")


if __name__ == "__main__":
    main(sys.argv[1])
