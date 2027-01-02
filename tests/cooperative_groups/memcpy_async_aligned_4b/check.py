# SPDX-License-Identifier: Apache-2.0
"""Replay gate 4211's nominal and intentionally extended copy lengths."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def expected(count):
    window = bytearray(range(0xC0, 0x100))
    window[12:12 + count] = bytes(range(0x54, 0x54 + count))
    return bytes(window)


def compare(actual, reference):
    if len(actual) != len(reference):
        raise ValueError(f"{len(actual)} bytes, expected {len(reference)}")
    for offset, (got, want) in enumerate(zip(actual, reference, strict=True)):
        if got != want:
            raise ValueError(f"offset {offset}: expected {want:02x}, got {got:02x}")


def load_reference(name, digest, count):
    data = Path(__file__).with_name(name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{name}: unexpected gate 4211 capture digest")
    compare(data, expected(count))
    return data


def main(executable):
    nominal = load_reference(
        "gb10.bin", "255dd9ef82902cdbaa815f82c790c705aae10d687200465854be4b94a7965ad2", 4
    )
    overcopy = load_reference(
        "gb10-overcopy.bin", "b9326a9b9359b843198a2d30f045d1cb860a8cd723062f55f0be89fce8d58ddf", 8
    )
    compare(subprocess.check_output([executable], timeout=30), nominal)
    print("All 64 post-wait bytes match GB10, including all 60 guards")
    actual_overcopy = subprocess.check_output([executable, "overcopy"], timeout=30)
    compare(actual_overcopy, overcopy)
    differences = [i for i, (a, b) in enumerate(zip(actual_overcopy, nominal, strict=True)) if a != b]
    if differences != [16, 17, 18, 19]:
        raise ValueError(f"unexpected overcopy differences at offsets {differences}")
    try:
        compare(actual_overcopy, nominal)
    except ValueError as exc:
        if str(exc) != "offset 16: expected d0, got 58":
            raise
        print(f"Eight-byte overcopy rejected, {exc}")
    else:
        raise ValueError("eight-byte overcopy unexpectedly matched nominal GB10")


if __name__ == "__main__":
    main(sys.argv[1])
