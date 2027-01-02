# SPDX-License-Identifier: Apache-2.0
"""Replay both gate 4798 windows and isolate one extra 16-byte segment."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


def compare(actual, reference):
    if len(actual) != len(reference):
        raise ValueError(f"{len(actual)} bytes, expected {len(reference)}")
    for offset, (got, want) in enumerate(zip(actual, reference, strict=True)):
        if got != want:
            raise ValueError(f"offset {offset}: expected {want:02x}, got {got:02x}")


def load_reference(label, count, digest):
    expected = bytearray(range(0xC0, 0x100))
    expected[16:16 + count] = bytes(range(0x60, 0x60 + count))
    path = Path(__file__).parent
    data = (path / f"{label}.bin").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{label}: unexpected gate 4798 capture digest")
    compare(data, expected)
    compare((path / f"{label}-repeat.bin").read_bytes(), data)
    return data


def main(executable):
    nominal = load_reference(
        "nominal", 16, "93302e6b9c363de44cd09ea7e9b4745bc859df7e715488759605b550390a6fef"
    )
    overcopy = load_reference(
        "overcopy", 32, "044f94608ef15c50c5791208037af3897204a2a60d5a98a421cfebda4a9c7fb9"
    )
    compare(subprocess.check_output([executable], timeout=20), nominal)
    actual = subprocess.check_output([executable, "overcopy"], timeout=20)
    compare(actual, overcopy)
    changes = [i for i, (got, want) in enumerate(zip(actual, nominal, strict=True)) if got != want]
    if changes != list(range(32, 48)):
        raise ValueError(f"overcopy: unexpected differing offsets {changes}")
    try:
        compare(actual, nominal)
    except ValueError as exc:
        if str(exc) != "offset 32: expected e0, got 70":
            raise
        print(f"Overcopy rejected, {exc}")
    else:
        raise ValueError("the 32-byte control unexpectedly matched the 16-byte window")
    compare(subprocess.check_output([executable], timeout=20), nominal)
    print("Both native repeats and all 64 bytes per mode match, with 48 nominal and 32 overcopy guards")
    print("Fresh nominal matches after the control")


if __name__ == "__main__":
    main(sys.argv[1])
