# SPDX-License-Identifier: Apache-2.0
"""Replay gate 4242's nominal 12-byte copy and both native length controls."""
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


def load_reference(label, digest, count):
    data = Path(__file__).with_name(f"gb10-{label}.bin").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{label}: unexpected gate 4242 capture digest")
    compare(data, expected(count))
    return data


def main(executable):
    nominal = load_reference(
        "nominal", "4b939b8966cb3b7d400dec7c616cbaea11b7cc7bde4a4239a162a19ee9857399", 12
    )
    compare(subprocess.check_output([executable], timeout=20), nominal)
    print("All 64 post-wait bytes match GB10, including all 52 guards")
    for label, mode, digest, count, first, diagnostic in (
        ("short", "short-copy", "b9326a9b9359b843198a2d30f045d1cb860a8cd723062f55f0be89fce8d58ddf",
         8, 20, "offset 20: expected 5c, got d4"),
        ("overcopy", "overcopy", "30b00f6c0f23a246c42a7482cc14e118139191d1f7c4d3a1aa82c6cdab7de3a5",
         16, 24, "offset 24: expected d8, got 60"),
    ):
        control = load_reference(label, digest, count)
        actual = subprocess.check_output([executable, mode], timeout=20)
        compare(actual, control)
        differences = [i for i, (a, b) in enumerate(zip(actual, nominal, strict=True)) if a != b]
        if differences != list(range(first, first + 4)):
            raise ValueError(f"{mode}: unexpected differing offsets {differences}")
        try:
            compare(actual, nominal)
        except ValueError as exc:
            if str(exc) != diagnostic:
                raise
            print(f"{mode} rejected, {exc}")
        else:
            raise ValueError(f"{mode} unexpectedly matched nominal GB10")


if __name__ == "__main__":
    main(sys.argv[1])
