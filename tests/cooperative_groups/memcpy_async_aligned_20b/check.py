# SPDX-License-Identifier: Apache-2.0
"""Compare the complete post-wait window and isolate copy-length errors."""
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


def native(label, digest, count):
    data = Path(__file__).with_name(f"gb10-{label}.bin").read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{label}: capture digest differs")
    compare(data, expected(count))
    return data


def main(executable):
    digest = "16037c05b050cafa444a416798a957863959be95df2937b9407eed5a70ab1705"
    nominal = native("nominal", digest, 20)
    compare(native("repeat", digest, 20), nominal)
    compare(subprocess.check_output([executable], timeout=20), nominal)
    print("Both gate 4690 captures and all 44 guards match")
    controls = (
        ("short-12", native("short12", "4b939b8966cb3b7d400dec7c616cbaea11b7cc7bde4a4239a162a19ee9857399", 12),
         list(range(24, 32)), "offset 24: expected 60, got d8"),
        ("short-16", native("short16", "30b00f6c0f23a246c42a7482cc14e118139191d1f7c4d3a1aa82c6cdab7de3a5", 16),
         list(range(28, 32)), "offset 28: expected 64, got dc"),
        ("overcopy-24", expected(24), list(range(32, 36)), "offset 32: expected e0, got 68"),
    )
    for mode, reference, offsets, diagnostic in controls:
        actual = subprocess.check_output([executable, mode], timeout=20)
        compare(actual, reference)
        differences = [i for i, (got, want) in enumerate(zip(actual, nominal, strict=True)) if got != want]
        if differences != offsets:
            raise ValueError(f"{mode}: unexpected differing offsets {differences}")
        try:
            compare(actual, nominal)
        except ValueError as exc:
            if str(exc) != diagnostic:
                raise
            print(f"{mode} rejected, {exc}")
        else:
            raise ValueError(f"{mode} unexpectedly matched nominal")
    compare(subprocess.check_output([executable], timeout=20), nominal)
    print(f"Fresh nominal matches all 64 bytes after controls, SHA-256 {digest}")


if __name__ == "__main__":
    main(sys.argv[1])
