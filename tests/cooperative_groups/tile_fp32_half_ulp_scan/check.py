# SPDX-License-Identifier: Apache-2.0
"""Replay the exact GB10 FP32 scan results and the rotated-input-rank control."""
from hashlib import sha256
from pathlib import Path
import struct
import subprocess
import sys

ROW = struct.Struct("<8I")
INPUTS = (0x3F800000, 0x33800000, 0x33800000, 0xBF800000)
FIELDS = ("before guard", "after guard", "rank", "size", "source rank", "input", "inclusive", "exclusive")
PREFIXES = {6: "inclusive", 7: "exclusive"}


def read(path, wrong_rank_input):
    raw = path.read_bytes()
    if len(raw) != 32 * ROW.size:
        raise ValueError(f"{path.name}: expected 1024 bytes, observed {len(raw)}")
    rows = list(ROW.iter_unpack(raw))
    for lane, row in enumerate(rows):
        if row[:2] != (0x53170000 + lane, 0xBCDA0000 + lane):
            raise ValueError(f"{path.name}: guard corrupt at lane {lane}")
        if lane < 4:
            source = (lane + 1) % 4 if wrong_rank_input else lane
            if row[2:6] != (lane, 4, source, INPUTS[source]):
                raise ValueError(f"{path.name}: wrong metadata or input at lane {lane}")
        elif row[2:] != (0xFFFFFFFF, 0xFFFFFFFF, 0xF0000000 + lane,
                         0xD4A00000 + lane, 0xD4B00000 + lane, 0xD4C00000 + lane):
            raise ValueError(f"{path.name}: inactive record changed at lane {lane}")
    print(f"{path.name}: {len(raw)} bytes, SHA-256 {sha256(raw).hexdigest()}, 64 guards and 28 inactive rows intact")
    return raw, rows


def require_match(actual, expected, label):
    if len(actual) != len(expected):
        raise ValueError(f"{label}: expected {len(expected)} bytes, observed {len(actual)}")
    if actual == expected:
        return
    for lane, (got, want) in enumerate(zip(ROW.iter_unpack(actual), ROW.iter_unpack(expected), strict=True)):
        for field, a, b in zip(FIELDS, got, want, strict=True):
            if a != b:
                raise ValueError(f"{label}, lane {lane}, {field}: expected {b:#010x}, observed {a:#010x}")


def main(executable):
    directory = Path(__file__).parent
    nominal, rows = read(directory / "gb10.bin", False)
    repeat, _ = read(directory / "gb10-repeat.bin", False)
    if repeat != nominal:
        raise ValueError("nominal repetitions differ")
    wrong_rank, control = read(directory / "gb10-wrong-rank.bin", True)
    cpu = subprocess.check_output([executable], timeout=30)
    require_match(cpu, nominal, "emulator vs GB10 nominal")
    require_match(cpu, repeat, "emulator vs GB10 repeat")
    cpu_wrong_rank = subprocess.check_output([executable, "wrong-rank-input"], timeout=30)
    require_match(cpu_wrong_rank, wrong_rank, "emulator vs GB10 rotated-rank control")
    try:
        require_match(cpu_wrong_rank, nominal, "rotated-rank result rejected")
    except ValueError as exc:
        print(exc)
    else:
        raise AssertionError("rotated-rank result accepted as nominal")
    changed = [
        (rank, name) for rank in range(4) for index, name in PREFIXES.items()
        if rows[rank][index] != control[rank][index]
    ]
    wanted = [(0, "inclusive"), (1, "inclusive"), (1, "exclusive"),
              (2, "inclusive"), (2, "exclusive"), (3, "inclusive"), (3, "exclusive")]
    if changed != wanted:
        raise ValueError(f"wrong input rank altered unexpected prefix fields: {changed}")
    print("Emulator matches both byte-identical nominal captures and the rotated-rank capture.")
    for rank in range(4):
        row, alternative = rows[rank], control[rank]
        print(f"rank {rank}: input {row[5]:#010x}, inclusive {row[6]:#010x}, exclusive {row[7]:#010x}; "
              f"wrong source rank {alternative[4]}, input {alternative[5]:#010x}, "
              f"inclusive {alternative[6]:#010x}, exclusive {alternative[7]:#010x}")
    print(f"Wrong input rank changes exactly these prefix fields: {changed}")


if __name__ == "__main__":
    main(sys.argv[1])
