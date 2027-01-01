# SPDX-License-Identifier: Apache-2.0
"""Replay the three aligned vectors from GB10 gate 3531 using a moved package."""

import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

OP = "st.relaxed.gpu.v4.u32"
INITIAL = bytes(range(0x41, 0x81))
PAYLOAD = struct.pack("<4I", 1, 0x7ff00000, 0, 0x80000000)
GOLDEN_SHA256 = "fddb5ba42ecbeb346ded0ab9067c4859504b2db14453794532a684e37ae85e81"
JOURNAL = struct.Struct("<64sIII4x")


def run(*command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        sys.exit(f"{command[0]} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def replay(executable, backing, offset):
    backing.write_bytes(JOURNAL.pack(INITIAL, 0, 0, 0))
    run(executable, str(offset), backing)
    data, phase, global_, residue = JOURNAL.unpack(backing.read_bytes())
    if (phase, global_, residue) != (2, 1, 0):
        sys.exit(f"offset {offset}: expected completed, aligned global store, got {(phase, global_, residue)}")
    expected = INITIAL[:offset] + PAYLOAD + INITIAL[offset + 16:]
    if data != expected:
        first = next(i for i, (a, b) in enumerate(zip(data, expected, strict=True)) if a != b)
        sys.exit(f"offset {offset}: first window mismatch at byte {first}")
    return data


def main():
    translator, compiler, build, config, lib_relative, include_relative, archive_name = sys.argv[1:]
    lib, include = Path(lib_relative), Path(include_relative)
    if any(path.is_absolute() or ".." in path.parts for path in (lib, include)):
        sys.exit("installed probe requires prefix-relative library and header directories")
    source = Path(__file__).with_name("replay.cpp")
    with tempfile.TemporaryDirectory(prefix="relaxed-v4-aligned-") as directory:
        work = Path(directory)
        first, moved = work / "first", work / "moved"
        run("cmake", "--install", Path(build).resolve(), "--config", config, "--prefix", first)
        first.rename(moved)
        archive = moved / lib / archive_name
        headers = moved / include / "cuda-emulator"
        if not archive.is_file() or not (headers / "cuda_builtins.h").is_file():
            sys.exit("the moved package lacks the simulator archive or installed headers")

        raw, lowered, report, executable = (
            work / name for name in ("raw.ii", "replay.ii", "report.json", "replay"))
        flags = ["-std=c++17", "-O0" if config == "Debug" else "-O3", "-pthread",
                 "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-fno-strict-aliasing", "-ffp-contract=off",
                 "-DCUDA_EMU_CORE_TYPES_ONLY"]
        run(compiler, *flags, f"-I{headers}", f"-I{headers / 'include'}",
            "-DCUDA_EMULATOR_TRANSLATE_PTX", "-E", "-x", "c++", source, "-o", raw)
        run(sys.executable, "-IB", translator, raw, "-o", lowered, "--strict", "--report", report)
        actual = json.loads(report.read_text())
        if actual != {"lowered": {OP: 1}, "refused": {}}:
            sys.exit(f"unexpected translation report: {actual!r}")
        run(compiler, *flags, lowered, archive, "-o", executable)

        backing = work / "window.bin"
        for _ in range(3):
            aligned = replay(executable, backing, 16)
            if hashlib.sha256(aligned).hexdigest() != GOLDEN_SHA256:
                sys.exit("aligned window does not match the retained gate 3531 digest")
        wrong = replay(executable, backing, 32)
        different = [i for i, (a, b) in enumerate(zip(aligned, wrong, strict=True)) if a != b]
        if different != list(range(16, 48)):
            sys.exit(f"the shifted-write control changed the wrong byte offsets: {different}")
        print("three exact gate 3531 windows, phase 2 and intact guards; aligned shifted-write control changed bytes [16,48)")


if __name__ == "__main__":
    main()
