# SPDX-License-Identifier: Apache-2.0
"""Replay Driver device enumeration and name field from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(pad=True, cap=64):
    sentinel = b"!" * 13
    name = b"NVIDIA GB10"
    rows = [
        "count cold 3 -77",
        "ordinal cold 3 -77",
        f"name cold 3 {sentinel.hex()} 0 1",
        "count valid 0 1",
        "ordinal valid 0 0",
        "ordinal negative 101 -77",
        "ordinal unavailable 101 -77",
    ]

    def success(label, length):
        written = min(length, cap)
        prefix = name[:written - 1]
        field = prefix.ljust(written, bytes(1)) if pad else prefix + bytes(1)
        return f"name {label} 0 {field.ljust(13, b'!')[:13].hex()} {max(0, len(field) - 13)} 1"

    for length in (1, 4, 10, 11, 12, 13, 18, 63, 64, 65, 128, 256):
        rows.append(success(length, length))
    return rows + [f"name invalid-device 101 {sentinel.hex()} 0 1", "current 0",
                   success("with-context", 18), "context-kept 1"]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ({"pad": False}, {"cap": 63}, {"cap": 256}):
        assert golden != expected(**fault), fault
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "staging", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        executable = work / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", package / "include/cuda-emulator/include",
                        HERE / "probe.cpp", archives[0], "-pthread", "-o", executable], check=True)
        run = subprocess.run([executable], check=True, capture_output=True, text=True, timeout=30)
        assert not run.stderr, run.stderr
        assert run.stdout.splitlines() == golden, (run.stdout, golden)
    print(f"{config}: {len(golden)} GB10 rows; three wrong device-name rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
