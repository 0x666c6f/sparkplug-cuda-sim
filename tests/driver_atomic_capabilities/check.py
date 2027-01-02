# SPDX-License-Identifier: Apache-2.0
"""Replay Driver atomic capability validation from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(device_first=False, clear_rejected=True, claim_native_mask=False):
    sentinel = "abcdef98"
    mask = "1" if claim_native_mask else "0"

    def host(label, status, written=0, value="0"):
        out = [value] * written + [sentinel] * (15 - written)
        return f"host {label} {status} " + " ".join(out)

    def peer(label, status):
        return f"peer {label} {status} " + " ".join([sentinel] * 3)

    validation = 101 if device_first else 1
    return [
        host("cold", 3),
        peer("cold", 3),
        host("all", 0, 13, mask),
        host("repeated", 0, 3, mask),
        host("empty", 1),
        host("empty-null", 1),
        host("null-out", 1),
        host("null-ops", 1),
        host("bad-device", 101),
        host("bad-device-empty", validation),
        host("bad-device-null-ops", validation),
        host("bad-device-invalid-op", 101),
        host("late-invalid", 1, 2 if clear_rejected else 0),
        host("early-invalid", 1, 2 if clear_rejected else 0),
        peer("same", 101),
        peer("same-empty", validation),
        peer("wrong-src", 101),
        peer("wrong-dst", 101),
        peer("wrong-dst-empty", validation),
        peer("same-null-ops", validation),
        peer("same-null-out", validation),
        peer("wrong-dst-invalid-op", 101),
        "attr all 0 1",
        "attr partial 0 0",
        "current 0",
        host("with-context", 0, 2, mask),
        "context-kept 1",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ({"device_first": True}, {"clear_rejected": False}, {"claim_native_mask": True}):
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
    print(f"{config}: {len(golden)} GB10 rows; three wrong capability rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
