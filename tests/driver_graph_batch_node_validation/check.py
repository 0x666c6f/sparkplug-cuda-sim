# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(accept_bad_op=False, partial_write=False, reject_empty=False):
    rows = ["valid-source 1"]
    for label in ("late-op", "late-misaligned", "late-write-flags", "late-wait-flags",
                  "null-context", "zero-count", "node-flags", "null-array"):
        if (label == "zero-count" and not reject_empty) or (label == "late-op" and accept_bad_op):
            rows.extend([f"add-{label} 0 0 0 3", f"set-{label} 0 0"])
        else:
            preserved = int(not partial_write)
            rows.extend([f"add-{label} 1 1 0 2", f"set-{label} 1 {preserved}"])
    return rows + ["valid-set 0 21 22 1"]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("accept_bad_op", "partial_write", "reject_empty"):
        assert golden != expected(**{fault: True}), fault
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
    print(f"{config}: {len(golden)} GB10 rows; three wrong validation rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
