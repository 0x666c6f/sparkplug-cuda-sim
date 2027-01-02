# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, partial_error_write=False, lose_replacement=False):
    context_kept = int(not attach)
    new_callback_kept = int(not partial_error_write)
    return [
        "other-context 0 1 0 0 1 1",
        f"wrong-kind 1 {context_kept} 0 0 1 1",
        f"null-function 1 1 0 0 {new_callback_kept} 1",
        "null-params 1 1 0 0 1 1",
        "null-node 1 1 0 0 1 1",
        f"no-context 0 {context_kept} {int(not lose_replacement)} 1 0 0",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "partial_error_write", "lose_replacement"):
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
    print(f"{config}: {len(golden)} GB10 rows; three wrong query rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
