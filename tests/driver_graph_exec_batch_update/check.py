# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(accept_resize=False, partial_write=False, mutate_source=False, lose_initial_write=False):
    installed = "21 0 0 0 22 0 0 0"
    partial = "77 0 0 0 22 0 0 0" if partial_write else installed
    return [
        "original 0 0 0 0 0 0 0 0 0" if lose_initial_write else "original 0 11 0 12 0 0 0 0 0",
        f"valid-copy 0 {installed}",
        "count 0 skipped" if accept_resize else f"count 1 {installed}",
        f"context 1 {installed}",
        f"late-type 1 {partial}",
        f"late-write-flags 1 {partial}",
        f"null-array 1 {installed}",
        "source 2 21 22 0" if mutate_source else "source 2 11 12 1",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("accept_resize", "partial_write", "mutate_source", "lose_initial_write"):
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
    print(f"{config}: {len(golden)} GB10 rows; four wrong launch or update rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
