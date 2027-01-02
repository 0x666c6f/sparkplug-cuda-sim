# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, clear_allocation_output=False, mutate_on_rejection=False):
    context_kept = int(not attach)
    return [
        "alloc-other 0 1 0 0 0 0",
        "free-other 0 1 0 0",
        f"alloc-wrong-dep 1 {context_kept} 1 0 {int(not clear_allocation_output)} {int(clear_allocation_output)}",
        "alloc-zero-size 1 1 1 0 1 0",
        f"alloc-after-errors 0 {context_kept} 0 0 0 0",
        f"free-wrong-dep 1 {context_kept} 1 0",
        f"free-interior 1 {context_kept} 1 0",
        "free-null-address 1 1 1 0",
        f"free-after-errors 0 {context_kept} 0 0",
        f"free-duplicate 1 {context_kept} 1 0",
        "graph 6 1 1" if mutate_on_rejection else "graph 5 1 1",
    ]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "clear_allocation_output", "mutate_on_rejection"):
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
