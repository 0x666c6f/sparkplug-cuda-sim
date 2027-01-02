# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, clear_on_error=False, lose_value=False):
    context_kept = int(not attach)
    arrays = int(not lose_value)
    error = "1 0 0 0 0" if clear_on_error else "1 73 1 0 1"
    cases = [
        f"no-context 0 0 {arrays} {arrays} 0 {context_kept}",
        f"wrong-type {error} {context_kept}",
        "null-node 1 73 1 0 1 1",
        "null-output 1 73 1 0 1 1",
        f"after-errors 0 0 {arrays} {arrays} 0 {context_kept}",
    ]
    return ["signal-other 0 0 1 1 0 1", "wait-other 0 0 1 1 0 1", *cases, *cases]


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "clear_on_error", "lose_value"):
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
