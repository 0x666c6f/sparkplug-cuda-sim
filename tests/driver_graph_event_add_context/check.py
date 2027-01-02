# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, clear_on_error=False, mutate_on_rejection=False):
    context_kept = int(not attach)
    error = f"1 {int(not clear_on_error)} {int(clear_on_error)} {context_kept}"
    rows = []
    for count in (3, 5):
        rows.extend([
            "other-context 0 0 0 1",
            f"wrong-dependency {error}",
            f"null-graph {error}",
            "null-event 1 1 0 1",
            "null-output 1 1 0 1",
            f"after-errors 0 0 0 {context_kept}",
            f"graph {count + int(mutate_on_rejection)} 1 1",
        ])
    return rows


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert golden == expected()
    for fault in ("attach", "clear_on_error", "mutate_on_rejection"):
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
