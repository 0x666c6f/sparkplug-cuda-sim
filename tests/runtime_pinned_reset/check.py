# SPDX-License-Identifier: Apache-2.0
"""Replay the same pinned-memory probe on a relocated CPU install."""

import difflib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(*, keep_output=False, clear_null_input=False, keep_pinned=False):
    lines = []
    for reset in ("runtime", "driver"):
        for flags in (0, 1, 0xFFFFFFFF):
            for has_input in (1, 0):
                error = int(flags != 0 or not has_input)
                clears = error and ((has_input and not keep_output) or
                                    (not has_input and clear_null_input))
                unchanged = error and not clears
                lines.append(f"map {flags} {has_input}: {error} {int(clears)} {int(unchanged)}\n")
        lines.append(f"{reset} reset: 0\n")
        lines.extend(["attributes: 0 1 0\n" if keep_pinned else "attributes: 0 0 -1\n"] * 3)
    return "".join(lines)


def check(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text()
    assert golden == expected(), "independent expectations disagree with GB10"
    for fault in ("keep_output", "clear_null_input", "keep_pinned"):
        assert golden != expected(**{fault: True}), fault

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        stage, package = work / "stage", work / "relocated package"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", stage],
                       check=True, stdout=subprocess.DEVNULL)
        stage.rename(package)
        archives = list(package.glob("lib*/libcuda_emulator_sim.a"))
        assert len(archives) == 1, archives
        probe = work / "probe"
        subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-I", package / "include/cuda-emulator/include",
                        HERE / "probe.cpp", archives[0], "-pthread", "-o", probe], check=True)
        observed = "".join(subprocess.check_output([probe, *args], text=True, timeout=30)
                           for args in ([], ["driver"]))
        if golden != observed:
            raise AssertionError("".join(difflib.unified_diff(
                golden.splitlines(True), observed.splitlines(True), fromfile="GB10", tofile=config)))
        print(f"{config} matched {len(golden.splitlines())} GB10 rows")


if __name__ == "__main__":
    check(*sys.argv[1:])
