# SPDX-License-Identifier: Apache-2.0
"""Replay Driver graph-node query checks from a relocated installation."""
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent


def expected(attach=False, leave_tail=False, accept_zero=False):
    context_kept = int(not attach)
    roots = "ACSSS" if leave_tail else "AC000"
    expected_rows = [f"other-context 0 2 {roots} 1"]
    for count, members in ((3, "ABC"), (2, "AC")):
        expected_rows.extend([
            f"count 0 {count} SSSSS {context_kept}",
            f"oversized 0 {count} {members + ('S' if leave_tail else '0') * (5-count)} {context_kept}",
            f"short 0 1 XSSSS {context_kept}",
            f"zero {int(not accept_zero)} 0 SSSSS 1",
            f"empty 0 0 {'SSSSS' if leave_tail else '00000'} {context_kept}",
            "null-graph 1 5 SSSSS 1",
            "null-count 1 5 SSSSS 1",
        ])
    return expected_rows


def normalize(rows):
    # CUDA specifies membership, not the order of the enumeration.
    normalized = []
    for index, row in enumerate(rows):
        label, status, count, slots, context = row.split()
        if label in ("other-context", "oversized"):
            n = int(count)
            slots = "".join(sorted(slots[:n])) + slots[n:]
        if label == "short":
            eligible = "ABC" if index < 8 else "AC"
            if slots[0] in eligible:
                slots = "X" + slots[1:]
        normalized.append(" ".join((label, status, count, slots, context)))
    return normalized


def main(build, config, compiler):
    golden = (HERE / "gb10.txt").read_text().splitlines()
    assert normalize(golden) == expected()
    for fault in ("attach", "leave_tail", "accept_zero"):
        assert normalize(golden) != expected(**{fault: True}), fault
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
        assert normalize(run.stdout.splitlines()) == normalize(golden), (run.stdout, golden)
    print(f"{config}: {len(golden)} GB10 rows; three wrong query rules rejected")


if __name__ == "__main__":
    main(*sys.argv[1:])
