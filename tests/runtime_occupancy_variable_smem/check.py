# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys


def compare(expected, observed):
    if observed != expected:
        raise ValueError(f"expected GB10 occupancy {expected!r}, observed {observed!r}")


if __name__ == "__main__":
    wrong, nominal = Path(__file__).with_name("gb10.txt").read_bytes().splitlines(keepends=True)
    executable = sys.argv[1]
    result = subprocess.run([executable], check=True, capture_output=True)
    compare(nominal, result.stdout)
    control = subprocess.run([executable, "--wrong-size"], check=True, capture_output=True)
    compare(wrong, control.stdout)
    # Ignore the input label here so only the measured occupancy tuple can reject the control.
    try:
        compare(nominal.split(b": ", 1)[1], control.stdout.split(b": ", 1)[1])
    except ValueError as error:
        print(f"Wrong callback size rejected: {error}")
    else:
        sys.exit("Wrong callback size matched the nominal occupancy tuple")
