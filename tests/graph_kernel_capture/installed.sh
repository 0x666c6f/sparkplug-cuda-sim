#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG   Installs the package, builds replay.cpp against the relocated copy and compares its
# lines with gb10.txt (GPU gate 3073). Three lines need the launch entry's own capture call and are left out (README.md).
set -euo pipefail
build=$(realpath "$1")
config=$2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
skip='^(null function|not a kernel|other stream):'
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/replay.cpp" -o "$work/replay.o"
for symbol in 'emu::rt::capture_kernel(' 'emu::rt::register_kernel(' 'emu::rt::capture_refused_launch(' cudaGraphInstantiate cudaGraphLaunch \
    cudaGraphKernelNodeGetParams cudaGraphKernelNodeSetParams cudaGraphExecKernelNodeSetParams cudaGraphClone; do
  nm -uC "$work/replay.o" | grep -qF -- " $symbol" || { echo "replay.o does not call $symbol" >&2; exit 1; }
done
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
grep -Ev "$skip" "$here/gb10.txt" > "$work/expected.txt"
test "$(wc -l < "$work/expected.txt")" -eq 35
"$work/replay" > "$work/all.txt"
grep -Ev "$skip" "$work/all.txt" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/replay" --wrong 2> /dev/null | grep -Ev "$skip" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the wrong control (launches that skip the capture call) was not detected" >&2
  exit 1
fi
python3 -IB "$here/check.py" "$here/gb10.txt"
echo "$config: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs"
