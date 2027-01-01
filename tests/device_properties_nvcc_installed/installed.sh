#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG   Installs the package to a relocated folder and builds the unchanged GB10 probe of tests/device_queries
# with nothing but `-include nvcc.h`, as unchanged host code is built. Its checker compares the probe with the GB10 record and seeds three faults.
set -euo pipefail
build=$(realpath "$1")
config=$2
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
headers="$prefix/include/cuda-emulator"
# The forced include must bring in the public CUDA declaration and archive entry point.
build_consumer() {
  local source=$1 output=$2
  c++ -std=c++17 -I"$headers" -I"$headers/include" -include nvcc.h -c "$source" -o "$output.o"
  nm -u "$output.o" > "$output.symbols"
  grep -Eq '[[:space:]]U cudaGetDeviceProperties$' "$output.symbols"
  c++ "$output.o" "$archive" -pthread -o "$output"
}
build_consumer "$root/tests/device_queries/probe.cpp" "$work/probe"
python3 -IB "$root/tests/device_queries/check.py" "$work/probe"

build_consumer "$here/guards.cpp" "$work/guards"
"$work/guards"
before_status=0
"$work/guards" --write-before || before_status=$?
test "$before_status" = 4
after_status=0
"$work/guards" --write-after || after_status=$?
test "$after_status" = 5
echo "$config: nvcc.h-only GB10 replay passed; both adjacent guard mutations caught"
