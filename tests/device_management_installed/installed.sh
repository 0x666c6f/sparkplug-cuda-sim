#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG SECTION   Installs the package, builds the replays against it and compares SECTION with GB10 gates 2405 and 2410.
set -euo pipefail
build=$(realpath "$1")
config=$2
section=$3
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
program=replay
case "$section" in
  ordinals) pattern='^(set device |then get device|get device null)' ;;
  defaults) pattern='^(initial|after reset) (limit|cache)' ;;
  roundtrip) pattern='^(set limit |get limit null)' ;;
  cache) pattern='^(set cache |then cache|get cache null)' ;;
  reset) pattern='^(reset:|after reset get device)' ;;
  priority) pattern='^(priority |device count|count )' ;;
  # The heap sizes of 2^40, 2^63 and 2^63 - 1 are cut to the free memory of the GB10 at the time: not compared.
  bounds) program=bounds-replay; pattern='^(largest |stack |persisting L2 |limit [01] |limit 2 1844674407370955)' ;;
  *) echo "unknown section $section" >&2; exit 2 ;;
esac
record=$here/gb10.txt
[[ $program == bounds-replay ]] && record=$here/gb10-bounds.txt
grep -E "$pattern" "$record" > "$work/expected.txt"
test -s "$work/expected.txt"
prefix="$work/relocated package"
cmake --install "$build" --config "$config" --prefix "$work/staging" > "$work/install.log"
mv "$work/staging" "$prefix"
python3 -IB "$root/tools/check_core.py" --package "$prefix" > /dev/null
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
include="$prefix/include/cuda-emulator"
c++ -std=c++17 -I"$include" -I"$include/include" -c "$here/$program.cpp" -o "$work/replay.o"
c++ "$work/replay.o" "$archive" -pthread -o "$work/replay"
"$work/replay" | grep -E "$pattern" > "$work/observed.txt"
diff -u "$work/expected.txt" "$work/observed.txt"
"$work/replay" --wrong | grep -E "$pattern" > "$work/wrong.txt" || true
if cmp -s "$work/expected.txt" "$work/wrong.txt"; then
  echo "the wrong control was not detected in $section" >&2
  exit 1
fi
echo "$config $section: $(wc -l < "$work/expected.txt") GB10 lines matched, the wrong control differs"
