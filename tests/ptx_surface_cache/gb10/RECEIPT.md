# EMU-SURF-CACHE-OP-GB10-EVIDENCE-01: receipt (Emu Surface, 1 Jan 2027)

Evidence only: no translator or engine change, no coverage credit until Frontier Kernel & Math's translator entries land
(EMU-SURF-PTX-CACHE-OPERATORS-01-TRANSLATOR-HANDOFF in Shared/backlog/cuda-emulator.md).

## What it shows
On a GB10 every one of the 1,320 `suld.b`/`sust.b` spellings with a cache operator (`.ca .cg .cs .cv` for loads,
`.wb .cg .cs .wt` for stores; 5 geometries x 11 register shapes x 3 modes) loads and stores exactly the bytes of its
plain form, at every place of places.h (inside, after and before the row, below the last row, after the last layer or
slice) on 16-byte texels. The 50 `.trap` spellings of one b32 register (plain and each operator) fault with 700 at the
place after the row.

## Captures (through Shared/fleet-ops/gb10-probe/gb10-probe, gpuq gate, nvcc 13.5 sm_121)
| Run | gpuq job | exit | records | sha256 of the records (gpuq lines left out) |
|---|---|---|---|---|
| 1 | 3063 | 0 | 5,220 | b9ed582c11c704ea2c8b238158d184fd738003e0700795a576f74383ddd09753 |
| 2 | 3077 | 0 | 5,220 | b9ed582c11c704ea2c8b238158d184fd738003e0700795a576f74383ddd09753 |

Both runs: `probe bundle`, 50 trap children exit 0 with error 700, then 1,650 spellings. Byte-identical.
Cross-check: the 16-byte-texel rows of the earlier gpuq gate job 2855 (nvcc 13.5 sm_121a) pass the same comparator.
Row digests only are kept here (expected.txt); the raw logs stay with Emu Surface.

## Files
- `expected.txt`: 1,650 rows: spelling, its plain form, SHA-256 of its records.
- `compare.py`: `check expected.txt LOG` (every row equal to the GB10 and every cache-operator row equal to its plain row),
  `make LOG`, `selftest expected.txt LOG` (seeded controls).
- `probe.cu`, `gen.py`, `capture.cu.in`, `places.h`, `forms.inc`: the probe. `python3 gen.py DIR` writes capture.cu
  (sha256 8094ef52ced1a9abd89beee83c897ad70c95ce00540e2fa0c3e15ed39c3bab24) and forms.inc.

## Controls (compare.py selftest on run 1)
- one wrong byte in `suld.b.2d.cg.v2.b32.clamp` place 1: refused;
- the rows of `suld.b.3d.cg.v2.b32.clamp` given to the 2d spelling (swapped geometry): refused.
Run 2 passes `check` against the expected file made from run 1.

## For the translator tests (Frontier Kernel & Math)
Translate the asm of each form of forms.inc (capture.cu.in's `run` kernel), run it on emu::Surface bindings of 16-byte
texels (64-byte rows, 3 rows, 2 slices or layers; fill and places from places.h), print one record per spelling and place
as probe.cu does (`e=16 SPELLING place=P read=HEX|array=FNV64|error=CODE`), and pass the log to
`compare.py check expected.txt LOG`. A stopped `.trap` run stands for error=700. Emu Surface's staged
tests/surface_access_widths/consumer (branch surface-ptx-forms) prints this format from the engine side.

## Integrity
SHA256SUMS lists every file of this folder; the files are read-only.
