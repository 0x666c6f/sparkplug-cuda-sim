# Cache operators and the order of modifiers of `suld.b` and `sust.b`

ptxas 13.5 takes a cache operator on `suld.b` (`.ca`, `.cg`, `.cs`, `.cv`) and `sust.b` (`.wb`, `.cg`, `.cs`, `.wt`) for an `sm_121a`. It takes
the modifiers after `suld.b` or `sust.b` in any order, each kind once, and needs the mode. The translator took only the
plain forms in one order.

On a GB10 a cache operator never changes a byte: Emu Surface's gate jobs 2847 and 2855 compared 1,034 places with 5 spellings each, and all were equal. The
50 `.trap` places outside the row fault with 700 for each operator. In the SASS an operator changes the scope of the access (`STRONG.SM`, `STRONG.SYS`),
that is, when other threads see it. The emulator's accesses are seen at once, which either scope allows. The order of the modifiers changes nothing
in the SASS.

| Part | What it holds |
|---|---|
| `replay` | The 420 `suld.b`/`sust.b` statements of [tests/ptx_surface](../ptx_surface/README.md), built four times: each with one operator per build (`.ca`/`.wb`, `.cg`/`.cg`, `.cs`/`.cs`, `.cv`/`.wt`) and its modifiers in another order. Every build gives the GB10's digests of the C++ surface test |
| `gb10` | [gb10/](gb10/RECEIPT.md) is Emu Surface's sealed GB10 evidence of all 1,650 spellings on 16-byte texels (EMU-SURF-CACHE-OP-GB10-EVIDENCE-01, gpuq 3063 and 3077, byte-identical; SHA256SUMS checked). Its own `gen.py` writes the asm statements the GB10 ran. [replay.cpp](replay.cpp) runs them through the translator on `emu::Surface` bindings with its fill and places, and its `compare.py` checks the records. Today these are the 300 rows of 16-byte accesses (240 with a cache operator, each equal to its plain form), the ones main's engine runs on 16-byte texels. When Emu Surface's EMU-SURF-ACCESS-WIDTHS-01 lands, `SIZES` in check.py takes all 1,650 |
| `statements` | [ptxas.txt](ptxas.txt) (from [matrix.py](matrix.py)): 3,284 spellings. These are each combination with each operator, every order for 8 of them, and neighbours with an operator of the other instruction, `.lu`, two of a kind, no mode, `.v8` or `.b128`. The translator takes the 2,218 that ptxas takes, and refuses the 1,066 that it refuses |
| `orders` | For each of the 1,650 sets of modifiers that ptxas takes, every order has the same SASS |
| `faults` | Four changes of the translator are caught: every mode read as `.clamp` (`replay`), every mode read as `.zero` (`gb10`), a store operator taken on a load, and one kind of modifier taken twice (`statements`) |

```sh
python3 tests/ptx_surface_cache/matrix.py tests/ptx_surface_cache/ptxas.txt
```
