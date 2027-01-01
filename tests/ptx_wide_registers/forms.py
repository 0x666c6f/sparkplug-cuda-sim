# SPDX-License-Identifier: Apache-2.0
"""The spellings of this test: every cache-operator, .nc and L2 hint spelling of tests/ptx_cop_types and
tests/ptx_global_hints whose elements are 32-bit integers (.b32, .u32, .s32), each lane in a 64-bit register.
Those tests put such elements only in 32-bit registers."""
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _scope(name):
    folder = HERE.parent / name
    sys.path.insert(0, str(folder))
    try:
        spec = importlib.util.spec_from_file_location(f'{name}_forms', folder / 'forms.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return list(module.scope())
    finally:
        sys.path.pop(0)


def candidates():
    """Every 32-bit integer spelling of the two tests, in their order, without repeats."""
    out = []
    for name in ('ptx_cop_types', 'ptx_global_hints'):
        out += [s for s in _scope(name) if re.search(r'\.(?:v\d\.)?[bus]32$', s)]
    return list(dict.fromkeys(out))


def lanes(spelling):
    m = re.search(r'\.v(\d)\.', spelling)
    return int(m[1]) if m else 1


def signed(spelling):
    return spelling.endswith('.s32')


def hinted(spelling):
    return '.L2::cache_hint' in spelling

ORDERED = ('ld.relaxed.', 'ld.acquire.', 'st.relaxed.', 'st.release.')  # memory-order lowering: SIMT's handoff


def refused():
    return [l for l in (HERE / 'refused.txt').read_text().splitlines() if l and not l.startswith('#')]


def ptxas_defect(spelling):
    """ptxas 13.5 stops with an internal compiler error (C7907) on a .v8 load of 32-bit elements into 64-bit
    registers once its results are used, at -O0 and -O3, with or without a cache operator; so no GB10 row exists."""
    return spelling.startswith('ld.') and lanes(spelling) == 8


def scope():
    """The spellings whose bytes this test holds to the GB10."""
    out = set(refused())
    return [s for s in candidates() if not s.startswith(ORDERED) and s not in out and not ptxas_defect(s)]
