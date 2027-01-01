#!/usr/bin/env python3
"""Comparator for the suld.b/sust.b cache-operator evidence (EMU-SURF-CACHE-OP-GB10-EVIDENCE-01).

A log is the output of probe.cu (or of any replay that prints the same records): one line per spelling and place,
    e=16 SPELLING place=P read=HEX | array=FNV64 | error=CODE
and any other line is ignored. A row is one spelling: the SHA-256 of its "place value" lines in place order.

    compare.py check expected.txt LOG   every row of expected.txt is in LOG with the same digest, and every spelling with a
                                        cache operator has the digest of its plain form in LOG too. Exit 0 on PASS.
    compare.py make LOG > expected.txt  the rows of a GB10 log (refused unless every cache-operator row equals its plain row)
    compare.py selftest expected.txt LOG
                                        seeded controls on LOG: one wrong byte, and the rows of one geometry given to another,
                                        must each be refused by check
"""
import hashlib
import re
import sys

CACHE = re.compile(r'^(su(?:ld|st)\.b\.(?:1d|2d|3d|a1d|a2d))\.(ca|cg|cs|cv|wb|wt)\.')
RECORD = re.compile(r'^e=16 (su(?:ld|st)\.b\.\S+) (place=\d) ((?:read|array|error)=\S*)$')


def plain(spelling):
    return CACHE.sub(r'\1.', spelling)


def rows(lines):
    out = {}
    for line in lines:
        m = RECORD.match(line.strip())
        if m:
            out.setdefault(m[1], []).append(f'{m[2]} {m[3]}')
    return {s: hashlib.sha256('\n'.join(sorted(v)).encode()).hexdigest() for s, v in out.items()}


def expected(path):
    table = {}
    for line in open(path):
        if line.startswith('#') or not line.strip():
            continue
        spelling, base, digest = line.split()
        table[spelling] = (base, digest)
    return table


def check(table, got):
    """A list of the differences; empty on PASS."""
    bad = []
    for spelling, (base, digest) in table.items():
        if got.get(spelling) != digest:
            bad.append(f'{spelling}: {got.get(spelling, "missing")} where the GB10 gave {digest}')
        elif base != spelling and got.get(base) != got[spelling]:
            bad.append(f'{spelling}: differs from its plain form {base}')
    return bad


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('check', 'make', 'selftest'):
        sys.exit(__doc__)
    if sys.argv[1] == 'make':
        got = rows(open(sys.argv[2]))
        cached = [s for s in got if plain(s) != s]
        wrong = [s for s in cached if got.get(plain(s)) != got[s]]
        if len(got) != 1650 or len(cached) != 1320 or wrong:
            sys.exit(f'refused: {len(got)} rows, {len(cached)} with a cache operator, {len(wrong)} unlike their plain form')
        print('# spelling, its plain form, SHA-256 of its records (compare.py). GB10 gpuq jobs in RECEIPT.md, two identical runs.')
        for s in sorted(got):
            print(s, plain(s), got[s])
        return
    table = expected(sys.argv[2])
    lines = open(sys.argv[3]).read().splitlines()
    if sys.argv[1] == 'check':
        bad = check(table, rows(lines))
        if bad:
            sys.exit(f'FAIL {len(bad)} rows:\n' + '\n'.join(bad[:20]))
        cached = sum(1 for s, (b, _) in table.items() if b != s)
        print(f'PASS: {len(table)} rows equal the GB10, and all {cached} cache-operator spellings equal their plain form')
        return
    # selftest
    if check(table, rows(lines)):
        sys.exit('FAIL the log itself does not pass')
    victim = 'suld.b.2d.cg.v2.b32.clamp'
    damaged = []
    for line in lines:  # one wrong byte in one record of one cache-operator spelling
        if line.startswith(f'e=16 {victim} place=1 read='):
            head, value = line.rsplit('=', 1)
            line = f'{head}={"0" if value[0] != "0" else "1"}{value[1:]}'
        damaged.append(line)
    swapped = []
    for line in lines:  # the rows of the 3d spelling given to the 2d one
        m = RECORD.match(line.strip())
        if m and m[1] == victim:
            continue
        swapped.append(line)
        if m and m[1] == victim.replace('.2d.', '.3d.'):
            swapped.append(line.replace('.3d.', '.2d.', 1))
    for name, log in (('one wrong byte', damaged), ('a swapped geometry', swapped)):
        if not check(table, rows(log)):
            sys.exit(f'FAIL the control with {name} was not refused')
    print('selftest PASS: the controls with one wrong byte and with a swapped geometry are refused')


if __name__ == '__main__':
    main()
