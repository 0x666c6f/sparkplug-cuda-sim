#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Translate marked inline PTX in GNU C++ -E -P output. See docs/INLINE_PTX.md.

The C++ preprocessor selects the active architecture, expands macros (including
constraints), and marks asm after ptx_traps.h. Only parse the asm interface,
never the C++ inside an operand. Each template is one transaction: check *all*
instructions before emitting any expression, memory access or output store.
"""
import argparse
import collections
import dataclasses
import json
import pathlib
import re
import struct
import sys


class Refuse(ValueError):
    """The statement has no translation in the supported grammar."""


def require(ok, message):
    if not ok:
        raise Refuse(message)


# Group C++ literals and identifiers so that even a raw literal containing a
# marker or a right parenthesis cannot start or finish an asm. Input is already
# preprocessed, with comments removed and line continuations spliced by GCC.
MARKER = 'cuda_emu_ptx_asm'
START = 'cuda_emu_ptx_translation_required'
ASM = {'asm', '__asm', '__asm__'}
# GCC's line markers (`# 149 "file" 3`) stand on lines of their own. Without -P they also appear inside an asm
# statement that a macro of a system header writes. They are one token each, so that they never look like C++.
LINE_MARKER = re.compile(r'# (\d+) ("(?:[^"\\]|\\.)*")((?: \d)*)')
TOKEN = re.compile(
    r'(?<![^\n])# \d+ "(?:[^"\\\n]|\\.)*"(?: \d)*(?=\n|$)'
    r'|(?:u8|[uUL])?R"(?P<tag>[^ ()\\\t\r\n]{0,16})\(.*?\)(?P=tag)"'
    r'|"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''
    r'|[a-zA-Z_$]\w*|\d[\w\']*|\S', re.S)


class Asm:
    """Cursor over the outer syntax, starting just after the asm marker."""

    def __init__(self, source, tokens):
        self.source = source
        self.tokens = tokens
        self.markers = []
        self.advance()
        self.volatile = self.text in ('volatile', '__volatile__', '__volatile')
        if self.volatile:
            self.advance()
        self.expect('(')
        parts = []
        while self.text.startswith(('"', 'R"')):
            literal = self.text
            if literal.startswith('R"'):
                start = literal.index('(')
                parts.append(literal[start+1:-start])
            else:
                # Reject escapes such as octal or hex instead of guessing at
                # C++ literal semantics. Three of these become PTX whitespace.
                require(not re.search(r'\\(?![nrt"])', literal), 'unsupported escape in ' + literal)
                parts.append(re.sub(r'\\[nrt"]', lambda m: {'n': '\n', 'r': '\r', 't': '\t', '"': '"'}[m[0][1]], literal[1:-1]))
            self.advance()
        require(parts, 'expected a literal PTX template')
        self.template = ''.join(parts)
        self.operands = []
        self.memory = False

    def advance(self):
        while True:
            self.token = next(self.tokens, None)
            require(self.token is not None, 'incomplete inline asm')
            self.text = self.token[0]
            if not LINE_MARKER.fullmatch(self.text):
                return
            self.markers.append(self.token)

    def expect(self, token):
        require(self.text == token, 'expected ' + token + ', got ' + self.text)
        self.advance()

    def expression(self):
        start = self.token.end()
        self.expect('(')
        depth = 1
        while True:
            require(self.text != MARKER and self.text not in ASM, 'nested asm in an operand')
            depth += (self.text == '(') - (self.text == ')')
            if not depth:
                value = re.sub(r'(?m)^# \d+ "(?:[^"\\\n]|\\.)*"(?: \d)*$', ' ', self.source[start:self.token.start()]).strip()
                require(value, 'empty C++ operand')
                self.advance()
                return value
            self.advance()

    def parse_operands(self):
        for field in ('out', 'in', 'clobber'):
            if self.text != ':':
                break
            self.advance()
            if self.text in (')', ':'):
                continue
            while True:
                spec = self.text
                self.advance()
                # Macro-expanded constraints may concatenate e.g. "=" "h".
                while spec.startswith('"') and self.text.startswith('"'):
                    spec = spec[:-1] + self.text[1:]
                    self.advance()
                if field == 'clobber':
                    require(spec == '"memory"' and not self.memory, 'unexpected clobber ' + spec)
                    self.memory = True
                else:
                    require(re.fullmatch(r'"[=+][hrlfdq]"' if field == 'out' else r'"[hrlfdqn]"', spec),
                            'unsupported ' + field + ' constraint ' + spec)
                    self.operands.append((spec[1:-1], self.expression()))
                if self.text != ',':
                    break
                self.advance()
        require(self.text == ')', 'expected end of asm, got ' + self.text)
        return self.token.end()


OPERAND = re.compile(r'\s*(\{[^{}]*\}(?:\s*\|\s*%?\w+)?|\[[^\[\]]*\]|[^\s,{}\[\]]+)\s*(,|$)')


def operands(text):
    """Top-level PTX operands. Braces and brackets are significant."""
    result = []
    pos = 0
    while pos < len(text):
        m = OPERAND.match(text, pos)
        require(m and not (m[2] and m.end() == len(text)), 'malformed operand list')
        result.append(m[1])
        pos = m.end()
    return result


@dataclasses.dataclass
class Register:
    kind: str
    name: str
    readable: bool
    writable: bool
    written: bool = False


# Full register names in a GNU extended asm have a doubled percent.
SPECIAL = {'%%' + name + '.' + d: '::emu::B.' + field + '.' + d
           for name, field in [('tid', 'cur->tid'), ('ntid', 'dims'), ('ctaid', 'idx'), ('nctaid', 'grid')]
           for d in 'xyz'}
SPECIAL.update({f'%%{name}.{d}': f'::emu::bulk::here().{field}.{d}' for name, field in [
    ('clusterid', 'index'), ('nclusterid', 'grid'), ('cluster_ctaid', 'block'), ('cluster_nctaid', 'dims')] for d in 'xyz'})
SPECIAL.update({'%%cluster_ctarank': '::emu::bulk::here().rank', '%%cluster_nctarank': '::emu::bulk::here().size',
                '%%nwarpid': '48u',  # as on a GB10, whatever the launch
                '%%warpid': '::emu::ptx::sreg::warp_id()',
                '%%smid': '::emu::ptx::sreg::sm_id()',
                '%%globaltimer_lo': '::emu::ptx::sreg::global_timer_lo()',
                '%%globaltimer_hi': '::emu::ptx::sreg::global_timer_hi()',
                '%%tid.w': '0u', '%%ntid.w': '0u', '%%ctaid.w': '0u', '%%nctaid.w': '0u',
                '%%clock': '::uint32_t(::emu::clock_cycles())', '%%clock_hi': '::uint32_t(::emu::clock_cycles() >> 32)',
                '%%dynamic_smem_size': '::uint32_t(::emu::B.sm_size)'})
SPECIAL.update({f'%%envreg{i}': f'::emu::ptx::sreg::envreg({i}u)' for i in range(32)})
SPECIAL.update({f'%%pm{i}': f'::emu::ptx::sreg::pm32({i}u)' for i in range(8)})
SPECIAL64 = {
    '%%clock64': '::emu::clock_cycles()',
    '%%gridid': '::emu::ptx::sreg::grid_id()',
    '%%globaltimer': '::emu::ptx::sreg::global_timer()',
    '%%current_graph_exec': '::emu::ptx::sreg::current_graph_exec()',
}
SPECIAL64.update({f'%%pm{i}_64': f'::emu::ptx::sreg::pm64({i}u)' for i in range(8)})
LANE = '::emu::ptx::lane_id()'
SPECIAL['%%laneid'] = LANE
SPECIAL.update({'%%lanemask_' + name: expr for name, expr in [
    ('eq', f'(1u << {LANE})'), ('lt', f'((1u << {LANE}) - 1u)'),
    ('le', f'(~0u >> (31u - {LANE}))'), ('ge', f'(~0u << {LANE})'),
    ('gt', f'~(~0u >> (31u - {LANE}))')]})
REDUX = {f'redux.sync.{name}.{ty}': f'{name}_{ty}'
         for names, types in [(('add', 'min', 'max'), ('s32', 'u32')), (('and', 'or', 'xor'), ('b32',))]
         for name in names for ty in types}
SHUFFLE = {f'shfl.sync.{name}.b32': name for name in ('idx', 'up', 'down', 'bfly')}
VOTE = {f'vote.sync.{mode}.pred': mode for mode in ('any', 'all', 'uni')}
VOTE['vote.sync.ballot.b32'] = 'ballot'
MATCH = {f'match.{mode}.sync.b{width}': (mode, kind) for mode in ('all', 'any')
         for width, kind in [(32, 'r'), (64, 'l')]}
WARP = set(REDUX) | set(SHUFFLE) | set(VOTE) | set(MATCH) | {
    'mov.u32', 'setp.ne.u32', 'selp.u32', 'selp.b32', 'activemask.b32', 'bar.warp.sync'}


TYPES = dict(p='bool', b='::uint8_t', h='::uint16_t', r='::uint32_t', l='::uint64_t', f='float', d='double')
LOCAL = {'.pred': 'p', '.b8': 'b', '.b16': 'h', '.b32': 'r', '.b64': 'l', '.f32': 'f', '.f64': 'd',
         **{f'.{sign}{bits}': kind for bits, kind in ((8, 'b'), (16, 'h'), (32, 'r'), (64, 'l')) for sign in 'us'}}
# Output register, then source registers. Arguments stay in PTX order.
SCALAR = {
    'ex2.approx.ftz.f32': ('ff', '::emu::ptx::measured<0>'),
    'rcp.approx.ftz.f32': ('ff', '::emu::ptx::measured<1>'),
    'rsqrt.approx.ftz.f32': ('ff', '::emu::ptx::measured<2>'),
    'cvt.rn.f16x2.f32': ('rff', '::emu::ptx::half_pair'),
    'cvt.rn.bf16x2.f32': ('rff', '::emu::bf16x2_rn'),
    'add.rn.bf16x2': ('rrr', '::emu::add_rn_bf16x2'),
    'cvt.rn.satfinite.e4m3x2.f32': ('hff', '::emu::ptx::e4m3_pair'),
    'cvt.rn.f16x2.e4m3x2': ('rh', '::emu::cvt_rn_f16x2_e4m3x2'),
    'cvt.rn.relu.f16x2.e4m3x2': ('rh', '::emu::ptx::fp8_pair_relu<false>'),
    'cvt.rn.f16x2.e5m2x2': ('rh', '::emu::cvt_rn_f16x2_e5m2x2'),
    'cvt.rn.relu.f16x2.e5m2x2': ('rh', '::emu::ptx::fp8_pair_relu<true>'),
    'cvt.rn.f16x2.e2m1x2': ('rb', '::emu::cvt_rn_f16x2_e2m1x2'),
    'cvt.rn.satfinite.e4m3x2.f16x2': ('hr', '::emu::cvt_rn_satfinite_e4m3x2_f16x2'),
    'cvt.rn.satfinite.relu.e4m3x2.f16x2': ('hr', '::emu::ptx::fp8_pair_narrow_relu<false>'),
    'cvt.rn.satfinite.e5m2x2.f16x2': ('hr', '::emu::cvt_rn_satfinite_e5m2x2_f16x2'),
    'cvt.rn.satfinite.relu.e5m2x2.f16x2': ('hr', '::emu::ptx::fp8_pair_narrow_relu<true>'),
    'cvt.u8.u32': ('br', '::uint8_t'),
    'cvt.u32.u16': ('rh', '::uint32_t'),
    'cvt.u32.u8': ('rb', '::uint32_t'),
}
# TF32 operands hold binary32-layout bits. The assembler permits ReLU for
# nearest-even and toward-zero, and finite saturation for all three modes.
for rnd, mode in (('rn', 'even'), ('rna', 'away'), ('rz', 'zero')):
    for sat in ('', '.satfinite'):
        for relu in (('',) if rnd == 'rna' else ('', '.relu')):
            flags = f'{str(bool(sat)).lower()}, {str(bool(relu)).lower()}'
            SCALAR[f'cvt.{rnd}{sat}{relu}.tf32.f32'] = (
                'rf', f'::emu::ptx::tf32_narrow<::emu::ptx::Tf32Round::{mode}, {flags}>')


# Two- and three-source FP32 forms share a mnemonic. Keep arity in
# the key so the absolute and XOR-sign modifiers cannot be interchanged.
EXTREMA = {}
for op in ('min', 'max'):
    EXTREMA[op + '.f64', 3] = ('d', 52, False, False, False)
    for suffix, reg, frac in [('f16', 'h', 10), ('f16x2', 'r', 10), ('bf16', 'h', 7),
                              ('bf16x2', 'r', 7), ('f32', 'f', 23)]:
        for ftz in (('',) if frac == 7 else ('', '.ftz')):
            for nan in ('', '.NaN'):
                prefix = op + ftz + nan
                for xor in ('', '.xorsign.abs'):
                    EXTREMA[f'{prefix}{xor}.{suffix}', 3] = (reg, frac, bool(ftz), bool(nan), bool(xor))
                if suffix == 'f32':
                    for magnitude in ('', '.abs'):
                        EXTREMA[f'{prefix}{magnitude}.f32', 4] = (reg, frac, bool(ftz), bool(nan), bool(magnitude))




# The three original FTZ bindings remain in SCALAR. Only the precise
# grammar listed here can dispatch. In particular .2pi requires .ftz.
# Round FP16 or BF16 to an integer value within the original format.
for kind, bf in (('f16', 'false'), ('bf16', 'true')):
    modifiers = (('', 'false'), ('.sat', 'true')) if kind == 'f16' else (('', 'false'),)
    for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
        for suffix, sat in modifiers:
            op = f'cvt.{ptx}{suffix}.{kind}.{kind}'
            fn = f'::emu::ptx::round_short_integral<{bf}, ::emu::rounding::{mode}, {sat}>'
            SCALAR[op] = ('hh', fn)


# The signed and unsigned wrapping forms have the same encoded result.
for _wrap_sign in ('s', 'u'):
    SCALAR[f'add.{_wrap_sign}8x4'] = ('rrr', '::emu::ptx::packed_wrap<8, false>')
    SCALAR[f'add.{_wrap_sign}16x2'] = ('rrr', '::emu::ptx::packed_wrap<16, false>')
    SCALAR[f'sub.{_wrap_sign}8x4'] = ('rrr', '::emu::ptx::packed_wrap<8, true>')
SCALAR['neg.s8x4'] = ('rr', '::emu::ptx::packed_negate_s8')


def approximate_ops():
    prefix = '::emu::ptx::approx::'
    ops = {
        'ex2.approx.f32': ('ff', 'power'),
        'tanh.approx.f32': ('ff', 'hyperbolic'),
        'rcp.approx.f32': ('ff', 'reciprocal'),
        'rsqrt.approx.f32': ('ff', 'inverse'),
        'rsqrt.approx.f64': ('dd', 'refined'),
        'rsqrt.approx.ftz.f64': ('dd', 'coarse<true>'),
        'rcp.approx.ftz.f64': ('dd', 'coarse<false>'),
    }
    for ftz, flush in (('', 'false'), ('.ftz', 'true')):
        ops[f'sqrt.approx{ftz}.f32'] = ('ff', f'root<{flush}>')
        ops[f'lg2.approx{ftz}.f32'] = ('ff', f'logarithm<{flush}>')
        for mode, full in (('approx', 'false'), ('full', 'true')):
            ops[f'div.{mode}{ftz}.f32'] = ('fff', f'quotient<{full}, {flush}>')
    for op, cosine in (('sin', 'false'), ('cos', 'true')):
        for suffix, turns in (('', 'false'), ('.ftz', 'false'), ('.2pi.ftz', 'true')):
            ops[f'{op}.approx{suffix}.f32'] = ('ff', f'wave<{cosine}, {turns}>')
    for dtype, bf in (('f16', 'false'), ('bf16', 'true')):
        for op, hyper in (('tanh', 'true'), ('ex2', 'false')):
            ftz = '.ftz' if op == 'ex2' and dtype == 'bf16' else ''
            name = f'{op}.approx{ftz}.{dtype}'
            ops[name] = ('hh', f'half<{bf}, {hyper}>')
            ops[name + 'x2'] = ('rr', f'pair<{bf}, {hyper}>')
    return {name: (sig, prefix + fn) for name, (sig, fn) in ops.items()}


SCALAR.update(approximate_ops())

for dtype, exponent, fraction, source in (
        ('e2m1x2', 2, 1, 'b'), ('e2m3x2', 2, 3, 'h'), ('e3m2x2', 3, 2, 'h'),
        ('e4m3x2', 4, 3, 'h'), ('e5m2x2', 5, 2, 'h')):
    for relu_modifier, relu in (('', 'false'), ('.relu', 'true')):
        for sat_modifier, sat in (('', 'false'), ('.satfinite', 'true')):
            SCALAR[f'cvt.rn{relu_modifier}{sat_modifier}.bf16x2.{dtype}'] = (
                'r' + source, f'::emu::ptx::expand_to_bf16_pair<{exponent}, {fraction}, {relu}, {sat}>')

MMA = {
    'mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32': ('f', 'mma_fp16'),
    'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32': ('f', 'mma_k16<8, 7>'),
    'mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32': ('r', 'mma_s8'),
    'mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32': ('r', 'mma_u8s8'),
    'mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32': ('r', 'mma_u4s4'),
    'mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0':
        ('f', 'mma_gb10::e4m3<>'),
}
MATRIX = {'ldmatrix.sync.aligned.m8n8.x2.shared.b16': 2, 'ldmatrix.sync.aligned.m8n8.x4.shared.b16': 4}

# Direct integer-to-BF16 rounding for the two wide register classes.
for source, reg, ctype in (('s32', 'r', '::int32_t'), ('u32', 'r', '::uint32_t'),
                           ('s64', 'l', '::int64_t'), ('u64', 'l', '::uint64_t')):
    for ptx, mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
        op = f'cvt.{ptx}.bf16.{source}'
        SCALAR[op] = ('h' + reg, f'::emu::ptx::wide_int_to_bfloat<{ctype}, ::emu::rounding::{mode}>')


def tensor_names():
    """The matrix products and row instructions of an sm_121a, as emu/mma_forms.h spells them."""
    f8, f4 = ['e4m3', 'e5m2'], ['e4m3', 'e5m2', 'e3m2', 'e2m3', 'e2m1']
    halves, whole = ['f16', 'f32'], [(['u8', 's8'], 8), (['u4', 's4'], 16)]
    pairs = lambda types: [(a, b) for a in types for b in types]

    def name(k, types, op='', more='', end='', m=16, layout='row.col'):
        return f'mma{op}.sync.aligned.m{m}n8k{k}.{layout}{more}.{types}{end}'

    for layout in ('row.row', 'row.col', 'col.row', 'col.col'):
        for types in ('f16.f16.f16.f16', 'f32.f16.f16.f16', 'f32.f16.f16.f32'):
            yield name(4, types, m=8, layout=layout)
    for k, t in [(8, 'bf16'), (16, 'bf16'), (4, 'tf32'), (8, 'tf32')]:
        yield name(k, f'f32.{t}.{t}.f32')
    for t in halves:
        yield from (name(k, f'{t}.f16.f16.{t}') for k in (8, 16))
        yield from (name(k, f'{t}.{a}.{b}.{t}') for k in (16, 32) for a, b in pairs(f8))
        yield from (name(k, f'{t}.{a}.{b}.{t}', more='.kind::f8f6f4') for k, few in ((16, f8), (32, f4)) for a, b in pairs(few))
    for m, k in [(8, 4), (16, 4), (16, 8), (16, 16)]:
        yield from (name(k, 'f64.f64.f64.f64', end=end, m=m) for end in ('', '.rn', '.rz', '.rm', '.rp'))
    for m, k in [(8, 128), (16, 128), (16, 256)]:
        yield from (name(k, 's32.b1.b1.s32', end=f'.{op}.popc', m=m) for op in ('xor', 'and'))
    for types, k in whole:
        for sat in ('', '.satfinite'):
            for a, b in pairs(types):
                yield from (name(n * k, f's32.{a}.{b}.s32', more=sat, m=m) for m, n in [(8, 2), (16, 2), (16, 4)])
                yield from (name(n * k, f's32.{a}.{b}.s32', op, sat) for op in ('.sp', '.sp::ordered_metadata') for n in (4, 8))
    for op in ('.sp', '.sp::ordered_metadata'):
        for k, t in [(16, 'bf16'), (32, 'bf16'), (8, 'tf32'), (16, 'tf32')]:
            yield name(k, f'f32.{t}.{t}.f32', op)
        for t in halves:
            yield from (name(k, f'{t}.f16.f16.{t}', op) for k in (16, 32))
            if t == 'f32' or 'ordered' in op:
                yield from (name(64, f'{t}.{a}.{b}.{t}', op) for a, b in pairs(f8))
            if 'ordered' in op:
                yield from (name(64, f'{t}.{a}.{b}.{t}', op, '.kind::f8f6f4') for a, b in pairs(f4))
    for op, n in [('', 1), ('.sp::ordered_metadata', 2)]:
        for a, b in pairs(f4):
            yield name(32 * n, f'f32.{a}.{b}.f32', op, '.kind::mxf8f6f4.block_scale.scale_vec::1X', '.ue8m0')
        for kind, vec, scale in [('mxf4', 2, 'ue8m0'), ('mxf4nvf4', 2, 'ue8m0'), ('mxf4nvf4', 4, 'ue8m0'), ('mxf4nvf4', 4, 'ue4m3')]:
            yield name(64 * n, 'f32.e2m1.e2m1.f32', op, f'.kind::{kind}.block_scale.scale_vec::{vec}X', '.' + scale)
    padded = ['b8x16.b6x16_p32', 'b8x16.b4x16_p64']
    rows = [('ldmatrix', 'm8n8', '', '124', ['b16']), ('ldmatrix', 'm8n8', '.trans', '124', ['b16']),
            ('ldmatrix', 'm16n16', '.trans', '12', ['b8'] + padded), ('ldmatrix', 'm8n16', '', '124', padded + ['s8.s4']),
            ('stmatrix', 'm8n8', '', '124', ['b16']), ('stmatrix', 'm8n8', '.trans', '124', ['b16']),
            ('stmatrix', 'm16n8', '.trans', '124', ['b8'])]
    for op, shape, trans, counts, types in rows:
        for space in ('', '.shared', '.shared::cta'):
            yield from (f'{op}.sync.aligned.{shape}.x{n}{trans}{space}.{t}' for n in counts for t in types)
    yield 'movmatrix.sync.aligned.m8n8.trans.b16'


# ptxas takes the modifiers in any order. Only the words of a group stay side by
# side, and the types keep their order, the one of the scales behind the others.
ELEMENT = re.compile(r'(?:f64|b?f16|t?f32|[su]32|[su][48]|b1|e\dm\d|ue\dm\d)')
GROUP = re.compile(r'\.((?:row|col)\.(?:row|col)|kind::\w+\.block_scale\.scale_vec::\dX|(?:xor|and)\.popc|'
                   r's8\.s4|b8x16\.\w+|[\w:]+)(?=\.|$)')


def spelling(op):
    head, dot, rest = op.partition('.')
    words = GROUP.findall(dot + rest)
    if not dot or '.' + '.'.join(words) != dot + rest:
        return None
    types = tuple(w for w in words if ELEMENT.fullmatch(w))
    return head, types, tuple(sorted(w for w in words if not ELEMENT.fullmatch(w)))


TENSOR = {spelling(name): name for name in tensor_names()}


# Bulk copies and reductions, and the mbarriers they tell. As ptxas 13.5 has them for an sm_121a: after the memories the parts stand in any order.
# The shapes and types of wmma.load, wmma.store and wmma.mma
WMMA = {'m16n16k16', 'm8n32k16', 'm32n8k16', 'm16n16k8', 'm8n8k32', 'm8n8k128', 'm8n8k4'}
WMMA_TYPES = {'f16', 'bf16', 'tf32', 'f32', 'f64', 's32', 'u8', 's8', 'u4', 's4', 'b1'}
SHARED = r'(?P<space>\.shared(?:::cta|::cluster)?)?\.b64'
SEEN = r'(?:\.(?:relaxed|{})\.(?:cta|cluster))?'
BARRIERS = {name: re.compile(r'mbarrier\.' + name + more + SHARED) for name, more in {
    'init': r'(?:\.layout::v(?P<version>[01]))?', 'inval': '', 'expect_tx': r'(?:\.relaxed\.(?:cta|cluster))?', 'complete_tx': r'(?:\.relaxed\.(?:cta|cluster))?',
    **{a: r'(?:(?P<expect>\.expect_tx)|(?P<part>\.noComplete))?' + SEEN.format('release') for a in ('arrive', 'arrive_drop')},
    **{w: r'(?P<parity>\.parity)?(?:\.phase_type::(?P<phase>primary|conditional))?' + SEEN.format('acquire') for w in ('test_wait', 'try_wait')}}.items()}
COMPLETE = 'mbarrier::complete_tx::bytes'
BULK_OPS = {op + '.' + t: f'{kind}, ::emu::ptx::bulk::Op::{op.split(".")[0]}{"_" * (op in ("and", "or", "xor"))}'
            for ops, types in [('add min max', 'u32 s32 u64 s64 f32 f64 f16 bf16'), ('add.noftz', 'f32 f16 bf16'), ('inc dec', 'u32'), ('and or xor', 'b32 b64')]
            for op in ops.split() for t in types.split()
            for kind in [f'::emu::ptx::bulk::Whole<{"::uint" if t[0] in "ub" else "::int"}{t[1:]}_t>' if t[0] in 'usb' and t != 'bf16' else '::emu::ptx::bulk::' + t.upper()]}
OUTWARD = set(BULK_OPS) - {'add.s64', 'add.f16', 'add.bf16', 'min.f32', 'max.f32', 'min.f64', 'max.f64'}
IN_CLUSTER = {f'{op}.{t}' for op in ('add', 'min', 'max') for t in ('u32', 's32')} | {'add.u64', 'inc.u32', 'dec.u32', 'and.b32', 'or.b32', 'xor.b32'}
STORES = {vector + t: (n, 'r' if t[1:] == '32' else 'l') for vector, n in (('', 1), ('v2.', 2), ('v4.', 4))
          for t in ('b32', 'u32', 's32', 'f32', 'b64', 'u64', 's64', 'f64') if n < 4 or t[1:] == '32'}
STORES['b128'] = (1, 'q')  # PTX ISA 9.2
# st.async and red.async to global memory (PTX ISA 9.5, sections 9.7.10.12 and 9.7.15.7): only .release at .gpu or .sys,
# or .mmio.release.sys, and red.async only as add. As a GB10 has them they are the strong store and add of st.release
# and red.release, which the translator lowers: the rest of the store or add waits for nothing.
ASYNC_GLOBAL = re.compile(r'(st|red)\.async(\.mmio)?((?:\.(?:weak|relaxed|release|acquire|acq_rel))?)((?:\.(?:cta|cluster|gpu|sys))?)(\.global)?\.(\w+(?:\.\w+)?)')
ASYNC_STORE_TYPES = {'b16', 'u16', 's16', 'b32', 'u32', 's32', 'f32', 'b64', 'u64', 's64', 'f64'}
ASYNC_ADD_TYPES = {'u32': 'u32', 's32': 's32', 'u64': 'u64', 's64': 'u64'}  # red.release has no add.s64: the same bits


def async_global(op):
    """For st.async or red.async to global memory: (the synchronous spelling that does the same, None), or (None, why it is refused). None if op is another."""
    m = ASYNC_GLOBAL.fullmatch(op)
    if not m or 'mbarrier' in op or 'shared' in op:
        return None
    store, mmio, sem, scope, space, tail = m[1] == 'st', m[2], m[3], m[4], m[5] or '', m[6]
    if store and tail in ASYNC_STORE_TYPES or not store and tail.startswith('add.') and tail[4:] in ASYNC_ADD_TYPES:
        pass
    elif not store and tail.split('.')[0] in ('min', 'max', 'inc', 'dec', 'and', 'or', 'xor'):
        return None, (f'{op}: PTX has red.async to global memory only as add. ptxas 13.5 takes this spelling for an sm_121a and '
                      'makes it an add (REDG.E.ADD): a GB10 adds, so the emulator refuses it rather than do either')
    else:
        return None
    if sem != '.release' or scope not in ('.gpu', '.sys') or mmio and scope != '.sys':
        dropped = store and sem in ('', '.weak') and not scope
        return None, (f'{op}: PTX has st.async and red.async to global memory only with .release and .gpu or .sys (.mmio only with .sys). '
                      + ('ptxas 13.5 takes this spelling for an sm_121a and emits no store at all: a GB10 leaves the memory as it was'
                         if dropped else 'ptxas 13.5 takes this spelling for an sm_121a, but it is not PTX'))
    tail = tail if store else 'add.' + ASYNC_ADD_TYPES[tail[4:]]
    return f'{m[1]}.release{scope}{space}.{tail}', None

for dtype, bfloat in (('f16x2', 'false'), ('bf16x2', 'true')):
    for modifier, relu, sat in (('.relu', 'true', 'false'),
                                ('.satfinite', 'false', 'true'),
                                ('.relu.satfinite', 'true', 'true')):
        SCALAR[f'cvt.rn{modifier}.{dtype}.f32'] = (
            'rff', f'::emu::ptx::fp32_half_pair_rn<{bfloat}, {relu}, {sat}>')

# Without operands
PLAIN = {'trap': '::emu::stop("the kernel ran trap")', 'exit': '::emu::bulk::exit_lane()',
         **{'barrier.cluster.arrive' + x: f'::emu::bulk::cluster_arrive({str(x == ".relaxed").lower()})' for x in ('', '.release', '.relaxed')},
         **{'barrier.cluster.wait' + x: '::emu::bulk::cluster_wait()' for x in ('', '.acquire')},
         **{f'fence.{order}.{scope}': f'::emu::{call}' for order in ('sc', 'acq_rel', 'acquire', 'release')
            for scope, call in (('cta', 'fence(false)'), ('cluster', 'bulk::cluster_fence()'), ('gpu', 'fence()'), ('sys', 'fence()'))},
         **dict.fromkeys(('fence.acquire.sync_restrict::shared::cluster.cluster', 'fence.release.sync_restrict::shared::cta.cluster'), '::emu::bulk::cluster_fence()'),
         'membar.cta': '::emu::fence(false)', 'membar.gl': '::emu::fence()', 'membar.sys': '::emu::fence()',
         'fence.alias.sync_restrict::read.release.sys': '::emu::fence()'}
SCALAR['cvt.rn.bf16x2.ue8m0x2'] = ('rh', '::emu::cvt_rn_bf16x2_ue8m0x2')
# Sign operations and classification of FP32 and FP64 registers, as a GB10 gives them.
SCALAR.update({
    'abs.f32': ('ff', '::emu::ptx::sign::abs32<false>'), 'abs.ftz.f32': ('ff', '::emu::ptx::sign::abs32<true>'),
    'neg.f32': ('ff', '::emu::ptx::sign::neg32<false>'), 'neg.ftz.f32': ('ff', '::emu::ptx::sign::neg32<true>'),
    'abs.f64': ('dd', '::emu::ptx::sign::abs64'), 'neg.f64': ('dd', '::emu::ptx::sign::neg64'),
    'copysign.f32': ('fff', '::emu::ptx::sign::copy32'), 'copysign.f64': ('ddd', '::emu::ptx::sign::copy64'),
})
for _op, _neg in (('abs', 'false'), ('neg', 'true')):
    for _type, _bf, _ftzs in (('f16', 'false', ('', '.ftz')), ('bf16', 'true', ('',))):
        for _ftz in _ftzs:
            _args = f'{_bf}, {_neg}, {str(bool(_ftz)).lower()}'
            SCALAR[f'{_op}{_ftz}.{_type}'] = ('hh', f'::emu::ptx::sign::half16<{_args}>')
            SCALAR[f'{_op}{_ftz}.{_type}x2'] = ('rr', f'::emu::ptx::sign::half16x2<{_args}>')
for _class in ('finite', 'infinite', 'number', 'notanumber', 'normal', 'subnormal'):
    SCALAR[f'testp.{_class}.f32'] = ('pf', f'::emu::ptx::sign::test<::emu::ptx::sign::{_class}>')
    SCALAR[f'testp.{_class}.f64'] = ('pd', f'::emu::ptx::sign::test<::emu::ptx::sign::{_class}>')
for source, signature in (('f32', 'hff'), ('bf16x2', 'hr')):
    for mode in ('rz', 'rp'):
        for sat in ('', '.satfinite'):
            opcode = f'cvt.{mode}{sat}.ue8m0x2.{source}'
            helper = (f'::emu::ptx::ue8m0_scale<{str(mode == "rp").lower()}, {str(bool(sat)).lower()}>'
                      if source == 'f32' else '::emu::' + opcode.replace('.', '_'))
            SCALAR[opcode] = (signature, helper)

# Scalar FP32 narrowing with finite saturation and rectification.
for _dest, _fraction in (('f16', 10), ('bf16', 7)):
    for _round in ('rn', 'rz'):
        for _policy in ('relu', 'satfinite', 'satfinite.relu'):
            _finite = str('satfinite' in _policy).lower()
            _relu = str(_policy.endswith('relu')).lower()
            SCALAR[f'cvt.{_round}.{_policy}.{_dest}.f32'] = (
                'hf', f'::emu::ptx::narrow_fp32_limits<{_fraction}, ::emu::rounding::{_round}, {_finite}, {_relu}>')


# FP16 encoded in the low word of a 32- or 64-bit bit register.
WIDE_HALF_WIDEN = {
    f'cvt{mode}.{dest}.f16': (kind, f'::emu::ptx::widen_fp16_register<{ty}, {str(mode.endswith(".sat")).lower()}>')
    for dest, kind, ty, modes in (('f32', 'f', 'float', ('', '.sat', '.ftz', '.ftz.sat')),
                                  ('f64', 'd', 'double', ('', '.sat')))
    for mode in modes
}


# These quantities describe the GB10 device model and the running launch.
GB10_SMEM_SPECIAL = {
    '%%nsmid': '48u',
    '%%total_smem_size': '::emu::ptx::gb10_total_shared_bytes()',
    '%%aggr_smem_size': '::emu::ptx::gb10_aggregate_shared_bytes()',
}

PREFETCH = {'prefetch.global.' + x for x in ('L1', 'L2', 'L1::32B.valid_addr', 'L2::evict_last', 'L2::evict_normal')}
# The fields of a tensor map: a dimension first where there are several (n), and the new value as a register of 32 or 64 bits or as an immediate
MAP_FIELDS = {'global_address': 'l', 'rank': 'r', 'box_dim': 'nr', 'global_dim': 'nr', 'global_stride': 'nl', 'element_stride': 'nr',
              **dict.fromkeys(('elemtype', 'interleave_layout', 'swizzle_mode', 'fill_mode', 'swizzle_atomicity'), 'n')}

for source, signature in (('f32', 'hff'), ('bf16x2', 'hr')):
    for mod, relu in (('', 'false'), ('.relu', 'true')):
        SCALAR[f'cvt.rn.satfinite{mod}.s2f6x2.{source}'] = (
            signature, f'::emu::ptx::s2f6_encode<{relu}>')

FENCES = {'fence.proxy.' + x for x in (
    'alias', 'alias.acquire.sys', 'alias.release.sys', 'async', 'async.global', 'async.shared::cta', 'async.shared::cluster', 'async::generic.acquire.sync_restrict::shared::cluster.cluster',
    'async::generic.release.sync_restrict::shared::cta.cluster', 'async::generic.release.sync_restrict::shared::cluster::read.cta',
    'async::generic.release.sync_restrict::shared::cluster::read.cluster', *('tensormap::generic.release.' + s for s in ('cta', 'cluster', 'gpu', 'sys')))} | {'fence.mbarrier_init.release.cluster'}


# Only ordinary implicit/explicit relaxed access. CUDA 13.5 emits the
# space-first order for its block and system variants.
# E2M1 widening with two independent UE8M0 scale bytes.
for relu, r in (('', 'false'), ('.relu', 'true')):
    for sat, s in (('', 'false'), ('.satfinite', 'true')):
        op = f'cvt.rn{relu}{sat}.scaled::n2::ue8m0.bf16x2.e2m1x2'
        SCALAR[op] = ('rbh', f'::emu::ptx::scale_fp4_to_bfloat_pair<{r}, {s}>')


def floating_forms():
    for field in ('f16', 'bf16', 'f16x2', 'bf16x2', 'f32'):
        kind = 'h' if field in ('f16', 'bf16') else 'r'
        for space, mode in (('', 'generic'), ('.global', 'global'), ('.shared', 'shared')):
            for n in ((1, 2, 4, 8) if kind == 'h' else (1, 2, 4)):
                if n > 1 and mode == 'shared':
                    continue
                vec = '' if n == 1 else f'.v{n}'
                for ftz in (('', '.noftz') if field == 'f32' else ('.noftz',)):
                    for op in ('atom', 'red'):
                        tail = f'.add{ftz}{vec}.{field}'
                        yield op + space + tail, (mode, 1, n, field, kind, bool(ftz))
                        if n > 1 and not space:
                            continue
                        for scope, level in (('.cta', 0), ('.gpu', 1), ('.sys', 2)):
                            yield f'{op}.relaxed{scope}{space}{tail}', (mode, level, n, field, kind, bool(ftz))
                            if field == 'f32' and not ftz and n > 1 and mode == 'global' and scope != '.gpu':
                                yield op + space + scope + tail, (mode, level, n, field, kind, False)


for mod, relu in (('', 'false'), ('.relu', 'true')):
    for sat in ('', '.satfinite'):
        # Every S2F6 value is finite and exactly representable in BF16.
        SCALAR[f'cvt.rn{mod}{sat}.bf16x2.s2f6x2'] = ('rh', f'::emu::ptx::s2f6_decode<{relu}>')

FLOAT_ADDS = dict(floating_forms())


# Scalar FP16/BF16 to FP32 widening and its measured modifiers.
for source, bf in (('f16', 'false'), ('bf16', 'true')):
    for ftz, f in (('', 'false'), ('.ftz', 'true')):
        for sat, s in (('', 'false'), ('.sat', 'true')) if source == 'f16' else (('', 'false'),):
            op = f'cvt{ftz}{sat}.f32.{source}'
            SCALAR[op] = ('fh', f'::emu::ptx::short_to_float<{bf}, {f}, {s}>')


def atomic_forms():
    for op in ('cas', 'exch'):
        for space, mode in (('', 'generic'), ('.global', 'global'),
                            ('.shared', 'shared'), ('.shared::cta', 'shared')):
            for scope, level in (('', 1), ('.cta', 0), ('.gpu', 1), ('.sys', 2)):
                value = mode, level, op == 'cas'
                for order in ('', '.relaxed'):
                    yield f'atom{order}{scope}{space}.{op}.b128', value
                if scope in ('.cta', '.sys') and space in ('.global', '.shared'):
                    yield f'atom{space}{scope}.{op}.b128', value


ATOM128 = dict(atomic_forms())


def atom_f64_forms():
    """All 114 unowned ptxas sm_121a-accepted .global/.shared/.shared::cta atom/red .add.f64 forms
    (75 atom + 39 red across plain and {relaxed,acquire,release,acq_rel}.{cta,gpu,sys} in both orders)."""
    table = {}
    orders = [('relaxed', 'Relaxed'), ('acquire', 'Acquire'), ('release', 'Release'), ('acq_rel', 'AcqRel')]
    for dirm in ('atom', 'red'):
        is_red = dirm == 'red'
        for sp in ('global', 'shared', 'shared::cta'):
            shared = sp != 'global'
            table[f'{dirm}.{sp}.add.f64'] = (is_red, shared, 'Plain')
            for sem, ord_name in orders:
                if is_red and sem in ('acquire', 'acq_rel'):
                    continue
                for sc in ('cta', 'gpu', 'sys'):
                    table[f'{dirm}.{sem}.{sc}.{sp}.add.f64'] = (is_red, shared, ord_name)
                    table[f'{dirm}.add.{sem}.{sc}.{sp}.f64'] = (is_red, shared, ord_name)
    return table


ATOM_F64 = atom_f64_forms()


def atom_generic_forms():
    """All 94 unowned ptxas sm_121a-accepted plain generic atom/red (44) and
    16-bit cas.b16 (50: generic + global, plain + ordered/scoped in both modifier orders)."""
    table = {}
    op_types = [
        ('add', 'Add', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('f64', 'd', False)]),
        ('min', 'Min', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('max', 'Max', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('inc', 'Inc', [('u32', 'r', False)]),
        ('dec', 'Dec', [('u32', 'r', False)]),
        ('and', 'And', [('b32', 'r', False), ('b64', 'l', False)]),
        ('or',  'Or',  [('b32', 'r', False), ('b64', 'l', False)]),
        ('xor', 'Xor', [('b32', 'r', False), ('b64', 'l', False)]),
        ('exch', 'Exch', [('b32', 'r', False), ('b64', 'l', False)]),
        ('cas',  'Cas',  [('b32', 'r', False), ('b64', 'l', False)]),
    ]
    for op_name, enum_name, tys in op_types:
        for ty, kind, signed in tys:
            table[f'atom.{op_name}.{ty}'] = (False, enum_name, kind, signed, True, 'Plain')
            if op_name not in ('exch', 'cas'):
                table[f'red.{op_name}.{ty}'] = (True, enum_name, kind, signed, True, 'Plain')
    # 16-bit cas.b16: generic (25) + global (25); shared/shared::cta rejected by ptxas sm_121a
    orders = [('relaxed', 'Relaxed'), ('acquire', 'Acquire'), ('release', 'Release'), ('acq_rel', 'AcqRel')]
    for sp in ('', '.global'):
        table[f'atom{sp}.cas.b16'] = (False, 'Cas', 'h', False, False, 'Plain')
        for sem, ord_name in orders:
            for sc in ('cta', 'gpu', 'sys'):
                table[f'atom.{sem}.{sc}{sp}.cas.b16'] = (False, 'Cas', 'h', False, False, ord_name)
                table[f'atom.cas.{sem}.{sc}{sp}.b16'] = (False, 'Cas', 'h', False, False, ord_name)
    return table


ATOM_GENERIC = atom_generic_forms()
TYPES['q'] = '::emu::ptx::Register128'


def generic_forms():
    """The atomics, loads and stores of ptxas at generic addresses that have an order or a scope, and its plain and volatile loads and stores there. libcu++ writes the operation of an
    atomic first, and others last. An atomic with neither is not here."""
    ints = {'u32': '::uint32_t', 's32': '::int32_t', 'u64': '::uint64_t', 's64': '::int64_t'}
    raw = {'b16': '::uint16_t', 'b32': '::uint32_t', 'b64': '::uint64_t', 'b128': '::emu::ptx::Register128'}
    real = {'f32': 'float', 'f64': 'double'}
    words = {t: raw[t] for t in ('b32', 'b64')}
    ops = {'add': {**{t: ints[t] for t in ('u32', 's32', 'u64')}, **real}, 'min': ints, 'max': ints, 'inc': {'u32': ints['u32']}, 'dec': {'u32': ints['u32']},
           'and': words, 'or': words, 'xor': words, 'exch': {t: raw[t] for t in ('b32', 'b64', 'b128')}, 'cas': raw}
    orders, scopes = ('', 'relaxed', 'acquire', 'release', 'acq_rel'), ('', 'cta', 'cluster', 'gpu', 'sys')
    for order in orders:
        for scope in scopes:
            how = ''.join('.' + x for x in (order, scope) if x)
            what = f'::emu::ptx::generic::Order::{order or "relaxed"}, ::emu::ptx::generic::Scope::{scope or "gpu"}'
            for op, types in ops.items():
                for t, of in types.items():
                    for name in (f'{how}.{op}.{t}', f'.{op}{how}.{t}') if how else ():
                        yield 'atom' + name, (f'bit_{op}' if types is words else op, of, what)
                        if op not in ('exch', 'cas') and order in ('', 'relaxed', 'release'):
                            yield 'red' + name, (f'bit_{op}' if types is words else op, of, what)
    fields = {'b8': '::uint8_t', 'u8': '::uint8_t', 's8': '::int8_t', 'u16': '::uint16_t', 's16': '::int16_t', **raw, **ints, **real}
    for op, last in (('load', 'acquire'), ('store', 'release')):
        for how, order, scope in (('', 'relaxed', 'gpu'), ('.volatile', 'relaxed', 'sys'), ('.mmio.relaxed.sys', 'relaxed', 'sys'),
                                  *((f'.{o}.{s}', o, s) for o in ('relaxed', last) for s in scopes[1:])):
            for t, of in fields.items():
                yield f'{"ld" if op == "load" else "st"}{how}.{t}', (op, of, f'::emu::ptx::generic::Order::{order}, ::emu::ptx::generic::Scope::{scope}')


# PTX ISA packed saturating integer arithmetic accepted on sm_121a.
for _packed_op, _width in (('add', 8), ('add', 16), ('sub', 8)):
    for _signedness in ('s', 'u'):
        _packed_name = f'{_packed_op}.sat.{_signedness}{_width}x{32 // _width}'
        SCALAR[_packed_name] = (
            'rrr', f'::emu::ptx::packed_integer_saturate<{_width}, '
                   f'{str(_signedness == "s").lower()}, {str(_packed_op == "sub").lower()}>')


GENERIC = {name: how for name, how in generic_forms() if name not in ATOM128 and name not in FLOAT_ADDS}

# Eviction priorities, an L2 cache policy and prefetch sizes on global loads and stores. They change where
# a GB10 keeps the line, not the bytes, so a spelling that ptxas 13.5 takes for sm_121a is lowered as the
# same access without them, where that access is lowered at all; .weak is the default order. ptxas's rules, exact over 179,520 spellings
# (tests/ptx_global_hints): a store takes no prefetch size, .volatile takes no .L1:: and no cache hint, and
# .L2::evict_* goes only with v4 of a 64-bit type. Spellings with a lowering of their own keep it.
HINTED = re.compile(r'(ld|st)(\.weak|\.volatile|\.(?:relaxed|acquire|release)\.(?:cta|cluster|gpu|sys))?\.global'
                    r'(\.L1::(?:evict_normal|evict_unchanged|evict_first|evict_last|no_allocate))?'
                    r'(\.L2::evict_(?:normal|first|last))?(\.L2::cache_hint)?(\.L2::(?:64|128|256)B)?'
                    r'\.((?:v[24]\.)?(?:[bsu](?:8|16|32|64)|f32|f64|b128))')


def hinted_base(op):
    """The access that a hinted global load or store makes, or None."""
    m = HINTED.fullmatch(op)
    if not m or not (m[2] == '.weak' or any(m.group(i) for i in (3, 4, 5, 6))):
        return None
    load, order, l1, l2, hint, size, field = m[1] == 'ld', m[2] or '', m[3], m[4], m[5], m[6], m[7]
    if order.startswith('.acquire') and not load or order.startswith('.release') and load:
        return None
    if (size and not load) or (order == '.volatile' and (l1 or hint)):
        return None
    if l2 and not re.fullmatch(r'v4\.[bsuf]64', field):
        return None
    return f'{m[1]}{"" if order == ".weak" else order}.global.{field}'

LOCAL['.b128'] = 'q'

# A scalar FP16 conversion zero-extends its bits when the destination
# is a 32- or 64-bit bit register.
WIDE_FP16_DEST = {
    f'cvt.{rnd}{policy}.f16.f32': (
        f'::emu::ptx::fp16_wide_destination<::emu::rounding::{mode}, '
        f'{str(policy == ".sat").lower()}, {str(policy == ".relu").lower()}, '
        f'{str(policy == ".satfinite").lower()}>')
    for rnd, mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru'))
    for policy in (('', '.sat', '.relu', '.satfinite') if rnd in ('rn', 'rz') else ('', '.sat'))
}


LOADS = {'ld.global.u32': ('r', 1),
         'ld.global.nc.L1::no_allocate.L2::evict_first.L2::256B.v8.b32': ('r', 8),
         'ld.global.L1::no_allocate.L2::cache_hint.v4.u32': ('r', 4)}
for hint in ('', '.L2::cache_hint'):
    for suffix, shape in (('b32', ('r', 1)), ('b64', ('l', 1)), ('v4.u32', ('r', 4))):
        LOADS[f'ld.global.nc.L1::no_allocate{hint}.L2::256B.{suffix}'] = shape
    LOADS[f'ld.global.L1::no_allocate{hint}.L2::256B.v4.u32'] = ('r', 4)
# 64-bit generic addresses. Narrow state addresses occur on mapa and
# getctarank, but never silently truncate a generic host pointer.
ADDRESS = {}
for suffix, space in [('global', 'global'), ('local', 'local'), ('const', 'constant'),
                      ('param', 'parameter'), ('param::entry', 'parameter'),
                      ('shared', 'cta'), ('shared::cta', 'cta'), ('shared::cluster', 'cluster')]:
    ADDRESS['isspacep.' + suffix] = ('test', space, 'pl', False)
    ADDRESS['cvta.' + suffix + '.u64'] = ('to_generic', space, 'll', False)
    ADDRESS['cvta.to.' + suffix + '.u64'] = ('to_specific', space, 'll', False)
for suffix, kind, generic in [('.u64', 'l', True), ('.shared::cluster.u32', 'r', False),
                              ('.shared::cluster.u64', 'l', False)]:
    ADDRESS['mapa' + suffix] = ('map', 'cluster', kind + kind + 'r', generic)
    ADDRESS['getctarank' + suffix] = ('rank', 'cluster', 'r' + kind, generic)


# Each packed extremum selects an integer lane independently.
for _pick in ('min', 'max'):
    for _width in (8, 16):
        for _sign, _relu in (('s', ''), ('u', ''), ('s', '.relu')):
            SCALAR[f'{_pick}{_relu}.{_sign}{_width}x{32 // _width}'] = (
                'rrr', f'::emu::ptx::packed_extrema<{_width}, {str(_sign == "s").lower()}, '
                       f'{str(_pick == "max").lower()}, {str(bool(_relu)).lower()}>')


# Every createpolicy spelling that ptxas 13.5 takes for sm_121a: the kind and the top bits of the word.
POLICIES = {'createpolicy.cvt.L2.b64': ('cvt', None)}
for _kind, _spaces, _mode in (('fractional', ('',), 'fractional_mode'), ('range', ('', '.global'), 'range_mode')):
    for _space in _spaces:
        for _primary in ('evict_last', 'evict_normal', 'evict_first', 'evict_unchanged'):
            for _secondary in ('', 'evict_first', 'evict_unchanged'):
                _ns = '::emu::ptx::createpolicy::'
                POLICIES[f'createpolicy.{_kind}{_space}.L2::{_primary}{".L2::" * bool(_secondary)}{_secondary}.b64'] = (
                    _kind, f'{_ns}hint({_ns}{_mode}, {_ns}{_primary}, {_ns}{_secondary or "evict_unchanged"})')
# Round either 16-bit floating format to a signed or unsigned int64.
for source, bf in (('f16', 'false'), ('bf16', 'true')):
    for dest, ctype in (('s64', '::int64_t'), ('u64', '::uint64_t')):
        for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
            op = f'cvt.{ptx}.{dest}.{source}'
            fn = f'::emu::ptx::short_to_int64<{ctype}, {bf}, ::emu::rounding::{mode}>'
            SCALAR[op] = ('lh', fn)


# Full-CTA barrier, optionally with a voting predicate.
SCALAR.update({
    'cvt.rn.satfinite.relu.e4m3x2.f32': ('hff', '::emu::ptx::fp32_to_fp8_pair<false, true>'),
    'cvt.rn.satfinite.e5m2x2.f32': ('hff', '::emu::ptx::fp32_to_fp8_pair<true, false>'),
    'cvt.rn.satfinite.relu.e5m2x2.f32': ('hff', '::emu::ptx::fp32_to_fp8_pair<true, true>'),
})


BARRIER = {}
for family in ('bar', 'bar.cta', 'barrier', 'barrier.cta'):
    for align in (('', '.aligned') if family.startswith('barrier') else ('',)):
        BARRIER[f'{family}.sync{align}'] = 'sync'
        BARRIER[f'{family}.red.popc{align}.u32'] = 'popc'
        for name in ('and', 'or'):
            BARRIER[f'{family}.red.{name}{align}.pred'] = name

LOADS['ld.global.L2::cache_hint.b32'] = ('r', 1)
COPIES = {f'cp.async.{mode}.shared{scope}.global{hint}{size}': widths
          for mode, widths in [('ca', ('4', '8', '16')), ('cg', ('16',))]
          for scope in ('', '::cta') for hint in ('', '.L2::cache_hint')
          for size in ('', '.L2::64B', '.L2::128B', '.L2::256B')}




# Wide signed and unsigned integers to FP16 with directed overflow.
for source, reg, ctype in (('s32', 'r', '::int32_t'), ('u32', 'r', '::uint32_t'),
                           ('s64', 'l', '::int64_t'), ('u64', 'l', '::uint64_t')):
    for ptx, mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
        op = f'cvt.{ptx}.f16.{source}'
        SCALAR[op] = ('h' + reg, f'::emu::ptx::wide_integer_to_half<{ctype}, ::emu::rounding::{mode}>')


# Precision conversions between FP32/64 and 32/64-bit integers. Each form
# has an independent PTX capture. Require the exact register class here.
def conversions():
    formats = {'s32': ('r', '::int32_t'), 'u32': ('r', '::uint32_t'),
               's64': ('l', '::int64_t'), 'u64': ('l', '::uint64_t'),
               'f32': ('f', 'float'), 'f64': ('d', 'double')}
    modes = {'rn': 'rn', 'rz': 'rz', 'rm': 'rd', 'rp': 'ru'}
    for dest, (out, dst) in formats.items():
        for source, (arg, src) in formats.items():
            if 'f' not in (out, arg) and 'd' not in (out, arg):
                continue
            widening = out == 'd' and arg == 'f'
            integer = out in 'rl' or out == arg
            for mode in (['rn'] if widening else modes):
                rnd = '' if widening else '.' + mode + ('i' if integer else '')
                for flush in (['', '.ftz'] if 'f' in (out, arg) else ['']):
                    for sat in ('', '.sat'):
                        name = f'cvt{rnd}{flush}{sat}.{dest}.{source}'
                        flags = ('true' if flush else 'false') + ', ' + ('true' if sat else 'false')
                        fn = f'::emu::ptx::convert<{dst}, {src}, ::emu::rounding::{modes[mode]}, {flags}>'
                        yield name, (out + arg, fn)


SCALAR.update(conversions())

for dtype, exponent, fraction, target in (
        ('e2m1x2', 2, 1, 'b'), ('e2m3x2', 2, 3, 'h'), ('e3m2x2', 3, 2, 'h')):
    for source, bfloat in (('f16x2', 'false'), ('bf16x2', 'true')):
        for modifier, relu in (('', 'false'), ('.relu', 'true')):
            SCALAR[f'cvt.rn.satfinite{modifier}.{dtype}.{source}'] = (
                target + 'r', f'::emu::ptx::pack_half_fp46<{exponent}, {fraction}, {bfloat}, {relu}>')

# FP64 narrowing uses a bit register for the two short destinations.
for _dest, _fraction in (('f16', 10), ('bf16', 7)):
    for _suffix, _mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
        for _policy in (('', '.sat') if _dest == 'f16' else ('',)):
            _op = f'cvt.{_suffix}{_policy}.{_dest}.f64'
            _saturate = 'true' if _policy else 'false'
            _fn = f'::emu::ptx::narrow_double<{_fraction}, ::emu::rounding::{_mode}, {_saturate}>'
            SCALAR[_op] = ('hd', _fn)


# Scalar FP16 and BF16 use 16-bit registers in both directions.
for _dest, _source, _fraction in (('f16', 'bf16', 10), ('bf16', 'f16', 7)):
    for _suffix, _mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
        _name = f'cvt.{_suffix}.{_dest}.{_source}'
        SCALAR[_name] = ('hh', f'::emu::ptx::cross_short<{_fraction}, ::emu::rounding::{_mode}>')


SCALAR.update({
    'cvt.f64.f16': ('dh', '::emu::ptx::widen_short_f64<10, false>'),
    'cvt.sat.f64.f16': ('dh', '::emu::ptx::widen_short_f64<10, true>'),
    'cvt.f64.bf16': ('dh', '::emu::ptx::widen_short_f64<7, false>'),
})


# FP32 narrowing to short scalar bit registers.
for _dest, _fraction in (('f16', 10), ('bf16', 7)):
    for _suffix, _mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
        for _ftz, _flush in (('', 'false'), ('.ftz', 'true')):
            _name = f'cvt.{_suffix}{_ftz}.{_dest}.f32'
            _fn = f'::emu::ptx::narrow_fp32_short<{_fraction}, ::emu::rounding::{_mode}, {_flush}>'
            SCALAR[_name] = ('hf', _fn)



for dtype, bfloat in (('f16x2', 'false'), ('bf16x2', 'true')):
    for relu_modifier, relu in (('', 'false'), ('.relu', 'true')):
        for sat_modifier, sat in (('', 'false'), ('.satfinite', 'true')):
            SCALAR[f'cvt.rz{relu_modifier}{sat_modifier}.{dtype}.f32'] = (
                'rff', f'::emu::ptx::fp32_half_pair_rz<{bfloat}, {relu}, {sat}>')
# Only the shape and policy combinations measured in the nvcc inventory.
# Width refers to a memory element. Integer registers may be wider.
CACHE = {}
for direction, policies in [('ld', ('ca', 'cg', 'cs', 'lu', 'cv')), ('st', ('wb', 'cg', 'cs', 'wt'))]:
    for policy in policies:
        for field in ('b16', 'b32', 's8', 's16', 's32', 's64', 'u8', 'u16', 'u32', 'u64', 'f32', 'f64'):
            width = int(field[1:]) // 8
            for count, size in [(1, ''), (2, 'v2.'), (4, 'v4.')]:
                if (field.startswith('b') and count != 1) or count * width > 16:
                    continue
                CACHE[f'{direction}.global.{policy}.{size}{field}'] = (count, field)
                CACHE[f'{direction}.{policy}.{size}{field}'] = (count, field)
                if policy == 'ca':
                    CACHE[f'ld.global.nc.{size}{field}'] = (count, field)
for field, n in [('b8', 1), ('b8', 2), ('b16', 1), ('b32', 1), ('b32', 2), ('b32', 4), ('b64', 1), ('b64', 2)]:
    size = '' if n == 1 else f'v{n}.'
    CACHE[f'ld.global.nc.{size}{field}'] = (n, field)
# Every other global cache-operator and .nc access that ptxas 13.5 takes for sm_121a (tests/ptx_cop_types):
# b8, b64 and b128, vectors of b types, 32-byte v4 of 64-bit and v8 of 32-bit types, and .ca/.cg/.cs with .nc.
# The operator and .nc change where a GB10 keeps the line, not the bytes.
COP_TYPES = tuple(f'{v}{t}' for v in ('', 'v2.', 'v4.') for t in ('b8', 'u8', 's8', 'b16', 'u16', 's16', 'b32', 'u32',
                                                                 's32', 'b64', 'u64', 's64', 'f32', 'f64')) + \
    ('b128',) + tuple(f'v8.{t}' for t in ('b32', 'u32', 's32', 'f32'))
# Plain ld.global.nc keeps its own type set: the displacement fixture of tests/ptx_global_nc_displacement counts it.
for _head in ('ld.global.ca', 'ld.global.cg', 'ld.global.cs', 'ld.global.lu', 'ld.global.cv', 'ld.global.ca.nc', 'ld.global.cg.nc', 'ld.global.cs.nc',
              'st.global.wb', 'st.global.cg', 'st.global.cs', 'st.global.wt'):
    for _field in COP_TYPES:
        _m = re.fullmatch(r'(?:v(\d)\.)?(\w+)', _field)
        CACHE.setdefault(f'{_head}.{_field}', (int(_m[1] or 1), _m[2]))


for direction, orders in (('ld', ('relaxed', 'acquire')), ('st', ('relaxed', 'release'))):
    for order in orders:
        for scope in ('cta', 'cluster', 'gpu', 'sys'):
            for n, field in [(1, 'u8'), (1, 'u16'), (1, 'u32'), (1, 'u64'), (1, 'b8'), (1, 'b16'), (1, 'b32'), (1, 'b64'), (1, 'f32'), (1, 'f64'), (1, 'b128'), (2, 'u32'), (2, 'u64'), (4, 'u16'), (4, 'u32')]:
                CACHE[f'{direction}.{order}.{scope}.{"" if n == 1 else f"v{n}."}{field}'] = (n, field)
# FP32 to signed and unsigned 16-bit integers, including input FTZ.
for dest, ctype in (('s16', '::int16_t'), ('u16', '::uint16_t')):
    for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
        for suffix, ftz in (('', 'false'), ('.ftz', 'true')):
            op = f'cvt.{ptx}{suffix}.{dest}.f32'
            fn = f'::emu::ptx::convert<{ctype}, float, ::emu::rounding::{mode}, {ftz}, false>'
            SCALAR[op] = ('hf', fn)


# As <cuda/ptx> of CUDA 13.5 has them: which cache keeps the line changes no value here.
for head in ('ld.global', 'ld.global.nc', 'st.global'):
    for keep in ('', '.L1::evict_first', '.L1::evict_last', '.L1::no_allocate'):
        for hint in ('', '.L2::cache_hint'):
            for more in ('', '.L2::256B') if head.startswith('ld') else ('',):
                for size, field in [(1, 'b8'), (1, 'b16'), (1, 'b32'), (1, 'b64'), (1, 'b128'), (4, 'b64')]:
                    name = f'{head}{keep}{hint}{more}{".v4" if size == 4 else ""}.{field}'
                    if name not in LOADS:
                        CACHE.setdefault(name, (size, field))


# FP16 quantization to bytes held in 16-bit registers.
for dest, ctype in (('s8', '::int8_t'), ('u8', '::uint8_t')):
    for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
        op = f'cvt.{ptx}.{dest}.f16'
        SCALAR[op] = ('hh', f'::emu::ptx::half_to_int8<{ctype}, ::emu::rounding::{mode}>')


def generic_ldst_forms():
    """All 188 legal PTX ISA 9.5 Section 9.7.8 plain/.volatile generic ld/st forms on sm_121a,
    including Blackwell 256-bit .v4.{b64,u64,s64,f64} and .v8.{b32,u32,s32,f32}.
    All 52 invalid forms fail closed (34 rejected by ptxas + 18 illegal .v8.*8 / st.v8.*16
    forms where ptxas 13.5 either ICEs with C7907 or silently miscompiles)."""
    table = {}
    types = [
        ('b8', 1, False), ('u8', 1, False), ('s8', 1, True),
        ('b16', 2, False), ('u16', 2, False), ('s16', 2, True),
        ('b32', 4, False), ('u32', 4, False), ('s32', 4, True), ('f32', 4, False),
        ('b64', 8, False), ('u64', 8, False), ('s64', 8, True), ('f64', 8, False),
        ('b128', 16, False),
    ]
    for dirm in ('ld', 'st'):
        is_load = dirm == 'ld'
        for qual in ('', '.volatile'):
            volatile = qual == '.volatile'
            for vec, n in (('', 1), ('.v2', 2), ('.v4', 4), ('.v8', 8)):
                for t, width, signed in types:
                    if t == 'b128' and n > 1:
                        continue
                    if n == 8 and width != 4:
                        continue
                    table[f'{dirm}{qual}{vec}.{t}'] = (is_load, n, t, width, signed, volatile)
    return table


GENERIC_LDST = generic_ldst_forms()


def const_ld_forms():
    """All 39 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 ld.const scalar, .v2, .v4, and .b128 forms."""
    table = {}
    types = [
        ('b8', 1, False), ('u8', 1, False), ('s8', 1, True),
        ('b16', 2, False), ('u16', 2, False), ('s16', 2, True),
        ('b32', 4, False), ('u32', 4, False), ('s32', 4, True), ('f32', 4, False),
        ('b64', 8, False), ('u64', 8, False), ('s64', 8, True), ('f64', 8, False),
        ('b128', 16, False),
    ]
    for vec, n in (('', 1), ('.v2', 2), ('.v4', 4)):
        for t, width, signed in types:
            if n * width > 16:
                continue
            table[f'ld.const{vec}.{t}'] = (n, t, width, signed)
    return table


CONST_LD = const_ld_forms()


# Scalar FP16/BF16 to signed or unsigned 16-bit integers.
for source, bfloat in (('f16', 'false'), ('bf16', 'true')):
    for dest, ctype in (('s16', '::int16_t'), ('u16', '::uint16_t')):
        for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
            op = f'cvt.{ptx}.{dest}.{source}'
            fn = f'::emu::ptx::short_to_int16<{ctype}, {bfloat}, ::emu::rounding::{mode}>'
            SCALAR[op] = ('hh', fn)


# Explicit modes prevent contraction across instructions. The default-mode
# multiply and add are not in this allowlist.
# Explicit modes prevent contraction across instructions.
def arithmetic_forms():
    for name in ('add', 'sub', 'mul', 'fma', 'mad', 'div', 'rcp', 'sqrt'):
        arity = 1 if name in ('rcp', 'sqrt') else 3 if name in ('fma', 'mad') else 2
        for kind, reg in [('f64', 'd'), ('f32', 'f'), ('f32x2', 'l')]:
            if kind == 'f32x2' and name not in ('add', 'sub', 'mul', 'fma'):
                continue
            sat = kind == 'f32' and name not in ('div', 'rcp', 'sqrt')
            for rnd, mode in [('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')]:
                for ftz in (['', '.ftz'] if kind != 'f64' else ['']):
                    for clip in (['', '.sat'] if sat else ['']):
                        op = f'{name}.{rnd}{ftz}{clip}.{kind}'
                        flags = ('true' if ftz else 'false') + ', ' + ('true' if clip else 'false')
                        fn = f'::emu::ptx::arithmetic<::emu::ptx::Arithmetic::{name}, ::emu::rounding::{mode}, {flags}>'
                        yield op, (reg * (arity + 1), fn)


ARITHMETIC = dict(arithmetic_forms())


def mixed_forms():
    """add, sub and fma with FP16 or BF16 operands and an FP32 result: the 48 with a rounding mode (docs/PTX_MIXED_F32.md)"""
    for name, kinds in (('add', 'fhf'), ('sub', 'fhf'), ('fma', 'fhhf')):
        for rnd, mode in [('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')]:
            for clip in ('', '.sat'):
                for half in ('f16', 'bf16'):
                    fn = (f'::emu::ptx::mixed<::emu::ptx::Arithmetic::{name}, ::emu::rounding::{mode}, '
                          f'{"true" if clip else "false"}, {"true" if half == "bf16" else "false"}>')
                    yield f'{name}.{rnd}{clip}.f32.{half}', (kinds, fn)


MIXED = dict(mixed_forms())  # add.f32.f16 and the others without a mode follow as DEFAULT_ROUNDING below
SCALAR.update(MIXED)
# Other names of the same instructions.
SPELLINGS = {'vote.ballot.sync.b32': 'vote.sync.ballot.b32', 'selp.s32': 'selp.b32'}
SCALAR.update(ARITHMETIC)

for dtype, exponent, fraction, source in (
        ('e2m1x2', 2, 1, 'b'), ('e2m3x2', 2, 3, 'h'), ('e3m2x2', 3, 2, 'h')):
    for modifier, relu in (('', 'false'), ('.relu', 'true')):
        if source == 'b' and not modifier:
            continue  # The plain E2M1 form is already in SCALAR.
        SCALAR[f'cvt.rn{modifier}.f16x2.{dtype}'] = (
            'r' + source, f'::emu::ptx::expand_fp46_to_half<{exponent}, {fraction}, {relu}>')



# FP64 to signed and unsigned 8- and 16-bit integers in an h register.
for dest, ctype in (('s8', '::int8_t'), ('u8', '::uint8_t'),
                    ('s16', '::int16_t'), ('u16', '::uint16_t')):
    for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
        op = f'cvt.{ptx}.{dest}.f64'
        SCALAR[op] = ('hd', f'::emu::ptx::double_to_short_integer<{ctype}, ::emu::rounding::{mode}>')


# Wide physical sources are verified for narrow integer inputs widened to
# a word or doubleword. The instruction's source type still selects the
# low byte or halfword and its signedness.
WIDE_INT_SOURCES = {
    f'cvt{sat}.{dest}.{source}'
    for dest in ('s32', 'u32', 's64', 'u64') for source in ('s8', 'u8', 's16', 'u16')
    for sat in (('', '.sat') if dest.startswith('u') and source.startswith('s') else ('',))
}


# PTX defines add, sub and mul without a rounding modifier as nearest-even, but
# ptxas may fuse an unqualified product into an unqualified sum, across asm
# statements and C++ code too (docs/PTX_DEFAULT_ROUNDING.md). The sums CUB writes,
# add.f32 and add.f64, are lowered as before; the others need --fmad-off.
DEFAULT_ROUNDING = {name.replace('.rn', '', 1): form for name, form in {**ARITHMETIC, **MIXED}.items()
                    if name.startswith(('add.rn.', 'sub.rn.', 'mul.rn.'))}
SCALAR.update(DEFAULT_ROUNDING)
CUB_SUMS = {'add.f32', 'add.f64'}


def integer_conversions():
    """All 102 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.9 integer-to-integer cvt[.sat] forms."""
    types = [
        ('u8', 'b', '::uint8_t', False, 0, (1 << 8) - 1),
        ('s8', 'b', '::uint8_t', True, -(1 << 7), (1 << 7) - 1),
        ('u16', 'h', '::uint16_t', False, 0, (1 << 16) - 1),
        ('s16', 'h', '::uint16_t', True, -(1 << 15), (1 << 15) - 1),
        ('u32', 'r', '::uint32_t', False, 0, (1 << 32) - 1),
        ('s32', 'r', '::uint32_t', True, -(1 << 31), (1 << 31) - 1),
        ('u64', 'l', '::uint64_t', False, 0, (1 << 64) - 1),
        ('s64', 'l', '::uint64_t', True, -(1 << 63), (1 << 63) - 1),
    ]
    for sat in (False, True):
        for dt, dk, dty, ds, dmin, dmax in types:
            for st, sk, sty, ss, smin, smax in types:
                if sat and dmin <= smin and dmax >= smax:
                    continue  # 26 redundant .sat forms rejected by ptxas sm_121a
                op = f'cvt{".sat" if sat else ""}.{dt}.{st}'
                fn = f'::emu::ptx::cvtint::convert<{dty}, {str(ds).lower()}, {sty}, {str(ss).lower()}, {str(sat).lower()}>'
                yield op, (dk + sk, fn)


# Byte and short integers use the low bits of the 16-bit inline register.
for dest, reg, dtype in (('f32', 'f', 'float'), ('f64', 'd', 'double')):
    for source, stype in (('s8', '::int8_t'), ('u8', '::uint8_t'),
                          ('s16', '::int16_t'), ('u16', '::uint16_t')):
        for suffix, sat in (('', 'false'), ('.sat', 'true')):
            op = f'cvt.rn{suffix}.{dest}.{source}'
            SCALAR[op] = (reg + 'h', f'::emu::ptx::narrow_int_to_float<{dtype}, {stype}, {sat}>')


SCALAR.update(integer_conversions())

for dtype, exponent, fraction, reg in (
        ('e2m1x2', 2, 1, 'b'), ('e2m3x2', 2, 3, 'h'), ('e3m2x2', 3, 2, 'h')):
    for modifier, relu in (('', 'false'), ('.relu', 'true')):
        SCALAR[f'cvt.rn.satfinite{modifier}.{dtype}.f32'] = (
            reg + 'ff', f'::emu::ptx::fp32_to_fp46_pair<{exponent}, {fraction}, {relu}>')


# Register widths explicitly verified for a byte or halfword conversion
# from a word-sized source. Other scalar instructions still match exactly.
WIDE_INT_DESTS = {
    f'cvt{sat}.{dest}.{source}': dest.startswith('s')
    for sat in ('', '.sat') for dest in ('s8', 'u8', 's16', 'u16') for source in ('s32', 'u32')
}

# Integer cvt with an 8-bit source or destination type takes any register at least as wide as each
# type (tests/ptx_cvt_byte_regs: all 288 such register shapes on GB10). The source is the low bits
# of its register; the destination is extended to its register by the signedness of its type.
BYTE_INT_CVT = {op: dest.startswith('s') for op in dict(integer_conversions())
                for dest, source in [op.split('.')[-2:]] if '8' in (dest[1:], source[1:])}
REG_WIDTH = {'b': 8, 'h': 16, 'r': 32, 'l': 64}



# Scalar video instructions with a secondary operation, as a GB10 gives them (tests/ptx_video_scalar_secondary): 178 of the
# 240 forms. The other 62 stay refused: a GB10 gives them other words than the PTX ISA rule (GB10 job 3183).
VIDEO_SECONDARY_REFUSED = frozenset((
    'vadd.u32.u32.u32.min', 'vadd.u32.u32.u32.max', 'vadd.u32.u32.u32.sat.add', 'vadd.u32.u32.u32.sat.min',
    'vadd.u32.u32.u32.sat.max', 'vadd.u32.u32.s32.min', 'vadd.u32.u32.s32.max', 'vadd.u32.u32.s32.sat.add',
    'vadd.u32.u32.s32.sat.min', 'vadd.u32.u32.s32.sat.max', 'vadd.u32.s32.u32.min', 'vadd.u32.s32.u32.max',
    'vadd.u32.s32.u32.sat.add', 'vadd.u32.s32.u32.sat.min', 'vadd.u32.s32.u32.sat.max', 'vadd.u32.s32.s32.min',
    'vadd.u32.s32.s32.max', 'vadd.u32.s32.s32.sat.min', 'vadd.u32.s32.s32.sat.max', 'vadd.s32.u32.u32.min',
    'vadd.s32.u32.u32.max', 'vadd.s32.u32.s32.min', 'vadd.s32.u32.s32.max', 'vadd.s32.s32.u32.min',
    'vadd.s32.s32.u32.max', 'vadd.s32.s32.s32.min', 'vadd.s32.s32.s32.max', 'vsub.u32.u32.u32.min',
    'vsub.u32.u32.u32.max', 'vsub.u32.u32.u32.sat.min', 'vsub.u32.u32.u32.sat.max', 'vsub.u32.u32.s32.min',
    'vsub.u32.u32.s32.max', 'vsub.u32.u32.s32.sat.add', 'vsub.u32.u32.s32.sat.min', 'vsub.u32.u32.s32.sat.max',
    'vsub.u32.s32.u32.min', 'vsub.u32.s32.u32.max', 'vsub.u32.s32.s32.min', 'vsub.u32.s32.s32.max',
    'vsub.u32.s32.s32.sat.min', 'vsub.u32.s32.s32.sat.max', 'vsub.s32.u32.u32.min', 'vsub.s32.u32.u32.max',
    'vsub.s32.u32.s32.min', 'vsub.s32.u32.s32.max', 'vsub.s32.s32.u32.min', 'vsub.s32.s32.u32.max',
    'vsub.s32.s32.s32.min', 'vsub.s32.s32.s32.max', 'vabsdiff.u32.u32.s32.sat.add', 'vabsdiff.u32.u32.s32.sat.max',
    'vabsdiff.u32.s32.u32.sat.add', 'vabsdiff.u32.s32.u32.sat.max', 'vmin.u32.u32.s32.min', 'vmin.u32.u32.s32.max',
    'vmin.u32.s32.u32.min', 'vmin.u32.s32.u32.max', 'vmin.u32.s32.s32.min', 'vmin.u32.s32.s32.max',
    'vmax.u32.s32.s32.min', 'vmax.u32.s32.s32.max',
))


def video_secondary_forms():
    import itertools
    refused = VIDEO_SECONDARY_REFUSED
    ns = '::emu::ptx::video_secondary::'
    for op, kind in (('vadd', 'add'), ('vsub', 'sub'), ('vabsdiff', 'absdiff'), ('vmin', 'min'), ('vmax', 'max')):
        for d, a, b in itertools.product(('u32', 's32'), repeat=3):
            for sat in ('', '.sat'):
                for op2, kind2 in (('add', 'plus'), ('min', 'lower'), ('max', 'upper')):
                    name = f'{op}.{d}.{a}.{b}{sat}.{op2}'
                    if name not in refused:
                        s = [str(t == 's32').lower() for t in (d, a, b)]
                        yield name, ('rrrr', f'{ns}word<{s[0]}, {s[1]}, {s[2]}, {ns}{kind}, {str(bool(sat)).lower()}, {ns}{kind2}>')


SCALAR.update(video_secondary_forms())


# Scalar signed or unsigned 16-bit integers to FP16/BF16.
for dest, bfloat in (('f16', 'false'), ('bf16', 'true')):
    for source, ctype in (('s16', '::int16_t'), ('u16', '::uint16_t')):
        for ptx, mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru')):
            for suffix, sat in (('', 'false'), ('.sat', 'true')) if dest == 'f16' else (('', 'false'),):
                op = f'cvt.{ptx}{suffix}.{dest}.{source}'
                fn = f'::emu::ptx::int16_to_short<{ctype}, {bfloat}, ::emu::rounding::{mode}, {sat}>'
                SCALAR[op] = ('hh', fn)


def integer_arithmetic_forms():
    """PTX ISA 9.5 Section 9.7.1 integer arithmetic forms accepted by ptxas for sm_121a."""
    ns = '::emu::ptx::intops::'
    all_types = [('u16', 'h', 'false'), ('s16', 'h', 'true'),
                 ('u32', 'r', 'false'), ('s32', 'r', 'true'),
                 ('u64', 'l', 'false'), ('s64', 'l', 'true')]
    for t, k, s in all_types:
        yield f'add.{t}', (k * 3, f'{ns}add')
        yield f'sub.{t}', (k * 3, f'{ns}sub')
        yield f'mul.lo.{t}', (k * 3, f'{ns}mul_lo')
        yield f'mul.hi.{t}', (k * 3, f'{ns}mul_hi<{s}>')
        yield f'mad.lo.{t}', (k * 4, f'{ns}mad_lo')
        yield f'mad.hi.{t}', (k * 4, f'{ns}mad_hi<{s}>')
        yield f'div.{t}', (k * 3, f'{ns}div_int<{s}>')
        yield f'rem.{t}', (k * 3, f'{ns}rem_int<{s}>')
        yield f'min.{t}', (k * 3, f'{ns}min_int<{s}>')
        yield f'max.{t}', (k * 3, f'{ns}max_int<{s}>')
        if s == 'true':
            yield f'abs.{t}', (k * 2, f'{ns}abs_s')
            yield f'neg.{t}', (k * 2, f'{ns}neg_s')
    for t, k, wk, s in [('u16', 'h', 'r', 'false'), ('s16', 'h', 'r', 'true'),
                        ('u32', 'r', 'l', 'false'), ('s32', 'r', 'l', 'true')]:
        yield f'mul.wide.{t}', (wk + k * 2, f'{ns}mul_wide<{s}>')
        yield f'mad.wide.{t}', (wk + k * 2 + wk, f'{ns}mad_wide<{s}>')
    for t, s in [('u32', 'false'), ('s32', 'true')]:
        for mode, hi in [('lo', 'false'), ('hi', 'true')]:
            yield f'mul24.{mode}.{t}', ('rrr', f'{ns}mul24<{s}, {hi}>')
            yield f'mad24.{mode}.{t}', ('rrrr', f'{ns}mad24<{s}, {hi}>')
        yield f'sad.{t}', ('rrrr', f'{ns}sad<{s}>')
    # sad on 16- and 64-bit registers and cvt.pack.sat, as a GB10 gives them (tests/ptx_sad_pack).
    for t, k in (('u16', 'h'), ('s16', 'h'), ('u64', 'l'), ('s64', 'l')):
        yield f'sad.{t}', (k * 4, f'{ns}sad_wide<{TYPES[k]}, {str(t[0] == "s").lower()}>')
    for t in ('u16', 's16'):
        yield f'cvt.pack.sat.{t}.s32', ('rrr', f'{ns}pack_sat<16, {str(t[0] == "s").lower()}>')
    for t in ('u2', 's2', 'u4', 's4', 'u8', 's8'):
        yield f'cvt.pack.sat.{t}.s32.b32', ('rrrr', f'{ns}pack_sat_c<{t[1:]}, {str(t[0] == "s").lower()}>')
    yield 'add.sat.s32', ('rrr', f'{ns}add_sat_s32')
    yield 'sub.sat.s32', ('rrr', f'{ns}sub_sat_s32')
    yield 'mad.hi.sat.s32', ('rrrr', f'{ns}mad_hi_sat_s32')
    yield 'mad24.hi.sat.s32', ('rrrr', f'{ns}mad24_hi_sat_s32')
    yield 'min.relu.s32', ('rrr', f'{ns}min_relu_s32')
    yield 'max.relu.s32', ('rrr', f'{ns}max_relu_s32')
    # SIMD video add and subtract with every lane of d written, as a GB10 gives them (tests/ptx_video_simd_add).
    for op, bits, sub, sats in (('vadd2', 16, 'false', ('', '.sat')), ('vsub2', 16, 'true', ('',)),
                                ('vadd4', 8, 'false', ('', '.sat')), ('vsub4', 8, 'true', ('',))):
        for t in ('u32', 's32'):
            for sat in sats:
                yield f'{op}.{t}.{t}.{t}{sat}', ('rrrr', f'::emu::ptx::video::simd_add<{bits}, {str(t[0] == "s").lower()}, {sub}, {str(bool(sat)).lower()}>')


INT_ARITH = dict(integer_arithmetic_forms())
# Forms that main already lowers keep their lowering; the GB10 replay of these forms holds both.
SCALAR.update({op: form for op, form in INT_ARITH.items() if op not in SCALAR})


# Physical register bindings used by CUDA's saturated byte conversions
# that are not covered by the word-source or word-destination families.
MIXED_SAT_BYTE = {
    f'cvt.sat.{dest}.{src}': ('r' + physical, dest == 's8')
    for src, physical in (('s8', 'r'), ('u8', 'r'), ('s16', 'h'), ('u16', 'h'),
                          ('s64', 'l'), ('u64', 'l'))
    for dest in ('s8', 'u8') if dest != src
}
MIXED_SAT_BYTE['cvt.sat.u16.s8'] = ('hr', False)


def shared_conversion(expr):
    """Recognize only a cast of a complete call, not arithmetic on its low word."""
    cast = re.match(r'\(\s*(?:uint32_t|unsigned(?:\s+int)?)\s*\)\s*(__cvta_generic_to_shared\s*\()', expr)
    if cast:
        depth = 1
        for match in TOKEN.finditer(expr, cast.end()):
            depth += (match[0] == '(') - (match[0] == ')')
            if not depth:
                if match.end() == len(expr):
                    return expr[cast.start(1):]
                return None
    return None


# The private v0 subset uses CTA scope. Local tokens never escape to C++.
MB_SPACE = ('', '.shared', '.shared::cta')
MB_INIT = {f'mbarrier.init{space}.b64' for space in MB_SPACE}
MB_INVAL = {f'mbarrier.inval{space}.b64' for space in MB_SPACE}
MB_COPY = {f'cp.async.mbarrier.arrive{space}.b64' for space in MB_SPACE}
MB_ARRIVE = {f'mbarrier.{name}{partial}{order}{space}.b64': (name.endswith('_drop'), bool(partial))
             for name in ('arrive', 'arrive_drop') for partial in ('', '.noComplete')
             for order in ('', '.release.cta') for space in MB_SPACE}
MB_WAIT = {f'mbarrier.{name}{parity}{order}{space}.b64': (name == 'try_wait', bool(parity))
           for name in ('test_wait', 'try_wait') for parity in ('', '.parity')
           for order in ('', '.acquire.cta') for space in MB_SPACE}
MB_OPS = set(MB_ARRIVE) | set(MB_WAIT) | MB_INIT | MB_INVAL | MB_COPY | {'mbarrier.pending_count.b64'}


# The scale register has one UE8M0 byte per output byte.
for _source, _args in (('f32', 'hffh'), ('bf16x2', 'hrh')):
    for _relu, _flag in (('', 'false'), ('.relu', 'true')):
        _op = f'cvt.rn.satfinite{_relu}.scaled::n2::ue8m0.s2f6x2.{_source}'
        SCALAR[_op] = (_args, f'::emu::ptx::scaled_s2f6<{_flag}>')


# FP8 pairs expand with an independent UE8M0 scale in each lane.
for _fmt, _fraction in (('e4m3', 3), ('e5m2', 2)):
    for _policy in ('', '.relu', '.satfinite', '.relu.satfinite'):
        _name = f'cvt.rn{_policy}.scaled::n2::ue8m0.bf16x2.{_fmt}x2'
        _flags = ', '.join(str(mod in _policy).lower() for mod in ('.relu', '.satfinite'))
        SCALAR[_name] = ('rhh', f'::emu::ptx::expand_scaled_fp8<{_fraction}, {_flags}>')

# FP6 lanes have zero padding and each has its own UE8M0 scale.
for _fmt, _fraction in (('e2m3', 3), ('e3m2', 2)):
    for _policy in ('', '.relu', '.satfinite', '.relu.satfinite'):
        _name = f'cvt.rn{_policy}.scaled::n2::ue8m0.bf16x2.{_fmt}x2'
        _flags = ', '.join(str(mod in _policy).lower() for mod in ('.relu', '.satfinite'))
        SCALAR[_name] = ('rhh', f'::emu::ptx::expand_scaled_fp6<{_fraction}, {_flags}>')

# S2F6 pairs decode with separate UE8M0 multiplication in each lane.
for _policy in ('', '.relu', '.satfinite', '.satfinite.relu'):
    _name = f'cvt.rn{_policy}.scaled::n2::ue8m0.bf16x2.s2f6x2'
    _flags = ', '.join(str(mod in _policy).lower() for mod in ('.relu', '.satfinite'))
    SCALAR[_name] = ('rhh', f'::emu::ptx::expand_scaled_s2f6<{_flags}>')

# FP32 to signed and unsigned 8-bit integers, including input FTZ.
for dest, ctype in (('s8', '::int8_t'), ('u8', '::uint8_t')):
    for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
        for suffix, ftz in (('', 'false'), ('.ftz', 'true')):
            op = f'cvt.{ptx}{suffix}.{dest}.f32'
            fn = f'::emu::ptx::float_to_byte<{ctype}, ::emu::rounding::{mode}, {ftz}>'
            SCALAR[op] = ('hf', fn)


# Moves, lane-wise integer arithmetic and comparisons. A bit type can
# transport a float without any numeric conversion. Use unsigned storage
# for signed lanes and compare after flipping their sign bit.
BY_WIDTH = {8: 'b', 16: 'h', 32: 'r', 64: 'l', 128: 'q'}
for sign in 'su':
    for width in (16, 32, 64):
        LOCAL[f'.{sign}{width}'] = BY_WIDTH[width]
SELECT_TYPES = {f'{sign}{width}' for sign in 'bsu' for width in (16, 32, 64)} | {'f32', 'f64'}
SELECT = {'selp.' + t: t for t in SELECT_TYPES}
MOVES = {'mov.' + t: t for t in SELECT_TYPES | {'b128', 'pred'}}
INTEGER_RELATIONS = {
    'eq': '==', 'ne': '!=', 'lt': '<', 'le': '<=', 'gt': '>', 'ge': '>=',
    'lo': '<', 'ls': '<=', 'hi': '>', 'hs': '>='}


def integer_tests():
    table = {}
    for w in (16, 32, 64):
        for sign, cmp in [('s', 'eq ne lt le gt ge'), ('b', 'eq ne'), ('u', 'eq ne lt le gt ge lo ls hi hs')]:
            t = f'{sign}{w}'
            for relation in cmp.split():
                for op in ('', '.and', '.or', '.xor'):
                    for dest in ('pred', 'u32', 's32', 'f32'):
                        name = 'setp.' + relation + op if dest == 'pred' else 'set.' + relation + op + '.' + dest
                        table[name + '.' + t] = t, relation, op, dest
    return table


def integer_lanes():
    table = {}
    for t, w, kind in [('16', 16, 'h'), ('32', 32, 'r'), ('64', 64, 'l'),
                       ('16x2', 16, 'r'), ('8x4', 8, 'r')]:
        for op in ('min', 'max', 'add'):
            for sign in 'su':
                table[op + '.' + sign + t] = kind, w, op, sign == 's', False
            if op != 'add' and t in ('32', '16x2', '8x4'):
                for spelling in (f'{op}.relu.s{t}', f'{op}.s{t}.relu'):
                    table[spelling] = kind, w, op, True, True
    return table


INTEGER_TESTS = integer_tests()
# Keep any scalar implementation already present on the main branch.
INTEGER_LANES = {op: desc for op, desc in integer_lanes().items() if op not in SCALAR}


def bit_operations():
    """Exact operand widths. No implicit promotions across a PTX register."""
    table = {}
    ns = '::emu::ptx::bitops::'

    def add(op, kinds, function):
        table[op] = kinds, ns + function

    for suffix, k in [('32', 'r'), ('64', 'l')]:
        add('brev.b' + suffix, k * 2, 'reverse')
        add('clz.b' + suffix, 'r' + k, 'leading')
        add('popc.b' + suffix, 'r' + k, 'count_ones')
        add('bfi.b' + suffix, k * 3 + 'rr', 'insert')
        for s, signed in [('s', 'true'), ('u', 'false')]:
            add('bfe.' + s + suffix, k * 2 + 'rr', f'extract<{signed}>')
            for tag, shift in [('', 'false'), ('.shiftamt', 'true')]:
                add(f'bfind{tag}.{s}{suffix}', 'r' + k, f'find<{signed}, {shift}>')
    add('fns.b32', 'rrrr', 'nth')
    for mode, clamp in [('wrap', 'false'), ('clamp', 'true')]:
        add(f'bmsk.{mode}.b32', 'rrr', f'mask<{clamp}>')
        for s, flag in [('s', 'true'), ('u', 'false')]:
            add(f'szext.{mode}.{s}32', 'rrr', f'size_extend<{flag}, {clamp}>')
        for side, left in [('l', 'true'), ('r', 'false')]:
            add(f'shf.{side}.{mode}.b32', 'rrrr', f'funnel<{left}, {clamp}>')
    for suffix, k in [('16', 'h'), ('32', 'r'), ('64', 'l')]:
        add('shl.b' + suffix, k * 2 + 'r', 'left')
        for kind in 'bus':
            add('shr.' + kind + suffix, k * 2 + 'r', f'right<{str(kind == "s").lower()}>')
        for name, symbol in [('and', '&'), ('or', '|'), ('xor', '^'), ('not', '~'), ('cnot', '!')]:
            table[f'{name}.b{suffix}'] = (k * (2 if symbol in '~!' else 3), symbol)
    for name, symbol in [('and', '&&'), ('or', '||'), ('xor', '!='), ('not', '!')]:
        table[f'{name}.pred'] = ('pp' if symbol == '!' else 'ppp', symbol)
    for mode in ('generic', 'f4e', 'b4e', 'rc8', 'rc16', 'ecl', 'ecr'):
        op = 'prmt.b32' + ('' if mode == 'generic' else '.' + mode)
        add(op, 'rrrr', f'permute<{ns}Perm::{mode}>')
    for variant in ('dp4a', 'dp2a.lo', 'dp2a.hi'):
        for a in 'su':
            for b in 'su':
                flags = variant != 'dp4a', variant.endswith('.hi'), a == 's', b == 's'
                add(f'{variant}.{a}32.{b}32', 'rrrr', 'dot<' + ', '.join(str(v).lower() for v in flags) + '>')
    return table


BIT_OPS = bit_operations()
LOP3 = {'lop3.b32': None, 'lop3.or.b32': '||', 'lop3.and.b32': '&&'}


def global_ldst_forms():
    """All 171 missing (172 total with ld.global.u32 in LOADS) ptxas sm_121a plain/.volatile global ld/st forms,
    including Blackwell 256-bit .v4.{b64,u64,s64,f64} loads and stores."""
    table = {}
    types = [
        ('b8', 1, False), ('u8', 1, False), ('s8', 1, True),
        ('b16', 2, False), ('u16', 2, False), ('s16', 2, True),
        ('b32', 4, False), ('u32', 4, False), ('s32', 4, True), ('f32', 4, False),
        ('b64', 8, False), ('u64', 8, False), ('s64', 8, True), ('f64', 8, False),
        ('b128', 16, False),
    ]
    for dirm in ('ld', 'st'):
        for qual in ('', '.volatile'):
            volatile = qual == '.volatile'
            for vec, n in (('', 1), ('.v2', 2), ('.v4', 4)):
                for t, width, signed in types:
                    if t == 'b128' and n > 1:
                        continue
                    op = f'{dirm}{qual}.global{vec}.{t}'
                    if op == 'ld.global.u32':
                        continue  # already handled in LOADS
                    table[op] = (dirm == 'ld', n, t, width, signed, volatile)
    return table


GLOBAL_LDST = global_ldst_forms()


def atom_order_forms():
    """All 1,170 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.12 ordered/scoped integer scalar atom/red forms."""
    table = {}
    op_types = [
        ('add', 'Add', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False)]),
        ('min', 'Min', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('max', 'Max', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('inc', 'Inc', [('u32', 'r', False)]),
        ('dec', 'Dec', [('u32', 'r', False)]),
        ('and', 'And', [('b32', 'r', False), ('b64', 'l', False)]),
        ('or',  'Or',  [('b32', 'r', False), ('b64', 'l', False)]),
        ('xor', 'Xor', [('b32', 'r', False), ('b64', 'l', False)]),
        ('exch', 'Exch', [('b32', 'r', False), ('b64', 'l', False)]),
        ('cas',  'Cas',  [('b32', 'r', False), ('b64', 'l', False)]),
    ]
    orders = [
        ('relaxed', '::emu::ptx::atom_order::Order::Relaxed'),
        ('acquire', '::emu::ptx::atom_order::Order::Acquire'),
        ('release', '::emu::ptx::atom_order::Order::Release'),
        ('acq_rel', '::emu::ptx::atom_order::Order::AcqRel'),
    ]
    for sem, ord_expr in orders:
        for scope in ('cta', 'gpu', 'sys'):
            for sp in ('global', 'shared', 'shared::cta'):
                shared = sp != 'global'
                for op_name, enum_name, tys in op_types:
                    for ty, vk, signed in tys:
                        table[f'atom.{sem}.{scope}.{sp}.{op_name}.{ty}'] = (
                            False, enum_name, vk, signed, shared, ord_expr
                        )
                        if sem in ('relaxed', 'release') and op_name not in ('exch', 'cas'):
                            table[f'red.{sem}.{scope}.{sp}.{op_name}.{ty}'] = (
                                True, enum_name, vk, signed, shared, ord_expr
                            )
    return table


ATOM_ORDER = atom_order_forms()


def local_ldst_forms():
    """All 156 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 plain/.volatile local ld/st forms."""
    table = {}
    types = [
        ('b8', 1, False), ('u8', 1, False), ('s8', 1, True),
        ('b16', 2, False), ('u16', 2, False), ('s16', 2, True),
        ('b32', 4, False), ('u32', 4, False), ('s32', 4, True), ('f32', 4, False),
        ('b64', 8, False), ('u64', 8, False), ('s64', 8, True), ('f64', 8, False),
        ('b128', 16, False),
    ]
    for dirm in ('ld', 'st'):
        for qual in ('', '.volatile'):
            volatile = qual == '.volatile'
            for vec, n in (('', 1), ('.v2', 2), ('.v4', 4)):
                for t, width, signed in types:
                    if width * n > 16:
                        continue
                    table[f'{dirm}{qual}.local{vec}.{t}'] = (dirm == 'ld', n, t, width, signed, volatile)
    return table


LOCAL_LDST = local_ldst_forms()


def atom_scalar_forms():
    """All 126 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.12 plain integer scalar atom/red forms."""
    table = {}
    op_types = [
        ('add', 'Add', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False)]),
        ('min', 'Min', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('max', 'Max', [('u32', 'r', False), ('s32', 'r', True), ('u64', 'l', False), ('s64', 'l', True)]),
        ('inc', 'Inc', [('u32', 'r', False)]),
        ('dec', 'Dec', [('u32', 'r', False)]),
        ('and', 'And', [('b32', 'r', False), ('b64', 'l', False)]),
        ('or',  'Or',  [('b32', 'r', False), ('b64', 'l', False)]),
        ('xor', 'Xor', [('b32', 'r', False), ('b64', 'l', False)]),
        ('exch', 'Exch', [('b32', 'r', False), ('b64', 'l', False)]),
        ('cas',  'Cas',  [('b32', 'r', False), ('b64', 'l', False)]),
    ]
    for sp in ('global', 'shared', 'shared::cta'):
        shared = sp != 'global'
        for op_name, enum_name, tys in op_types:
            for ty, vk, signed in tys:
                table[f'atom.{sp}.{op_name}.{ty}'] = (False, enum_name, vk, signed, shared)
                if op_name not in ('exch', 'cas'):
                    table[f'red.{sp}.{op_name}.{ty}'] = (True, enum_name, vk, signed, shared)
    return table


ATOM_SCALAR = atom_scalar_forms()


def mem_order_forms():
    """All 528 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 memory-ordered ld/st forms of global, shared and shared::cta memory. .cluster
    orders as .gpu does here: one device, and a cluster is in it. The 44 forms of shared::cluster are not here."""
    table = {}
    types = [
        ('b16', 'h', '::uint16_t'), ('u16', 'h', '::uint16_t'), ('s16', 'h', '::uint16_t'),
        ('b32', 'r', '::uint32_t'), ('u32', 'r', '::uint32_t'), ('s32', 'r', '::uint32_t'), ('f32', 'f', '::uint32_t'),
        ('b64', 'l', '::uint64_t'), ('u64', 'l', '::uint64_t'), ('s64', 'l', '::uint64_t'), ('f64', 'd', '::uint64_t'),
    ]
    for dirm, sems in [('ld', [('relaxed', '::emu::ptx::memorder::Order::Relaxed'), ('acquire', '::emu::ptx::memorder::Order::Acquire')]),
                       ('st', [('relaxed', '::emu::ptx::memorder::Order::Relaxed'), ('release', '::emu::ptx::memorder::Order::Release')])]:
        for sem, order in sems:
            for scope in ('cta', 'cluster', 'gpu', 'sys'):
                for sp in ('global', 'shared', 'shared::cta'):
                    shared = sp != 'global'
                    for t, k, raw in types:
                        table[f'{dirm}.{sem}.{scope}.{sp}.{t}'] = (dirm == 'ld', k, raw, shared, order)
    return table


MEM_ORDER = mem_order_forms()


def shared_ldst_forms():
    """All 312 ptxas sm_121a-accepted PTX ISA 9.5 Section 9.7.8 plain and .volatile shared ld/st forms."""
    table = {}
    types = [
        ('b8', 1, False), ('u8', 1, False), ('s8', 1, True),
        ('b16', 2, False), ('u16', 2, False), ('s16', 2, True),
        ('b32', 4, False), ('u32', 4, False), ('s32', 4, True), ('f32', 4, False),
        ('b64', 8, False), ('u64', 8, False), ('s64', 8, True), ('f64', 8, False),
        ('b128', 16, False),
    ]
    for dirm in ('ld', 'st'):
        for qual in ('', '.volatile'):
            volatile = qual == '.volatile'
            for sp in ('shared', 'shared::cta'):
                for vec, n in (('', 1), ('.v2', 2), ('.v4', 4)):
                    for t, width, signed in types:
                        if width * n > 16:
                            continue
                        table[f'{dirm}{qual}.{sp}{vec}.{t}'] = (dirm == 'ld', n, t, width, signed, volatile)
    return table


WIDE_DOUBLE_TO_HALF = {
    f'cvt.{rnd}{policy}.f16.f64': (
        f'::emu::ptx::narrow_double_to_wide_half<::emu::rounding::{mode}, {str(bool(policy)).lower()}>')
    for rnd, mode in (('rn', 'rn'), ('rz', 'rz'), ('rm', 'rd'), ('rp', 'ru'))
    for policy in ('', '.sat')
}


SHARED_LDST = shared_ldst_forms()
LOCAL_DISPLACED_OPS = {
    op.replace('.shared.', '.local.'): shape
    for op, shape in SHARED_LDST.items() if '.shared.' in op
}



# The entry parameter address is a 64-bit state-space register, not a symbol
# or an argument slot in a called device function.
ENTRY_PARAM_LD = {
    f'ld{qual}.{space}.{op[10:]}': (count, field)
    for op, (_, count, field, _, _, _) in SHARED_LDST.items()
    if op.startswith('ld.shared.')
    for qual in ('', '.weak')
    for space in ('param', 'param::entry')
}

for dtype, e5 in (('e4m3x2', 'false'), ('e5m2x2', 'true')):
    for modifier, relu in (('', 'false'), ('.relu', 'true')):
        SCALAR[f'cvt.rn.satfinite{modifier}.{dtype}.bf16x2'] = (
            'hr', f'::emu::ptx::bf16_to_fp8_pair<{e5}, {relu}>')



# Round either 16-bit floating format to a signed or unsigned int32.
for source, bf in (('f16', 'false'), ('bf16', 'true')):
    for dest, ctype in (('s32', '::int32_t'), ('u32', '::uint32_t')):
        for ptx, mode in (('rni', 'rn'), ('rzi', 'rz'), ('rmi', 'rd'), ('rpi', 'ru')):
            op = f'cvt.{ptx}.{dest}.{source}'
            SCALAR[op] = ('rh', f'::emu::ptx::short_to_int32<{ctype}, {bf}, ::emu::rounding::{mode}>')


def carry_operations():
    """PTX ISA 9.5 Section 9.7.2 extended-precision carry-chain forms accepted by ptxas for sm_121a (56 forms)."""
    ns = '::emu::ptx::carry::'
    table = {}
    t32_64 = [('u32', 'r', 'false'), ('s32', 'r', 'true'), ('u64', 'l', 'false'), ('s64', 'l', 'true')]
    t_all = [('u16', 'h', 'false'), ('s16', 'h', 'true')] + t32_64
    for t, k, s in t32_64:
        table[f'add.cc.{t}'] = (k * 3, f'{ns}add_cc', False, True)
        table[f'addc.cc.{t}'] = (k * 3, f'{ns}addc<true>', True, True)
        table[f'sub.cc.{t}'] = (k * 3, f'{ns}sub_cc', False, True)
        table[f'subc.cc.{t}'] = (k * 3, f'{ns}subc<true>', True, True)
        table[f'mad.lo.cc.{t}'] = (k * 4, f'{ns}mad_lo_cc', False, True)
        table[f'mad.hi.cc.{t}'] = (k * 4, f'{ns}mad_hi_cc<{s}>', False, True)
        table[f'madc.lo.cc.{t}'] = (k * 4, f'{ns}madc_lo<true>', True, True)
        table[f'madc.hi.cc.{t}'] = (k * 4, f'{ns}madc_hi<{s}, true>', True, True)
    for t, k, s in t_all:
        table[f'addc.{t}'] = (k * 3, f'{ns}addc<false>', True, False)
        table[f'subc.{t}'] = (k * 3, f'{ns}subc<false>', True, False)
        table[f'madc.lo.{t}'] = (k * 4, f'{ns}madc_lo<false>', True, False)
        table[f'madc.hi.{t}'] = (k * 4, f'{ns}madc_hi<{s}, false>', True, False)
    return table


GENERIC_DISPLACED_OPS = {
    op.replace('.shared.', '.'): shape
    for op, shape in SHARED_LDST.items() if '.shared.' in op
}
for _dir in ('ld', 'st'):
    for _qual in ('', '.volatile'):
        for _count, _width in ((4, 8), (8, 4)):
            for _kind in 'busf':
                _field = f'{_kind}{_width * 8}'
                GENERIC_DISPLACED_OPS[f'{_dir}{_qual}.v{_count}.{_field}'] = (
                    _dir == 'ld', _count, _field, _width, _kind == 's', bool(_qual))


CARRY_OPS = carry_operations()
CONST_DISPLACED_OPS = {
    op.replace('.shared.', '.const.'): shape[1:5]
    for op, shape in SHARED_LDST.items() if op.startswith('ld.shared.')
}
for sign in 'us':
    SCALAR.setdefault(f'add.{sign}32', ('rrr', '::emu::ptx::sum<::uint32_t>'))
    SCALAR.setdefault(f'add.{sign}64', ('lll', '::emu::ptx::sum<::uint64_t>'))
SCALAR['add.sat.u32'] = ('rrr', '::emu::ptx::saturating_add_u32')
SCALAR.setdefault('cvt.u16.u8', ('hb', '::uint16_t'))
SCALAR.setdefault('cvt.u8.u16', ('bh', '::uint8_t'))
# The scalar sums above take their own route; the lane table keeps only the others.
for op in INTEGER_LANES.keys() & SCALAR.keys():
    del INTEGER_LANES[op]


# Same-format floating conversions without integer rounding. Bare FP32
# and FP64 are absent: their NaN bits vary with ptxas optimization.
for op, reg, dtype, uint, fraction, flush, sat in (
    ('f16.f16', 'h', '::uint16_t', '::uint16_t', 10, 'false', 'false'),
    ('sat.f16.f16', 'h', '::uint16_t', '::uint16_t', 10, 'false', 'true'),
    ('bf16.bf16', 'h', '::uint16_t', '::uint16_t', 7, 'false', 'false'),
    ('ftz.f32.f32', 'f', 'float', '::uint32_t', 23, 'true', 'false'),
    ('sat.f32.f32', 'f', 'float', '::uint32_t', 23, 'false', 'true'),
    ('ftz.sat.f32.f32', 'f', 'float', '::uint32_t', 23, 'true', 'true'),
    ('sat.f64.f64', 'd', 'double', '::uint64_t', 52, 'false', 'true'),
):
    SCALAR[f'cvt.{op}'] = (reg * 2, f'::emu::ptx::fp_self_convert<{dtype}, {uint}, {fraction}, {flush}, {sat}>')
# The add.sat forms accepted by ptxas for sm_121a: s32 and u32 (u32 above), and per lane
# for s16x2/u16x2 and s8x4/u8x4, which libcu++ uses for cuda::std::saturating_add.
for bits, lanes in ((32, ''), (16, 'x2'), (8, 'x4')):
    for sign in 'su':
        SCALAR.setdefault(f'add.sat.{sign}{bits}{lanes}', ('rrr', f'::emu::ptx::add_sat<{bits}, {str(sign == "s").lower()}>'))


# Float-to-integer cvt already clamps to the destination type on GB10, so .sat changes no result
# (tests/ptx_cvt_sat: all 80 forms equal their plain form on every captured row).
for _mode in ('rni', 'rzi', 'rmi', 'rpi'):
    for _src, _ftz, _dests in (('f32', ('', '.ftz'), ('s8', 'u8', 's16', 'u16')), ('f64', ('',), ('s8', 'u8', 's16', 'u16')),
                               ('f16', ('',), ('s8', 'u8', 's16', 'u16', 's32', 'u32', 's64', 'u64'))):
        for _f in _ftz:
            for _dest in _dests:
                SCALAR.setdefault(f'cvt.{_mode}{_f}.sat.{_dest}.{_src}', SCALAR[f'cvt.{_mode}{_f}.{_dest}.{_src}'])

# Integers of 8 and 16 bits are exact in FP16 (8-bit only), FP32 and FP64, so the rounding mode changes no result
# (tests/ptx_cvt_narrow_int: all 65,536 register words on GB10). An 8-bit source is the low byte of its register.
for _mode in ('rn', 'rz', 'rm', 'rp'):
    for _src in ('s8', 'u8'):
        SCALAR.setdefault(f'cvt.{_mode}.f16.{_src}', ('hh', f'::emu::ptx::byte_to_half<::{"int" if _src[0] == "s" else "uint"}8_t>'))
    for _dest in ('f32', 'f64'):
        for _src in ('s8', 'u8', 's16', 'u16'):
            SCALAR.setdefault(f'cvt.{_mode}.{_dest}.{_src}', SCALAR[f'cvt.rn.{_dest}.{_src}'])

# FP32 to FP16 with .sat: the plain result clamped to [+0, 1] (tests/ptx_cvt_half_sat).
for _mode in ('rn', 'rz', 'rm', 'rp'):
    for _f in ('', '.ftz'):
        _kinds, _fn = SCALAR[f'cvt.{_mode}{_f}.f16.f32']
        SCALAR.setdefault(f'cvt.{_mode}{_f}.sat.f16.f32', (_kinds, _fn.replace('narrow_fp32_short<', 'narrow_fp32_short_sat<')))


class Program:
    def __init__(self, asm, *, fmad_off=False):
        self.asm = asm
        self.fmad_off = fmad_off
        self.regs = {}
        self.code = []
        self.outputs = []
        self.shared_inputs = set()
        self.tokens = {}
        self.opcodes = []
        self.has_cc = False
        self.cc_declared = False
        self.op = asm.template
        # A local declaration must not shadow a name in a C++ expression.
        self.prefix = 'cuda_emu_ptx_'
        while any(self.prefix in expr for _, expr in asm.operands):
            self.prefix += 'x'
        for i, (constraint, expr) in enumerate(asm.operands):
            kind = constraint[-1]
            name = self.prefix + str(i)
            output = len(constraint) == 2
            initial = constraint[0] != '='
            self.regs['%' + str(i)] = Register(kind, name, initial, output)
            if output:
                self.code.append(f'auto& {name}_out = ({expr});')
                expr = name + '_out'
                self.outputs.append(name)
            if constraint == 'r' and ('cp.async.' in asm.template or 'mbarrier.' in asm.template):
                original = shared_conversion(expr)
                if original:
                    # Keep pointer provenance through the input binding. The
                    # expression may have side effects. Evaluate it exactly once.
                    self.code.append(f'const auto {name}_full = {original};')
                    self.shared_inputs.add(name)
                    expr = f'::uint32_t({name}_full)'
            if kind == 'n':
                self.code.append(f'constexpr auto {name} = ({expr});')
            else:
                ty = TYPES[kind]
                value = f' = ::emu::ptx::input<{ty}>(({expr}))' if initial else ''
                self.code.append(f'{ty} {name}{value};')

    def read(self, token, kind):
        reg = self.regs.get(token)
        if (reg and reg.readable and kind in ('b', 'h') and reg.kind in ('r', 'l')
                and self.op in WIDE_INT_SOURCES):
            return f'{TYPES[kind]}({reg.name})'
        if (reg and reg.readable and self.op in BYTE_INT_CVT and kind in REG_WIDTH and reg.kind in REG_WIDTH
                and REG_WIDTH[reg.kind] > REG_WIDTH[kind]):
            return f'{TYPES[kind]}({reg.name})'
        require(reg and reg.kind == kind and reg.readable, f'expected initialized {kind} register, got {token}')
        return reg.name

    def write(self, dest, kind, value):
        reg = self.regs.get(dest)
        require(reg and reg.kind == kind and reg.writable, f'expected writable {kind} register, got {dest}')
        self.code.append(f'{reg.name} = {value};')
        reg.readable = True
        reg.written = True

    def word(self, token):
        if re.fullmatch(r'0|[1-9][0-9]{0,9}|0[xX][0-9a-fA-F]{1,8}', token):
            value = int(token, 0)
            require(value <= 0xffffffff, 'immediate past one word')
            return str(value) + 'u'
        reg = self.regs.get(token)
        if reg and reg.kind == 'n':
            return f'::emu::ptx::immediate<{self.read(token, "n")}>()'
        return self.read(token, 'r')

    def warp(self, args):
        op = self.op
        if op == 'mov.u32':
            require(len(args) == 2, 'expected two operands for mov.u32')
            if args[1] in SPECIAL:
                self.code.append('::emu::running_lane();')
                self.write(args[0], 'r', SPECIAL[args[1]])
            else:
                require(not args[1].startswith('%%'), f'unsupported special register or operand {args[1:]}')
                self.write(args[0], 'r', self.read(args[1], 'r'))
            return
        site = self.prefix + 'site' + str(len(self.opcodes))
        self.code.append(f'static char {site};')
        if op == 'activemask.b32':
            require(len(args) == 1, 'expected a destination')
            self.write(args[0], 'r', f'::emu::ptx::active(&{site})')
            return
        if op == 'bar.warp.sync':
            require(len(args) == 1, 'expected a member mask')
            self.code.append(f'if (!({self.word(args[0])} >> ::emu::ptx::lane_id() & 1u)) '
                             '::emu::stop("bar.warp.sync: missing calling lane");')
            self.code.append(f'::emu::warp_barrier(&{site}, {self.word(args[0])});')
            return
        require(len(args) == (5 if op in SHUFFLE else 3), 'wrong operand count')
        dest = args[0].split('|')
        optional = op in SHUFFLE or (op in MATCH and MATCH[op][0] == 'all')
        require(len(dest) == 1 or (len(dest) == 2 and optional), 'unexpected predicate output')
        mask = self.word(args[-1])
        self.code.append(f'::emu::ptx::members({mask}, &{site}, "{op}: wrong member mask or site");')
        if op in VOTE:
            negate = args[1].startswith('!')
            p = self.read(args[1][int(negate):], 'p')
            kind = 'r' if VOTE[op] == 'ballot' else 'p'
            fn = f'::emu::ptx::vote<::emu::ptx::Vote::{VOTE[op]}>'
            self.write(dest[0], kind, f'{fn}({mask}, {"!" if negate else ""}{p})')
        elif op in REDUX:
            fn = f'::emu::ptx::reduction<::emu::Reduce::{REDUX[op]}>'
            self.write(dest[0], 'r', f'{fn}({mask}, {self.read(args[1], "r")})')
        else:
            result = site + '_value'
            if op in SHUFFLE:
                inputs = ', '.join([mask, self.raw(args[1], 'rf'), self.word(args[2]), self.word(args[3])])
                fn = f'::emu::ptx::exchange<::emu::ptx::Shuffle::{SHUFFLE[op]}>'
                self.code.append(f'const auto {result} = {fn}({inputs}, "{op}: source outside mask");')
                value, predicate = result + '.word', result + '.valid'
            else:
                mode, kind = MATCH[op]
                fn = '::emu::ptx::matching<' + ('true' if mode == 'all' else 'false') + '>'
                self.code.append(f'const auto {result} = {fn}({mask}, {self.read(args[1], kind)});')
                value, predicate = result, result + ' != 0'
            if op in SHUFFLE and getattr(self.regs.get(dest[0]), 'kind', '') == 'f':
                self.write(dest[0], 'f', f'::emu::bits<float>({value})')
            else:
                self.write(dest[0], 'r', value)
            if len(dest) == 2:
                self.write(dest[1], 'p', predicate)

    def has_private_barrier(self, args):
        """Keep local arrival tokens opaque. Honor the transaction API for
        external state registers, extended operands and wider scopes."""
        op = self.op
        # Keep the private address checks for a noComplete sink.
        if op in MB_COPY or (op in MB_ARRIVE and MB_ARRIVE[op][1] and args and args[0] == '_'):
            return True
        if op == 'mbarrier.pending_count.b64':
            return len(args) == 2 and args[1] in self.tokens
        if op in MB_WAIT and not MB_WAIT[op][1]:
            return len(args) >= 3 and args[2] in self.tokens
        if op in MB_ARRIVE and args and args[0] != '_':
            # %N is the CUDA binding of a transaction state. Locals in
            # this subset must be fresh, even after their token expires.
            return not re.fullmatch(r'%[0-9]+', args[0])
        # Simple CTA init, inval, sink arrivals and parity waits retain
        # address provenance. The bulk pass also takes [base + offset]
        # and a wide register for a shared address.
        address = 0 if op in MB_INIT | MB_INVAL else 1
        if len(args) <= address:
            return True
        m = re.fullmatch(r'\[\s*([^\s+\]]+)\s*\]', args[address])
        if not m:
            return False
        reg = self.regs.get(m[1])
        return not (reg and reg.kind == 'l' and '.shared' in op)

    def counted_state(self, args):
        # A CTA noComplete with a CUDA output. As for private states,
        # the last arrival is legal if bytes are still missing. An
        # empty pending-arrival field alone does not end a phase.
        require(len(args) == 3, 'expected a state, address and count')
        dest, address, count = args
        word = self.spot(address, '.shared' if '.shared' in self.op else '')
        obj = f'::emu::ptx::bulk::barrier<::emu::ptx::bulk::Space::cta>({word})'
        drop = str(MB_ARRIVE[self.op][0]).lower()
        reason = f'"{self.op}: invalid shared object, count or phase"'
        call = f'::emu::ptx::mbar_arrive({obj}, {self.word(count)}, {drop}, true, {reason})'
        self.write(dest, 'l', call)

    def private_barrier(self, args):
        op = self.op
        prefix = '::emu::ptx::'
        error = f'"{op}: invalid shared object, count or phase"'

        def pointer(token):
            # CUDA's own cuda::ptx::cp_async_mbarrier_arrive names the barrier by its 32-bit shared address
            # in the generic spelling. ptxas widens it and arrives at the same shared word, with the machine
            # code of the .shared spelling, so only that statement takes a 32-bit register as a shared address.
            reg = self.regs.get(token.strip('[] '))
            offset = op in MB_COPY and '.shared' not in op and reg is not None and reg.kind == 'r'
            addr = self.address(token, 'r' if '.shared' in op or offset else 'l')
            if addr in self.shared_inputs:
                addr = f'{prefix}SharedInput{{{addr}, {addr}_full}}'
            return f'{prefix}mbar_word({addr}, {error})'

        if op in MB_INIT:
            require(len(args) == 2, 'expected object and count')
            self.code.append(f'::emu::mbarrier_init({pointer(args[0])}, {self.word(args[1])});')
        elif op in MB_INVAL:
            require(len(args) == 1, 'expected object')
            self.code.append(f'::emu::mbarrier_inval({pointer(args[0])});')
        elif op in MB_COPY:
            require(len(args) == 1, 'expected object')
            self.code.append(f'::emu::copies_arrive_on({pointer(args[0])});')
        elif op in MB_ARRIVE:
            drop, partial = MB_ARRIVE[op]
            require(len(args) == 3 or (len(args) == 2 and not partial), 'expected state, object and optional count')
            dest = args[0]
            count = self.word(args[2]) if len(args) == 3 else '1u'
            obj = self.prefix + 'object' + str(len(self.opcodes))
            self.code.append(f'auto* const {obj} = {pointer(args[1])};')
            rhs = f'{prefix}mbar_arrive({obj}, {count}, {str(drop).lower()}, {str(partial).lower()}, {error})'
            if dest == '_':
                self.code.append(rhs + ';')
            else:
                r = self.regs.get(dest)
                require(r and r.kind == 'l' and r.name not in self.outputs and r.writable and not r.written,
                        'opaque state requires a fresh local .b64 or the sink')
                self.write(dest, 'l', rhs)
                self.code.append(f'(void){r.name};')
                # No use as a raw integer, address, output or byte vector.
                # Only the state consumers below may see this register.
                r.readable = r.writable = False
                self.tokens[dest] = (r.name, obj, partial)
        elif op == 'mbarrier.pending_count.b64':
            require(len(args) == 2 and args[1] in self.tokens, 'expected a local arrival state')
            state, _, partial = self.tokens[args[1]]
            require(partial, 'pending_count requires noComplete')
            self.write(args[0], 'r', f'::emu::mbarrier_pending({state})')
        else:
            sleep, parity = MB_WAIT[op]
            require(len(args) == 3 or (sleep and len(args) == 4), 'expected predicate, object, state and optional hint')
            obj = pointer(args[1])
            hint = self.word(args[3]) if len(args) == 4 else '0u'
            tail = f'{str(sleep).lower()}, {hint}, {error})'
            if parity:
                rhs = f'{prefix}mbar_parity({obj}, {self.word(args[2])}, {tail}'
            else:
                require(args[2] in self.tokens, 'expected an opaque state of this asm')
                state, owner, _ = self.tokens[args[2]]
                rhs = f'{prefix}mbar_check({obj}, {owner}, {state}, {tail}'
            self.write(args[0], 'p', rhs)

    def barrier(self, args):
        mode = BARRIER[self.op]
        name = self.prefix + 'cta' + str(len(self.opcodes))
        predicate = 'false'
        if mode != 'sync':
            require(len(args) in (3, 4), 'expected result, id, optional count and predicate')
            token = args.pop()
            negate = token.startswith('!')
            predicate = ('!' if negate else '') + self.read(token[int(negate):], 'p')
            dest = args.pop(0)
        require(len(args) in (1, 2), 'expected id and optional count')
        index = self.word(args[0])
        count = self.word(args[1]) if len(args) == 2 else '::emu::B.dims.x'
        self.code.append(f'static thread_local ::emu::ptx::BlockReduction {name}{{}};')
        call = (f'::emu::ptx::rendezvous({name}, {index}, {count}, {predicate}, '
                f'"{self.op}: expected a single id in 0..15 and full-block count")')
        if mode == 'sync':
            self.code.append(call + ';')
        elif mode == 'popc':
            self.write(dest, 'r', call)
        else:
            condition = ' == ::emu::B.dims.x' if mode == 'and' else ' != 0'
            self.write(dest, 'p', call + condition)

    def extent(self, token, width):
        reg = self.regs.get(token)
        if reg and reg.kind == 'p':
            return f'({self.read(token, "p")} ? 0u : {width}u)'
        return self.word(token)

    def address(self, token, kind):
        require(token.startswith('[') and token.endswith(']'), 'expected [address]')
        operand = token[1:-1].strip()
        if '+' in operand and self.op.startswith(('ld.global.L1::no_allocate.', 'st.global.L1::no_allocate.')):
            literal = r'-?(?:0[xX][0-9a-fA-F]{1,8}|0|[1-9][0-9]{0,9})'
            match = re.fullmatch(r'(%?\w+)\s*\+\s*(' + literal + ')', operand)
            require(match, 'expected a 64-bit global address register plus a signed byte literal')
            base, offset = match.groups()
            delta = int(offset, 0)
            require(-(1 << 31) <= delta < (1 << 31), 'global byte displacement past signed 32 bits')
            return f'({self.read(base, "l")} + static_cast<::uint64_t>({delta}))'
        return self.read(operand, kind)

    def global_nc_address(self, token):
        if '+' not in token:
            return self.address(token, 'l')
        m = re.fullmatch(r'\[\s*(%?\w+)\s*\+\s*(-?(?:0[xX][0-9a-fA-F]{1,8}|0|[1-9][0-9]{0,9}))\s*\]', token)
        require(m, 'expected a 64-bit global address register plus a signed byte literal')
        base, offset = m.groups()
        delta = int(offset, 0)
        require(-(1 << 31) <= delta < (1 << 31), 'global byte displacement past signed 32 bits')
        return f'({self.read(base, "l")} + static_cast<::uint64_t>({delta}))'

    @staticmethod
    def vector(token, size):
        require(token.startswith('{') and token.endswith('}'), 'expected register vector')
        items = [t.strip() for t in token[1:-1].split(',')]
        require(len(items) == size, f'expected {size} vector elements')
        return items

    def result(self, dest, kind, size, call):
        items = [dest] if size == 1 else self.vector(dest, size)
        require(len(set(items)) == size, 'duplicate vector destination')
        self.code.append('{ const auto value = ' + call + ';')
        for i, item in enumerate(items):
            self.write(item, kind, f'value.v[{i}]')
        self.code.append('}')

    def displaced_generic(self, args):
        require(len(args) == 2, 'expected a register or vector and a generic address')
        load, count, field, width, signed, volatile = GENERIC_DISPLACED_OPS[self.op]
        value, addr = args if load else args[::-1]
        literal = r'-?(?:0[xX][0-9a-fA-F]{1,8}|0|[1-9][0-9]{0,9})'
        match = re.fullmatch(r'\[\s*(%?\w+)\s*\+\s*(' + literal + r')\s*\]', addr)
        require(match, 'expected a generic address register plus a signed byte literal')
        base, offset = match.groups()
        reg = self.regs.get(base)
        require(reg and reg.kind == 'l', 'expected 64-bit generic address register')
        delta = int(offset, 0)
        require(-(1 << 31) <= delta < (1 << 31), 'generic byte displacement past signed 32 bits')
        ty = TYPES[reg.kind]
        ptr = f'{ty}({self.read(base, reg.kind)} + static_cast<{ty}>({delta}))'
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'hrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if count == 1 else self.vector(value, count)
        data = self.regs.get(items[0])
        require(data and data.kind in allowed, f'expected {field} data register')
        kind, ty = data.kind, TYPES[data.kind]
        vol = str(volatile).lower()
        ns = '::emu::ptx::displaced_generic::'
        if load:
            sign = str(signed).lower()
            self.result(value, kind, count, f'{ns}load<{ty}, {width}, {count}, {sign}, {vol}>({ptr})')
        else:
            values = ', '.join(self.read(item, kind) for item in items)
            self.code.append(f'{{ const {ty} v[] = {{{values}}}; {ns}store<{width}, {vol}>({ptr}, v); }}')

    def cache(self, args):
        if '.L2::cache_hint' in self.op:
            require(len(args) == 3, 'expected a register or vector, an address and a cache policy')
            self.code.append(f'::emu::ptx::policy({self.read(args.pop(), "l")});')
        require(len(args) == 2, 'expected a register or vector and an address')
        load = self.op.startswith('ld.')
        value, address = args if load else args[::-1]
        ptr = (self.global_nc_address(address) if self.op.startswith(('ld.global.nc.', 'ld.global.ca.nc.', 'ld.global.cg.nc.',
                                                                       'ld.global.cs.nc.'))
               else self.address(address, 'l'))
        entry = self.op in ENTRY_PARAM_LD
        n, field = ENTRY_PARAM_LD[self.op] if entry else CACHE[self.op]
        width = int(field[1:]) // 8
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        if load:
            weights = 'true' if '.nc.' in self.op else 'false'
            sign = 'true' if field.startswith('s') else 'false'
            if entry:
                call = f'::emu::ptx::entry_param_load<{ty}, {width}, {n}, {sign}>({ptr})'
            else:
                call = f'::emu::ptx::{"ordered" if self.op.split(".")[1] in ("relaxed", "acquire") and kind != "q" else "cache"}_load<{ty}, {width}, {n}, {weights}, {sign}>({ptr})'
            self.result(value, kind, n, call)
        else:
            values = ', '.join(self.read(x, kind) for x in items)
            self.code.append(f'{{ const {ty} v[{n}] = {{{values}}}; ::emu::ptx::cache_store<{width}>({ptr}, v); }}')

    def const_ld(self, args):
        require(len(args) == 2, 'expected destination and constant address')
        n, field, width, signed = CONST_LD[self.op]
        value, address = args
        ptr = self.address(address, 'l')
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        sgn = 'true' if signed else 'false'
        call = f'::emu::ptx::const_ld::load<{ty}, {width}, {n}, {sgn}>({ptr})'
        self.result(value, kind, n, call)

    def displaced_local(self, args):
        require(len(args) == 2, 'expected a register or vector and a local address')
        load, count, field, width, signed, volatile = LOCAL_DISPLACED_OPS[self.op]
        value, addr = args if load else args[::-1]
        literal = r'-?(?:0[xX][0-9a-fA-F]{1,8}|0|[1-9][0-9]{0,9})'
        match = re.fullmatch(r'\[\s*(%?\w+)\s*\+\s*(' + literal + r')\s*\]', addr)
        require(match, 'expected a local address register plus a signed byte literal')
        base, offset = match.groups()
        reg = self.regs.get(base)
        require(reg and reg.kind in ('r', 'l'), 'expected 32- or 64-bit local address register')
        delta = int(offset, 0)
        require(-(1 << 31) <= delta < (1 << 31), 'local byte displacement past signed 32 bits')
        ty = TYPES[reg.kind]
        ptr = f'{ty}({self.read(base, reg.kind)} + static_cast<{ty}>({delta}))'
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'hrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if count == 1 else self.vector(value, count)
        data = self.regs.get(items[0])
        require(data and data.kind in allowed, f'expected {field} data register')
        kind, ty = data.kind, TYPES[data.kind]
        vol = str(volatile).lower()
        ns = '::emu::ptx::displaced_local::'
        if load:
            sign = str(signed).lower()
            self.result(value, kind, count, f'{ns}load<{ty}, {width}, {count}, {sign}, {vol}>({ptr})')
        else:
            values = ', '.join(self.read(item, kind) for item in items)
            self.code.append(f'{{ const {ty} v[] = {{{values}}}; {ns}store<{width}, {vol}>({ptr}, v); }}')

    def shared_ldst(self, args):
        require(len(args) == 2, 'expected a register or vector and a shared address')
        is_load, n, field, width, signed, volatile = SHARED_LDST[self.op]
        value, address = args if is_load else args[::-1]
        require(address.startswith('[') and address.endswith(']'), 'expected [address]')
        m = re.fullmatch(r'\[\s*(%?\w+)\s*(?:\+\s*(-?(?:0[xX][0-9a-fA-F]+|0|[1-9][0-9]*))\s*)?\]', address)
        require(m, 'expected a shared address register or register plus a signed byte literal')
        base, offset = m.groups()
        areg = self.regs.get(base)
        require(areg and areg.kind in ('r', 'l'), f'expected shared address register, got {base}')
        ptr = self.read(base, areg.kind)
        checked = ''
        if offset is not None:
            magnitude = offset.lstrip('-')
            require(len(magnitude.removeprefix('0x').removeprefix('0X')) <= 10,
                    'shared address byte displacement past signed 32 bits')
            delta = int(offset, 0)
            require(-(1 << 31) <= delta < (1 << 31), 'shared address byte displacement past signed 32 bits')
            ty = TYPES[areg.kind]
            ptr = f'{ty}({ptr} + static_cast<{ty}>({delta}))'
            checked = ', true'
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        vol = 'true' if volatile else 'false'
        if is_load:
            sgn = 'true' if signed else 'false'
            call = f'::emu::ptx::shared_ldst::load<{ty}, {width}, {n}, {sgn}, {vol}>({ptr}{checked})'
            self.result(value, kind, n, call)
        else:
            values = ', '.join(self.read(x, kind) for x in items)
            self.code.append(f'{{ const {ty} v[{n}] = {{{values}}}; ::emu::ptx::shared_ldst::store<{width}, {vol}>({ptr}, v{checked}); }}')

    def global_ldst(self, args):
        require(len(args) == 2, 'expected a register or vector and a global address')
        is_load, n, field, width, signed, volatile = GLOBAL_LDST[self.op]
        value, address = args if is_load else args[::-1]
        ptr = self.address(address, 'l')
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        vol = 'true' if volatile else 'false'
        if is_load:
            sgn = 'true' if signed else 'false'
            call = f'::emu::ptx::global_ldst::load<{ty}, {width}, {n}, {sgn}, {vol}>({ptr})'
            self.result(value, kind, n, call)
        else:
            values = ', '.join(self.read(x, kind) for x in items)
            self.code.append(f'{{ const {ty} v[{n}] = {{{values}}}; ::emu::ptx::global_ldst::store<{width}, {vol}>({ptr}, v); }}')

    def generic_ldst(self, args):
        require(len(args) == 2, 'expected a register or vector and a generic address')
        is_load, n, field, width, signed, volatile = GENERIC_LDST[self.op]
        value, address = args if is_load else args[::-1]
        ptr = self.address(address, 'l')
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        vol = 'true' if volatile else 'false'
        if is_load:
            sgn = 'true' if signed else 'false'
            call = f'::emu::ptx::generic_ldst::load<{ty}, {width}, {n}, {sgn}, {vol}>({ptr})'
            self.result(value, kind, n, call)
        else:
            values = ', '.join(self.read(x, kind) for x in items)
            self.code.append(f'{{ const {ty} v[{n}] = {{{values}}}; ::emu::ptx::generic_ldst::store<{width}, {vol}>({ptr}, v); }}')

    def local_ldst(self, args):
        require(len(args) == 2, 'expected a register or vector and a local address')
        is_load, n, field, width, signed, volatile = LOCAL_LDST[self.op]
        value, address = args if is_load else args[::-1]
        require(address.startswith('[') and address.endswith(']'), 'expected [address]')
        inner = address[1:-1].strip()
        areg = self.regs.get(inner)
        require(areg and areg.kind in ('r', 'l'), f'expected local address register, got {inner}')
        ptr = self.read(inner, areg.kind)
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'bhrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if n == 1 else self.vector(value, n)
        reg = self.regs.get(items[0])
        require(reg and reg.kind in allowed, f'expected {field} data register, got {items[0]}')
        kind, ty = reg.kind, TYPES[reg.kind]
        vol = 'true' if volatile else 'false'
        if is_load:
            sgn = 'true' if signed else 'false'
            call = f'::emu::ptx::local_ldst::load<{ty}, {width}, {n}, {sgn}, {vol}>({ptr})'
            self.result(value, kind, n, call)
        else:
            values = ', '.join(self.read(x, kind) for x in items)
            self.code.append(f'{{ const {ty} v[{n}] = {{{values}}}; ::emu::ptx::local_ldst::store<{width}, {vol}>({ptr}, v); }}')

    def displaced_const(self, args):
        require(len(args) == 2, 'expected a register or vector and a constant address')
        count, field, width, signed = CONST_DISPLACED_OPS[self.op]
        value, addr = args
        literal = r'-?(?:0[xX][0-9a-fA-F]{1,8}|0|[1-9][0-9]{0,9})'
        match = re.fullmatch(r'\[\s*(%?\w+)\s*\+\s*(' + literal + r')\s*\]', addr)
        require(match, 'expected a constant address register plus a signed byte literal')
        base, offset = match.groups()
        reg = self.regs.get(base)
        require(reg and reg.kind in ('r', 'l'), 'expected 32- or 64-bit constant address register')
        delta = int(offset, 0)
        require(-(1 << 31) <= delta < (1 << 31), 'constant byte displacement past signed 32 bits')
        ty = TYPES[reg.kind]
        ptr = f'{ty}({self.read(base, reg.kind)} + static_cast<{ty}>({delta}))'
        allowed = {'f32': 'fr', 'f64': 'dl'}.get(field, {1: 'hrl', 2: 'hrl', 4: 'rl', 8: 'l', 16: 'q'}[width])
        items = [value] if count == 1 else self.vector(value, count)
        data = self.regs.get(items[0])
        require(data and data.kind in allowed, f'expected {field} data register')
        kind, ty = data.kind, TYPES[data.kind]
        sign = str(signed).lower()
        self.result(value, kind, count,
                    f'::emu::ptx::load_displaced_constant<{ty}, {width}, {count}, {sign}>({ptr})')

    def atomic(self, args):
        space, level, compare = ATOM128[self.op]
        require(len(args) == (4 if compare else 3), 'wrong atomic operand count')
        ptr = self.address(args[1], 'r' if space == 'shared' else 'l')
        values = ', '.join(self.read(x, 'q') for x in args[2:])
        fn = f'::emu::ptx::update128<::emu::ptx::AtomicSpace::{space}, {level}, {str(compare).lower()}>'
        self.write(args[0], 'q', f'{fn}("{self.op}", {ptr}, {values})')

    def atom_order(self, args):
        is_red, enum_name, vk, signed, shared, ord_expr = ATOM_ORDER[self.op]
        is_cas = enum_name == 'Cas'
        expected = 2 if is_red else (4 if is_cas else 3)
        require(len(args) == expected, f'expected {expected} operands for {self.op}')
        addr_tok = args[0] if is_red else args[1]
        require(addr_tok.startswith('[') and addr_tok.endswith(']'), 'expected [address]')
        inner = addr_tok[1:-1].strip()
        areg = self.regs.get(inner)
        require(areg and areg.kind in (('r', 'l') if shared else ('l',)), f'invalid address register {inner}')
        ptr = self.read(inner, areg.kind)
        ty = TYPES[vk]
        sh = 'true' if shared else 'false'
        ns = '::emu::ptx::atom_order::'
        if is_cas:
            cmp_val = self.read(args[2], vk)
            new_val = self.read(args[3], vk)
            self.write(args[0], vk, f'{ns}cas<{ty}, {sh}, {ord_expr}>({ptr}, {cmp_val}, {new_val})')
        else:
            arg_val = self.read(args[1] if is_red else args[2], vk)
            sgn = 'true' if signed else 'false'
            # red has no result to wait on: only atom counts as a load for emu::polled.
            fn = 'rmw_once' if is_red else 'rmw'
            call = f'{ns}{fn}<{ty}, {ns}Op::{enum_name}, {sgn}, {sh}, {ord_expr}>({ptr}, {arg_val})'
            if is_red:
                self.code.append(f'(void){call};')
            else:
                self.write(args[0], vk, call)

    def atom_f64(self, args):
        is_red, shared, ord_name = ATOM_F64[self.op]
        require(len(args) == (2 if is_red else 3), 'wrong f64 atomic operand count')
        ns = '::emu::ptx::atom_f64::'
        sh = 'true' if shared else 'false'
        addr_kind = 'r' if shared else 'l'
        if is_red:
            ptr = self.address(args[0], addr_kind)
            val = self.read(args[1], 'd')
            self.code.append(f'{ns}red_add<{sh}, {ns}Order::{ord_name}>({ptr}, {val});')
        else:
            ptr = self.address(args[1], addr_kind)
            val = self.read(args[2], 'd')
            self.write(args[0], 'd', f'{ns}atom_add<{sh}, {ns}Order::{ord_name}>({ptr}, {val})')

    def atom_generic(self, args):
        is_red, enum_name, kind, signed, allow_shared, ord_name = ATOM_GENERIC[self.op]
        is_cas = enum_name == 'Cas'
        expected = 2 if is_red else (4 if is_cas else 3)
        require(len(args) == expected, 'wrong generic atomic operand count')
        ns = '::emu::ptx::atom_generic::'
        sh = 'true' if allow_shared else 'false'
        if is_red:
            ptr = self.address(args[0], 'l')
            val = self.read(args[1], kind)
            if kind == 'd':
                self.code.append(f'{ns}red_f64<{sh}>({ptr}, {val});')
            else:
                sgn = 'true' if signed else 'false'
                self.code.append(f'{ns}red_int<{ns}Op::{enum_name}, {TYPES[kind]}, {sgn}, {sh}>({ptr}, {val});')
        else:
            ptr = self.address(args[1], 'l')
            if kind == 'd':
                val = self.read(args[2], 'd')
                self.write(args[0], 'd', f'{ns}atom_f64<{sh}>({ptr}, {val})')
            else:
                sgn = 'true' if signed else 'false'
                v1 = self.read(args[2], kind)
                v2 = f', {self.read(args[3], kind)}' if is_cas else ''
                fn = f'{ns}atom_int<{ns}Op::{enum_name}, {TYPES[kind]}, {sgn}, {sh}, {ns}Order::{ord_name}>'
                self.write(args[0], kind, f'{fn}({ptr}, {v1}{v2})')

    def atom_scalar(self, args):
        is_red, enum_name, vk, signed, shared = ATOM_SCALAR[self.op]
        is_cas = enum_name == 'Cas'
        expected = 2 if is_red else (4 if is_cas else 3)
        require(len(args) == expected, f'expected {expected} operands for {self.op}')
        addr_tok = args[0] if is_red else args[1]
        require(addr_tok.startswith('[') and addr_tok.endswith(']'), 'expected [address]')
        inner = addr_tok[1:-1].strip()
        areg = self.regs.get(inner)
        require(areg and areg.kind in (('r', 'l') if shared else ('l',)), f'invalid address register {inner}')
        ptr = self.read(inner, areg.kind)
        ty = TYPES[vk]
        sh = 'true' if shared else 'false'
        ns = '::emu::ptx::atom_scalar::'
        if is_cas:
            cmp_val = self.read(args[2], vk)
            new_val = self.read(args[3], vk)
            self.write(args[0], vk, f'{ns}cas<{ty}, {sh}>({ptr}, {cmp_val}, {new_val})')
        else:
            arg_val = self.read(args[1] if is_red else args[2], vk)
            sgn = 'true' if signed else 'false'
            call = f'{ns}rmw<{ty}, {ns}Op::{enum_name}, {sgn}, {sh}>({ptr}, {arg_val})'
            if is_red:
                self.code.append(f'(void){call};')
            else:
                self.write(args[0], vk, call)

    def generic(self, args):
        name, of, how = GENERIC[self.op]
        reduction = self.op.startswith(('red.', 'st.'))
        require(len(args) == (2 if name in ('load', 'store') else 4 if name == 'cas' else 3) - self.op.startswith('red.'), 'wrong operand count')
        register = self.regs.get(args[0 if name == 'load' else -1])
        bits = 8 * {'float': 4, 'double': 8, '::emu::ptx::Register128': 16}.get(of, 0) or int(re.search(r'\d+', of)[0])
        kinds = {8: 'hrl', 16: 'hrl', 32: 'rl', 64: 'l', 128: 'q'}[bits] if name in ('load', 'store') else {16: 'h', 32: 'r', 64: 'l', 128: 'q'}[bits]
        if of in ('float', 'double'):
            kinds = {'float': 'fr', 'double': 'dl'}[of]
        require(register and register.kind in kinds, f'expected a register for {of.strip(":")}')
        kind = register.kind
        address = self.address(args[0 if reduction else 1], 'l')
        values = ''.join(', ' + self.read(x, kind) for x in args[1 if reduction else 2:])
        call = f'::emu::ptx::generic::{name}<{of}, {how}, {TYPES[kind]}>("{self.op}", {address}{values})'
        if reduction:
            self.code.append(call + ';')
        else:
            self.write(args[0], kind, call)

    def add_components(self, args):
        space, level, n, field, kind, noftz = FLOAT_ADDS[self.op]
        reduction = self.op.startswith('red.')
        require(len(args) == (2 if reduction else 3), 'wrong operand count')
        ptr = self.address(args[-2], 'r' if space == 'shared' else 'l')
        src = [args[-1]] if n == 1 else self.vector(args[-1], n)
        reg = self.regs.get(src[0])
        if field == 'f32' and reg and reg.kind == 'f':
            kind = 'f'
        values = ', '.join(self.read(x, kind) for x in src)
        data = field.split('x')[0]
        fn = (f'::emu::ptx::add_components<::emu::ptx::AtomicSpace::{space}, {level}, '
              f'::emu::ptx::AddKind::{data}, {str(noftz).lower()}, {n}, {TYPES[kind]}>')
        call = fn + '("' + self.op + '", ' + ptr + ', {{' + values + '}})'
        if reduction:
            self.code.append(f'(void){call};')
        else:
            self.result(args[0], kind, n, call)

    def declare(self, text):
        pair = text.split(None, 1)
        require(len(pair) == 2 and pair[0] in LOCAL, 'expected a register type and names')
        kind = LOCAL[pair[0]]
        for part in pair[1].split(','):
            m = re.fullmatch(r'((?:%%)?[a-zA-Z_$][a-zA-Z_0-9$]*)(?:<([1-9][0-9]?)>)?', part.strip())
            require(m and m[1] != '_' and (not m[2] or int(m[2]) <= 64), 'invalid local register declaration')
            for token in ([m[1] + str(i) for i in range(int(m[2]))] if m[2] else [m[1]]):
                require(token not in self.regs and token not in SPECIAL,
                        f'duplicate or reserved register {token}')
                name = self.prefix + str(len(self.regs))
                self.regs[token] = Register(kind, name, False, True)
                # A register vector or list may define spare lanes.
                attr = '[[maybe_unused]] ' if m[2] or ',' in pair[1] else ''
                self.code.append(f'{attr}{TYPES[kind]} {name};')

    def predicate(self, token):
        if token.startswith('!'):
            return '!' + self.read(token[1:], 'p')
        return self.read(token, 'p')

    @staticmethod
    def allowed(t):
        kind = BY_WIDTH[int(t[1:])]
        if t[0] == 'f':
            return LOCAL['.' + t]
        return kind + ({'b32': 'f', 'b64': 'd'}.get(t, ''))

    def bits_in(self, token, t):
        width = int(t[1:])
        ty = TYPES[BY_WIDTH[width]]
        allowed = self.allowed(t)
        if ('f' in allowed and re.fullmatch('0f[0-9a-fA-F]{8}', token) or
                'd' in allowed and re.fullmatch('0d[0-9a-fA-F]{16}', token)):
            return f'{ty}(0x{token[2:]}ull)'
        if t[0] != 'f' and width <= 64 and re.fullmatch(r'-?(0|[1-9][0-9]{0,19}|0[xX][0-9a-fA-F]{1,16})', token):
            value = int(token, 0)
            require(-(1 << (width - 1)) <= value < (1 << width), f'immediate outside {width} bits')
            return f'{ty}({value % (1 << width)}ull)'
        reg = self.regs.get(token)
        if reg and reg.kind == 'n' and t[0] != 'f' and width == 32:
            return self.word(token)
        require(reg and reg.kind in allowed, f'expected {t} operand, got {token}')
        value = self.read(token, reg.kind)
        return f'::emu::bits<{ty}>({value})' if reg.kind in 'fd' else value

    def bits_out(self, dest, t, value):
        reg = self.regs.get(dest)
        require(reg and reg.kind in self.allowed(t), f'expected {t} destination, got {dest}')
        ty = TYPES[BY_WIDTH[int(t[1:])]]
        value = f'{ty}({value})'
        if reg.kind in 'fd':
            value = f'::emu::bits<{TYPES[reg.kind]}>({value})'
        self.write(dest, reg.kind, value)

    def move(self, args):
        require(len(args) == 2, 'expected two move operands')
        dst, src = args
        t = MOVES[self.op]
        if self.op == 'mov.u32' and src in SPECIAL:
            self.warp(args)
        elif src.startswith('%%') and src not in self.regs:
            # Delegate special registers to their current handlers. A closed
            # list of supported names here could shadow a newer handler.
            require(self.bulk(args), 'unavailable special register')
        elif self.basic_move(dst, src) or self.immediate_pack(dst, src):
            self.mov_pack(args)
        elif t == 'pred':
            value = {'0': 'false', '1': 'true'}.get(src)
            self.write(dst, 'p', value or self.predicate(src))
        elif src.startswith('{') or dst.startswith('{'):
            require(t[0] == 'b' and (src.startswith('{') != dst.startswith('{')),
                    'a bit move can have one operand in braces')
            pack = src.startswith('{')
            group = self.group(src if pack else dst)
            width = int(t[1:])
            require(len(group) in (2, 4) and width // len(group) >= 8, 'invalid register group size')
            step = width // len(group)
            part = f'b{step}'
            if pack:
                ty = TYPES[BY_WIDTH[width]]
                terms = [f'({ty}({self.bits_in(r, part)}) << {i * step})' for i, r in enumerate(group)]
                self.bits_out(dst, t, ' | '.join(terms))
            else:
                outputs = [r for r in group if r != '_']
                require(outputs and len(set(outputs)) == len(outputs), 'empty or duplicate move destination')
                value = self.bits_in(src, t)
                for i, r in enumerate(group):
                    if r != '_':
                        self.bits_out(r, part, f'({value} >> {i * step})')
        else:
            self.bits_out(dst, t, self.bits_in(src, t))

    def immediate_pack(self, dst, src):
        """A pack of mov.b16/b32/b64 with an immediate lane takes the vector route, which truncates it as a GB10 does."""
        if self.op not in ('mov.b16', 'mov.b32', 'mov.b64') or not src.startswith('{') or dst.startswith('{'):
            return False
        lanes = self.group(src)
        return '_' not in lanes and any(r not in self.regs or self.regs[r].kind == 'n' for r in lanes)

    def basic_move(self, dst, src):
        # Keep the existing register-only paths. The extended forms below
        # include immediates, sink operands, escaped locals and wider groups.
        if self.op in ('mov.u32', 'mov.b128') or any(r.startswith('%%') for r in (src, dst)):
            return False
        if dst in self.regs and src in self.regs and self.regs[src].kind != 'n':
            return True
        if self.op not in ('mov.b16', 'mov.b32', 'mov.b64'):
            return False
        group, scalar = (src, dst) if src.startswith('{') else (dst, src)
        if scalar not in self.regs or self.regs[scalar].kind == 'n' or not group.startswith('{'):
            return False
        lanes = self.group(group)
        return (len(lanes) == 2 or self.op == 'mov.b64' and len(lanes) == 4) and all(
            r in self.regs and self.regs[r].kind != 'n' for r in lanes)

    def select(self, args):
        require(len(args) == 4, 'expected destination, two sources and predicate')
        dst, a, b, control = args
        t = SELECT[self.op]
        v = f'{self.predicate(control)} ? {self.bits_in(a, t)} : {self.bits_in(b, t)}'
        self.bits_out(dst, t, v)

    def emit_test(self, dst, dest_type, result, combine, extra):
        # setp gives BoolOp(condition, c) and BoolOp(!condition, c).
        # Neither the condition nor c may change between target writes.
        name = self.prefix + 'cond' + str(len(self.opcodes))
        self.code.append(f'const bool {name} = {result};')
        if combine:
            gate = name + '_input'
            self.code.append(f'const bool {gate} = {self.predicate(extra[0])};')
            op = {'.or': '||', '.and': '&&', '.xor': '!='}[combine]

        def joined(expr):
            return f'(({expr}) {op} {gate})' if combine else expr

        if dest_type == 'pred':
            parts = dst.split('|')
            require(len(parts) <= 2 and len(set(parts)) == len(parts) and parts != ['_'],
                    'expected one or two distinct predicate outputs')
            for r, expr in zip(parts, [name, '!' + name]):
                if r != '_':
                    self.write(r, 'p', joined(expr))
        elif dest_type == 'f32':
            self.write(dst, 'f', joined(name) + ' ? 1.0f : 0.0f')
        else:
            self.write(dst, 'r', joined(name) + ' ? 0xffffffffu : 0u')

    def integer_test(self, args):
        t, relation, combine, dest_type = INTEGER_TESTS[self.op]
        require(len(args) == 3 + bool(combine), 'wrong comparison operand count')
        a, b = [self.bits_in(x, t) for x in args[1:3]]
        if t[0] == 's' and relation not in ('eq', 'ne'):
            sign = str(1 << (int(t[1:]) - 1)) + 'ull'
            a, b = f'({a} ^ {sign})', f'({b} ^ {sign})'
        # Self-comparison is legal in PTX, including the case where
        # both operands alias one output. Snapshot before emitting C++.
        if a == b:
            saved = self.prefix + 'rhs' + str(len(self.opcodes))
            self.code.append(f'const auto {saved} = {b};')
            b = saved
        result = f'{a} {INTEGER_RELATIONS[relation]} {b}'
        self.emit_test(args[0], dest_type, result, combine, args[3:])

    def integer_lane(self, args):
        require(len(args) == 3, 'expected one destination and two integer sources')
        k, width, operation, signed, clamp = INTEGER_LANES[self.op]
        t = 'b' + {'h': '16', 'r': '32', 'l': '64'}[k]
        src = ', '.join(self.bits_in(x, 'u' + t[1:]) for x in args[1:])
        ns = '::emu::ptx::'
        flags = f'{str(signed).lower()}, {str(clamp).lower()}'
        self.write(args[0], k, f'{ns}integer_lanes<{width}, {ns}LaneOp::{operation}, {flags}>({src})')

    def mma(self, args):
        kind, fn = MMA[self.op]
        scaled = fn == 'mma_gb10::e4m3<>'
        require(len(args) == (8 if scaled else 4), 'wrong MMA operand count')
        dst = self.vector(args[0], 4)
        require(len(set(dst)) == 4, 'duplicate MMA destination')
        self.code.append('{')
        for i, (label, n) in enumerate((('a', 4), ('b', 2), ('c', 4)), 1):
            values = [self.read(x, kind if i == 3 else 'r') for x in self.vector(args[i], n)]
            ty = '::uint32_t'
            if i == 3:
                ty = 'float' if kind == 'f' else 'int'
                if kind == 'r':
                    values = [f'::emu::bits<int>({x})' for x in values]
            self.code.append(f'{ty} {label}[{n}] = {{' + ', '.join(values) + '};')
        if scaled:
            require(self.vector(args[5], 2) == self.vector(args[7], 2) == ['0', '0'],
                    'only scale selectors {0,0} are supported')
            self.code.append(f'::emu::{fn}(c, a, b, {self.read(args[4], "r")}, {self.read(args[6], "r")});')
        elif kind == 'f':
            self.code.append(f'::emu::{fn}(c, a, b);')
        else:
            self.code.append(f'::emu::{fn}(c, a, b, c);')
        for i, target in enumerate(dst):
            self.write(target, kind, f'c[{i}]' if kind == 'f' else f'::uint32_t(c[{i}])')
        self.code.append('}')

    def tensor(self, args):
        """The other matrix products and row instructions. False for one that is not of them, or that MMA and MATRIX have."""
        op = self.op
        name = TENSOR.get(spelling(op))
        if name is None:
            return False
        kinds = [{getattr(self.regs.get(x.strip()), 'kind', '') for x in arg.strip('{}').split(',')} for arg in args[:4]]
        if op in MMA and kinds == [{MMA[op][0]}, {'r'}, {'r'}, {MMA[op][0]}] and (len(args) != 8 or args[5::2] == ['{0,0}'] * 2):
            return False
        if op in MATRIX and kinds[:1] == [{'r'}] and self.regs.get(args[-1].strip('[] ')) and self.regs[args[-1].strip('[] ')].kind == 'r':
            return False
        self.code.append(f'{{ static constexpr auto form = ::emu::mma::{"form" if name.startswith("mma") else "rows"}("{name}");')
        (self.product if name.startswith('mma') else self.rows)(name, args)
        self.code.append('}')
        return True

    def pack_lane(self, token, width):
        reg = self.regs.get(token)
        kind = {8: 'b', 16: 'h', 32: 'r'}[width]
        ty = TYPES[kind]
        ns = '::emu::ptx::movops::'
        if reg and reg.kind == 'n':
            return f'{ns}pack_immediate<{ty}, {self.read(token, "n")}>()', 'integer'
        if width == 32 and re.fullmatch(r'0[fF][0-9a-fA-F]{8}', token):
            return f'0x{token[2:]}u', 'float'
        literal = re.fullmatch(
            r'([+-]?)(0[xX][0-9a-fA-F]+|0[bB][01]+|0[0-7]*|[1-9][0-9]*)U?', token)
        if literal:
            sign, digits = literal.groups()
            base = 0 if digits.lower().startswith(('0x', '0b')) else (8 if digits.startswith('0') else 10)
            value = int(digits, base)
            require(value < (1 << 64), 'pack integer literal exceeds 64 bits')
            value = (-value if sign == '-' else value) & ((1 << width) - 1)
            return f'{ty}({value}u)', 'integer'
        if width == 32 and reg and reg.kind == 'f':
            return f'{ns}copy_bits<::uint32_t>({self.read(token, "f")})', None
        return self.read(token, kind), None

    def mov_pack(self, args):
        """Scalar register mov and vector pack/unpack mov.b16/b32/b64 (PTX ISA 9.5 Section 9.7.8)."""
        op = self.op
        require(len(args) == 2, 'expected two operands for mov')
        dst, src = args
        if src.startswith('%%') or dst.startswith('%%'):
            return False
        ns = '::emu::ptx::movops::'
        allowed = {
            'mov.pred': ('p',), 'mov.u16': ('h',), 'mov.s16': ('h',), 'mov.b16': ('h',),
            'mov.s32': ('r',), 'mov.f32': ('f',), 'mov.b32': ('r', 'f'),
            'mov.u64': ('l',), 'mov.s64': ('l',), 'mov.f64': ('d',), 'mov.b64': ('l', 'd'),
        }[op]
        is_pack = src.startswith('{')
        is_unpack = dst.startswith('{')
        require(not (is_pack and is_unpack), 'mov cannot have vectors on both sides')
        if not is_pack and not is_unpack:
            dk = self.regs[dst].kind if dst in self.regs else ''
            sk = self.regs[src].kind if src in self.regs else ''
            require(dk in allowed and sk in allowed, f'invalid register kinds for {op}')
            val = self.read(src, sk)
            if dk != sk:
                val = f'{ns}copy_bits<{TYPES[dk]}>({val})'
            self.write(dst, dk, val)
            return True
        require(op in ('mov.b16', 'mov.b32', 'mov.b64'), f'vector pack/unpack requires mov.b16/b32/b64, not {op}')
        if is_pack:
            dk = self.regs[dst].kind if dst in self.regs else ''
            require(dk in allowed, f'invalid pack destination for {op}')
            items = [x.strip() for x in src[1:-1].split(',') if x.strip()]
            shapes = {'mov.b16': {2: (8, 'pack16_2x8')},
                      'mov.b32': {2: (16, 'pack32_2x16')},
                      'mov.b64': {2: (32, 'pack64_2x32'), 4: (16, 'pack64_4x16')}}
            shape = shapes[op].get(len(items))
            require(shape, {
                'mov.b16': 'mov.b16 pack expects 2 8-bit registers',
                'mov.b32': 'mov.b32 pack expects 2 16-bit registers',
                'mov.b64': 'mov.b64 pack expects 2x32-bit or 4x16-bit registers',
            }[op])
            width, helper = shape
            lanes, types = zip(*(self.pack_lane(item, width) for item in items))
            require(not ('integer' in types and 'float' in types), 'mixed pack immediate types')
            raw = f'{ns}{helper}(' + ', '.join(lanes) + ')'
            if dk in ('f', 'd'):
                raw = f'{ns}copy_bits<{TYPES[dk]}>({raw})'
            self.write(dst, dk, raw)
            return True
        # Unpack
        sk = self.regs[src].kind if src in self.regs else ''
        require(sk in allowed, f'invalid unpack source for {op}')
        items = [x.strip() for x in dst[1:-1].split(',') if x.strip()]
        require(len(set(items)) == len(items), 'duplicate unpack destination register')
        tmp = self.prefix + 'unp' + str(len(self.code))
        sval = self.read(src, sk)
        if op == 'mov.b16':
            require(len(items) == 2, 'mov.b16 unpack expects 2 8-bit registers')
            self.code.append(f'const ::uint16_t {tmp} = {sval};')
            self.write(items[0], 'b', f'{ns}unpack_lane<0u, ::uint8_t>({tmp})')
            self.write(items[1], 'b', f'{ns}unpack_lane<8u, ::uint8_t>({tmp})')
        elif op == 'mov.b32':
            require(len(items) == 2, 'mov.b32 unpack expects 2 16-bit registers')
            self.code.append(f'const ::uint32_t {tmp} = {sval if sk == "r" else ns + "copy_bits<::uint32_t>(" + sval + ")"};')
            self.write(items[0], 'h', f'{ns}unpack_lane<0u, ::uint16_t>({tmp})')
            self.write(items[1], 'h', f'{ns}unpack_lane<16u, ::uint16_t>({tmp})')
        else:
            self.code.append(f'const ::uint64_t {tmp} = {sval if sk == "l" else ns + "copy_bits<::uint64_t>(" + sval + ")"};')
            if len(items) == 2:
                for idx, it in enumerate(items):
                    ik = self.regs[it].kind if it in self.regs else ''
                    require(ik in ('r', 'f'), 'mov.b64 2-way unpack expects 32-bit registers')
                    lane = f'{ns}unpack_lane<{idx * 32}u, ::uint32_t>({tmp})'
                    self.write(it, ik, lane if ik == 'r' else f'{ns}copy_bits<float>({lane})')
            elif len(items) == 4:
                for idx, it in enumerate(items):
                    self.write(it, 'h', f'{ns}unpack_lane<{idx * 16}u, ::uint16_t>({tmp})')
            else:
                require(False, 'mov.b64 unpack expects 2x32-bit or 4x16-bit registers')
        return True

    def bulk(self, args):
        """Bulk copies and reductions, st.async and red.async, and the mbarriers with transactions. False for another instruction."""
        op, ns = self.op, '::emu::ptx::bulk::'
        emit = lambda call: self.code.append(ns + call + ';')
        if op in PLAIN:
            require(not args, 'unexpected operands')
            self.code.append('::emu::running_lane(); ' + PLAIN[op] + ';')
            return True
        m = re.fullmatch(r'clusterlaunchcontrol\.try_cancel\.async\.shared::cta\.mbarrier::complete_tx::bytes(\.multicast::cluster::all)?\.b128', op)
        if m:
            require(len(args) == 2, 'expected two addresses')
            emit(f'try_cancel({self.spot(args[0], ".shared::cta")}, {self.spot(args[1], ".shared::cta")}, {str(bool(m[1])).lower()})')
            return True
        if op == 'clusterlaunchcontrol.query_cancel.is_canceled.pred.b128':
            require(len(args) == 2, 'expected a predicate and an answer')
            self.write(args[0], 'p', f'::emu::ptx::bulk::canceled({self.read(args[1], "q")})')
            return True
        m = re.fullmatch(r'clusterlaunchcontrol\.query_cancel\.get_first_ctaid(?:::([xyz])|\.v4)\.b32\.b128', op)
        if m:
            require(len(args) == 2, 'expected a register or four and an answer')
            items = [args[0]] if m[1] else self.vector(args[0], 4)
            require(len(set(items)) == len(items), 'duplicate vector destination')
            self.code.append(f'{{ const auto at = ::emu::ptx::bulk::first_block({self.read(args[1], "q")});')
            for x, field in zip(items, m[1] or 'xyz0'):
                self.write(x, 'r', '0u' if field == '0' else 'at.' + field)
            self.code.append('}')
            return True
        if op == 'mov.u64' and len(args) == 2 and args[1] in SPECIAL64:
            self.code.append('::emu::running_lane();')
            self.write(args[0], 'l', SPECIAL64[args[1]])
            return True
        if op == 'mov.pred' and args[1:] == ['%%is_explicit_cluster']:
            self.write(args[0], 'p', '::emu::bulk::here().given')
            return True
        if op == 'elect.sync':
            require(len(args) == 2 and args[0].startswith('_|'), 'expected _|predicate and a mask')
            site, mask = self.prefix + 'site' + str(len(self.opcodes)), self.word(args[1])
            self.code.append(f'static char {site}; if (!({mask} >> {LANE} & 1u)) ::emu::stop("elect.sync: the calling lane is not in the mask"); ::emu::warp_barrier(&{site}, {mask});')
            self.write(args[0][2:], 'p', f'{mask} << (31u - {LANE}) == 0x80000000u')
            return True
        if op in FENCES:
            require(not args, 'unexpected operands')
            emit('proxy_fence()')
            return True
        if op.startswith('mbarrier.'):
            return self.mbarrier(args, emit)
        m = re.fullmatch(r'st\.bulk(?:\.weak)?(\.shared::cta)?', op)
        if m:
            require(len(args) == 3 and args[2] == '0', 'expected an address, a size and 0')
            size = self.read(args[1], 'l') if getattr(self.regs.get(args[1]), 'kind', '') == 'l' else self.word(args[1])
            emit(f'zero({self.spot(args[0], m[1] or "")}, {size})')
            return True
        m = re.fullmatch(r'(discard)(?:\.global)?\.L2|applypriority(?:\.global)?\.L2::evict_normal', op)
        if m:
            require(len(args) == 2, 'expected an address and 128')
            self.only_128(args[1])
            emit(f'line_of_l2({self.spot(args[0], "")}, {str(bool(m[1])).lower()})')
            return True
        if self.tile(args, emit):
            return True
        policy = lambda: self.code.append(f'::emu::ptx::policy({self.read(args.pop(), "l")});')
        cluster = lambda token: self.spot(token, '.shared::cluster')
        m = re.fullmatch(r'cp\.async\.bulk\.(commit_group|wait_group)(\.read|\.sync_restrict::proxy::async)?', op)
        if m and not (m[1] == 'commit_group' and m[2]):
            if m[1] == 'commit_group':
                require(not args, 'unexpected operands')
                self.code.append('::emu::bulk::commit();')
            else:
                require(len(args) == 1, 'expected an immediate')
                n = args[0] if re.fullmatch('[0-9]{1,6}', args[0]) else f'::emu::ptx::immediate<{self.read(args[0], "n")}>()'
                self.code.append(f'::emu::bulk::wait({n}, {str(m[2] == ".read").lower()});')
            return True
        m = re.fullmatch(r'cp\.async\.bulk\.prefetch\.L2\.global(\.L2::cache_hint)?', op)
        if m:
            require(len(args) == 2 + bool(m[1]), 'wrong operand count')
            if m[1]:
                policy()
            emit(f'prefetch({self.spot(args[0], "")}, {self.word(args[1])})')
            return True
        m = re.fullmatch(r'(st\.async(?:\.weak)?(\.cluster)?|red\.async\.relaxed\.cluster)((?:\.(?:shared::cluster|' + COMPLETE + r'))+)\.([\w.]+)', op)
        if m and sorted(m[3][1:].split('.')) in ([COMPLETE], [COMPLETE, 'shared::cluster']):
            store = m[1].startswith('st')
            if m[4] not in (STORES if store else IN_CLUSTER | {'add.s64'}):
                return False
            require(not m[2], f'{op}: PTX has st.async with an mbarrier but without a scope. ptxas 13.5 takes .cluster for an sm_121a, but it is not PTX')
            require(len(args) == 3, 'wrong operand count')
            # Without .shared::cluster both addresses are generic ones, of 64 bits, as they come from mapa.u64.
            at = cluster if 'shared::cluster' in m[3] else (lambda token: self.spot(token, ''))
            to, word = at(args[0]), at(args[2])
            if store:
                n, kind = STORES[m[4]]
                items = [args[1]] if n == 1 else self.vector(args[1], n)
                values = ', '.join(self.read(x, 'q') if kind == 'q' else self.raw(x, {'r': 'rf', 'l': 'ld'}[kind]) for x in items)
                self.code.append(f'{{ const {TYPES[kind]} value[] = {{{values}}}; {ns}store({to}, value, {word}); }}')
            else:
                emit(f'reduce_one<{BULK_OPS[m[4]]}>({to}, {self.raw(args[1], "l" if m[4].endswith("64") else "r")}, {word})')
            return True
        m = re.fullmatch(r'cp\.(reduce\.)?async\.bulk\.(global\.shared::cta|shared::(?:cta|cluster)\.global|shared::cluster\.shared::cta)\.(.+)', op)
        if not m:
            return False
        parts = m[3].split('.')
        reduction = ''
        if m[1]:
            at = next((i for i, p in enumerate(parts) if p + '.' + '.'.join(parts[i + 1:i + 2]) in BULK_OPS or p + '.' + '.'.join(parts[i + 1:i + 3]) in BULK_OPS), None)
            if at is None:
                return False
            size = 3 if parts[at + 1] == 'noftz' else 2
            reduction = '.'.join(parts[at:at + size])
            del parts[at:at + size]
        have = set(parts)
        out = m[2].startswith('global')
        inside = m[2].endswith('shared::cta') and not out
        need, may = {'bulk_group'} if out else {COMPLETE}, set()
        if not inside:
            may = {'L2::cache_hint'} | (set() if m[1] else {'cp_mask'} if out else {'ignore_oob'} if '::cta' in m[2] else {'multicast::cluster'})
        if len(have) != len(parts) or not need <= have or have - need - may or {'cp_mask', 'L2::cache_hint'} <= have or \
                m[1] and reduction not in (OUTWARD if out else IN_CLUSTER if inside else ()):
            return False
        require(len(args) == 3 + (not out) + 2 * ('ignore_oob' in have) + sum(x in have for x in ('L2::cache_hint', 'multicast::cluster', 'cp_mask')), 'wrong operand count')
        if 'L2::cache_hint' in have:
            policy()
        name = f'reduce_{"out" if out else "shared"}<{BULK_OPS[reduction]}>' if m[1] else ''
        if out:
            mask = ', ' + self.read(args[3], 'h') if 'cp_mask' in have else ''
            emit(f'{name or "copy_out"}({self.spot(args[0], "")}, {self.spot(args[1], ".shared::cta")}, {self.word(args[2])}{mask})')
            return True
        space = '.shared::cta' if m[2].startswith('shared::cta') else '.shared::cluster'
        to, size = self.spot(args[0], space), self.word(args[2])
        if inside:
            emit(f'{name or "copy_shared"}({to}, {self.spot(args[1], ".shared::cta")}, {size}, {self.spot(args[3], space)})')
            return True
        source, which = self.spot(args[1], ''), f'<{ns}Space::{space[9:]}>'
        if 'ignore_oob' in have:
            emit(f'copy{which}({to}, {source}, {size}, {self.spot(args[5], space)}, {self.word(args[3])}, {self.word(args[4])})')
        elif 'multicast::cluster' in have:
            emit(f'multicast{which}({to}, {source}, {size}, {self.spot(args[3], space)}, {self.read(args[4], "h")})')
        else:
            emit(f'copy{which}({to}, {source}, {size}, {self.spot(args[3], space)})')
        return True

    def tile(self, args, emit):
        """Tiles of tensors and the instructions on a tensor map. False for another instruction."""
        op, ns = self.op, 'tensor::'
        m = re.fullmatch(r'tensormap\.replace\.tile((?:\.global_address|\.alloc_(?:small|large|same)){1,2})(\.global|\.shared::cta)?\.b1024(\.b64)?', op)
        if m:
            fields = m[1][1:].split('.')
            moves, classes = 'global_address' in fields, [x[6:] for x in fields if x != 'global_address']
            if len(classes) + moves != len(fields) or len(classes) > 1 or moves != bool(m[3]) or not moves and classes == ['same']:
                return False
            require(len(args) == 1 + moves, 'wrong operand count')
            value = (f', {self.read(args[1], "l")}' if moves else '') + (f', ::emu::ptx::bulk::tensor::Alloc::{classes[0]}' if classes else '')
            emit(f'{ns}replace_{"address" if moves else "class"}({self.spot(args[0], m[2] if m[2] == ".shared::cta" else "")}{value})')
            return True
        m = re.fullmatch(r'tensormap\.query\.alloc_class_large(\.global|\.shared::cta|\.const|\.param(?:::entry)?)?\.b1024', op)
        if m:
            require(len(args) == 2, 'expected a predicate and an address')
            self.write(args[0], 'p', f'::emu::ptx::bulk::tensor::is_large({self.spot(args[1], m[1] if m[1] == ".shared::cta" else "")})')
            return True
        m = re.fullmatch(r'tensormap\.replace\.tile\.(\w+)(\.global|\.shared::cta)?\.b1024\.(b32|b64)', op)
        if m:
            kind = MAP_FIELDS.get(m[1])
            if not kind or (m[3] == 'b64') != (kind[-1] == 'l'):
                return False
            require(len(args) == 1 + len(kind), 'wrong operand count')
            which = ''
            if len(kind) == 2:
                require(re.fullmatch('[0-4]', args[1]) or getattr(self.regs.get(args[1]), 'kind', '') == 'n', 'expected a dimension from 0 to 4')
                which = ', ::emu::ptx::bulk::tensor::up_to<' + (args[1] if args[1].isdigit() else self.read(args[1], 'n')) + ', 4>()'
            most = {'interleave_layout': 2, 'swizzle_mode': 3, 'fill_mode': 1, 'swizzle_atomicity': 3, 'elemtype': 15}.get(m[1])
            if most is None:
                value = self.read(args[-1], 'l') if kind[-1] == 'l' else self.word(args[-1])
            else:
                require(args[-1].isdigit() or getattr(self.regs.get(args[-1]), 'kind', '') == 'n', 'expected an immediate')
                value = '::emu::ptx::bulk::tensor::up_to<' + (args[-1] if args[-1].isdigit() else self.read(args[-1], 'n')) + f', {most}>()'
            emit(f'{ns}replace<::emu::ptx::bulk::tensor::Part::{m[1]}>({self.spot(args[0], ".shared::cta" if "shared" in (m[2] or "") else "")}, {value}{which})')
            return True
        if re.fullmatch(r'tensormap\.cp_fenceproxy\.global\.shared::cta\.tensormap::generic\.release\.(cta|cluster|gpu|sys)\.sync\.aligned', op):
            require(len(args) == 3, 'expected two addresses and 128')
            self.only_128(args[2])
            site = self.prefix + 'site' + str(len(self.opcodes))
            self.code.append(f'static char {site}[2];')
            emit(f'{ns}copy_map({site}, {self.spot(args[0], "")}, {self.spot(args[1], ".shared::cta")})')
            return True
        if re.fullmatch(r'fence\.proxy\.tensormap::generic\.acquire\.(cta|cluster|gpu|sys)', op):
            require(len(args) == 2, 'expected an address and 128')
            self.only_128(args[1])
            emit(f'{ns}acquire({self.spot(args[0], "")})')
            return True
        if op == 'prefetch.tensormap':
            require(len(args) == 1, 'expected an address')
            emit(f'{ns}prefetch_map({self.spot(args[0], "")})')
            return True
        m = re.fullmatch(r'cp\.(reduce\.)?async\.bulk\.(prefetch\.)?tensor\.([1-5])d\.(L2\.global|global\.shared::cta|shared::(?:cta|cluster)\.global)((?:\.[\w:]+)*)', op)
        if not m or bool(m[2]) != m[4].startswith('L2') or m[1] and not m[4].startswith('global'):
            return False
        parts = m[5].split('.')[1:]
        have, rank = set(parts), int(m[3])
        out, cluster = m[4].startswith('global'), 'cluster' in m[4]
        need = set() if m[2] else {'bulk_group'} if out else {COMPLETE}
        may = {'tile', 'L2::cache_hint'} | ({'multicast::cluster'} if cluster else set())
        operation = have & {'add', 'min', 'max', 'inc', 'dec', 'and', 'or', 'xor'} if m[1] else set()
        gather = 'tile::gather4' in have and m[4].startswith('shared::cta') and rank == 2 and 'tile' not in have
        if gather:
            may.add('tile::gather4')
        if len(have) != len(parts) or not need <= have or have - need - may - operation or len(operation) != bool(m[1]):
            return False
        if 'L2::cache_hint' in have:
            require(len(args) > 1, 'expected a cache policy')
            self.code.append(f'::emu::ptx::policy({self.read(args.pop(), "l")});')
        require(len(args) == (1 if m[2] else 2 if out else 3) + ('multicast::cluster' in have), 'wrong operand count')
        source = args[0] if out or m[2] else args[1]
        found = re.fullmatch(r'\[\s*(%?\w+)\s*,\s*\{([^{}]*)\}\s*\]', source)
        require(found, 'expected [tensor map, {coordinates}]')
        items = [x.strip() for x in found[2].split(',')]
        require(len(items) == (5 if gather else rank), 'wrong number of coordinates')
        values = ', '.join(f'::int32_t({"-" + self.word(x[1:]) if re.fullmatch("-[0-9]+", x) else self.word(x)})' for x in items)
        where = f'{self.read(found[1], "l")}, at'
        if m[2]:
            call = f'prefetch<{rank}>({where})'
        elif out:
            kind = next(iter(operation), '')
            name = f'reduce_out<{rank}, ::emu::ptx::bulk::Op::{kind}{"_" * (kind in ("and", "or", "xor"))}>' if kind else f'copy_out<{rank}>'
            call = f'{name}({where}, {self.spot(args[1], ".shared::cta")})'
        else:
            space = '.shared::cluster' if cluster else '.shared::cta'
            to, word = self.spot(args[0], space), self.spot(args[2], space)
            mask = f', {self.read(args[3], "h")}' if 'multicast::cluster' in have else ''
            name = f'multicast<{rank}>' if mask else 'gather4' if gather else f'copy<{rank}, ::emu::ptx::bulk::Space::{space[9:]}>'
            call = f'{name}({to}, {where}, {word}{mask})'
        self.code.append(f'{{ const ::int32_t at[5] = {{{values}}}; ::emu::ptx::bulk::tensor::{call}; }}')
        return True

    def only_128(self, token):
        if token != '128':
            require(getattr(self.regs.get(token), 'kind', '') == 'n', 'expected 128')
            self.code.append(f'static_assert({self.read(token, "n")} == 128, "a tensor map has 128 bytes");')

    def spot(self, token, space):
        """The address in brackets: 64 bits for global memory and without a space, and 32 in shared memory, where a GB10 does not look at the upper half of 64."""
        m = re.fullmatch(r'\[\s*(%?\w+)\s*(?:\+\s*([0-9]{1,6})\s*)?\]', token)
        require(m, 'expected [register] or [register+offset]')
        value = f'::uint32_t({self.raw(m[1], "rl")})' if space else self.read(m[1], 'l')
        return value + (f' + {m[2]}u' if m[2] else '')

    def shared_place(self, token):
        """[register] of 32 bits as it is, which can still have the whole address of the host, and what else spot() takes."""
        reg = self.regs.get(token[1:-1].strip())
        return self.spot(token, '.shared') if '+' in token or reg and reg.kind == 'l' else self.address(token, 'r')

    def mbarrier(self, args, emit):
        op = self.op
        if op == 'mbarrier.pending_count.b64':
            require(len(args) == 2, 'expected a register and a state')
            self.write(args[0], 'r', f'::emu::mbarrier_pending({self.read(args[1], "l")})')
            return True
        m = re.fullmatch(r'mbarrier\.check_layout\.layout::v([01])(\.shared(?:::cta)?)\.b64', op)
        if m:
            require(len(args) == 2, 'expected a predicate and an address')
            self.write(args[0], 'p', f'::emu::ptx::bulk::layout({self.spot(args[1], m[2])}, {m[1]}u)')
            return True
        what, m = next(((k, m) for k, p in BARRIERS.items() for m in [p.fullmatch(op)] if m), (None, None))
        if not m:
            return False
        space = m['space'] or ''
        which = f'<::emu::ptx::bulk::Space::{"cluster" if space.endswith("cluster") else "cta"}>'
        if space.endswith('cluster') and what in ('init', 'inval', 'test_wait', 'try_wait'):
            return False
        if what == 'inval':
            require(len(args) == 1, 'wrong operand count')
            emit(f'inval({self.spot(args[0], space)})')
        elif what in ('init', 'expect_tx', 'complete_tx'):
            require(len(args) == 2, 'wrong operand count')
            word, n = self.spot(args[0], space), self.word(args[1])
            emit((f'init({word}, {n}, 1u)' if m['version'] == '1' else f'init({word}, {n})') if what == 'init' else f'transact{which}({word}, {n}, {str(what == "expect_tx").lower()})')
        elif what in ('arrive', 'arrive_drop'):
            require(len(args) in ((3,) if m['expect'] or m['part'] else (2, 3)), 'wrong operand count')
            n = self.word(args[2]) if len(args) == 3 else '1u'
            call = f'::emu::ptx::bulk::arrive{which}({self.spot(args[1], space)}, {"1u, " + n if m["expect"] else n + ", 0u"}, {str(what == "arrive_drop").lower()})'
            if m['part']:
                require(not re.search(r'\.relaxed\.|cluster', op), '.noComplete takes no .relaxed, .cluster or .shared::cluster')
                call = f'::emu::ptx::bulk::arrive_part{which}({self.spot(args[1], space)}, {n}, {str(what == "arrive_drop").lower()})'
            if args[0] == '_':
                self.code.append(call + ';')
            else:
                require(not space.endswith('cluster'), 'mbarrier of shared::cluster gives no state')
                self.write(args[0], 'l', call)
        else:
            require(len(args) > 2, 'wrong operand count')
            dest, report = args[0].split('|'), None
            if len(dest) == 2 and not args[1].startswith('['):
                report, args = args[1], [args[0]] + args[2:]
            require(m['phase'] != 'conditional' or m['parity'], 'the conditional phase takes a parity')
            require(len(dest) == 1 or len(dest) == 2 and m['phase'] == 'primary', 'only .phase_type::primary has a report')
            require(len(args) == 3 or len(args) == 4 and what == 'try_wait', 'wrong operand count')
            if len(args) == 4:
                self.word(args[3])  # a time limit: only a hint
            state = self.word(args[2]) if m['parity'] else self.read(args[2], 'l')
            self.write(dest[0], 'p', f'::emu::ptx::bulk::wait{"" if m["parity"] else "_state"}({self.spot(args[1], space)}, {state}, {str(what == "try_wait").lower()})')
            for name, kind in zip((dest + [None])[1:2] + [report], 'pb'):  # the report, which only `fabric` writes on an sm_121a
                if name:
                    self.write(name, kind, 'false' if kind == 'p' else '::uint8_t(0)')
        return True

    def createpolicy(self, op, args):
        """A cache-policy word as a GB10 computes it. ptxas folds what it knows, so a literal size takes its classes."""
        kind, base = POLICIES[op]
        ns = '::emu::ptx::createpolicy::'
        if kind == 'cvt':
            require(len(args) == 2, 'expected destination and access property')
            self.write(args[0], 'l', self.read(args[1], 'l'))  # the GB10 keeps the word
            return
        if kind == 'fractional':
            require(len(args) in (1, 2), 'expected destination and fraction')
            fraction = '0x3f800000u' if len(args) == 1 else None
            if fraction is None and (re.fullmatch(r'0[fF][0-9a-fA-F]{8}', args[1]) or
                                     re.fullmatch(r'[0-9]+\.[0-9]*([eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+', args[1])):
                bits = int(args[1][2:], 16) if args[1][1] in 'fF' and args[1][0] == '0' else \
                    struct.unpack('<I', struct.pack('<f', float(args[1])))[0]
                value = struct.unpack('<f', struct.pack('<I', bits))[0]
                require(0 < value <= 1, 'fraction outside (0, 1]')  # ptxas refuses it
                fraction = f'0x{bits:08x}u'
            if fraction is None:
                fraction = f'::emu::bits<::uint32_t>({self.read(args[1], "f")})'
            self.write(args[0], 'l', f'{ns}fractional({base}, {fraction})')
            return
        require(len(args) == 4, 'expected destination, address, primary and total size')
        m = re.fullmatch(r'\[\s*(%\w+)\s*\]', args[1])
        require(m, 'expected [register] address')
        address = self.read(m[1], 'l')
        sizes = []
        for token in args[2:]:
            literal = re.fullmatch(r'0|[1-9][0-9]{0,9}|0[xX][0-9a-fA-F]{1,8}', token)
            sizes.append((int(token, 0) if literal else None, self.word(token)))
        (primary, primary_code), (total, total_code) = sizes
        if primary is not None and total is not None:
            require(primary <= total, 'primary size above total size')  # ptxas refuses it
        self.write(args[0], 'l', f'{ns}range({base}, {address}, {primary_code}, {total_code})')

    def raw(self, token, allowed):
        """The bits of a register, or of a constant 0f… where a register may be FP32."""
        if 'f' in allowed and re.fullmatch('0f[0-9a-fA-F]{8}', token):
            return f'0x{token[2:]}u'
        reg = self.regs.get(token)
        require(reg and reg.kind in allowed, f'expected a register of {" or ".join(allowed)}, got {token}')
        value = self.read(token, reg.kind)
        return value if reg.kind in 'rl' else f'::emu::bits<::uint{64 if reg.kind == "d" else 32}_t>({value})'

    def write_raw(self, items, allowed, array):
        require(len(set(items)) == len(items), 'duplicate destination')
        for i, item in enumerate(items):
            reg = self.regs.get(item)
            require(reg and reg.kind in allowed, f'expected a register of {" or ".join(allowed)}, got {item}')
            self.write(item, reg.kind, f'{array}[{i}]' if reg.kind in 'rl' else f'::emu::bits<{TYPES[reg.kind]}>({array}[{i}])')

    @staticmethod
    def group(token):
        require(token.startswith('{') and token.endswith('}'), 'expected registers in braces')
        return [t.strip() for t in token[1:-1].split(',')]

    # Shape, how many elements the coordinates have, whether the first one is a layer, how many are used after it, and how many a gradient has
    TEXTURES = {'1d': ('D1', 1, False, 1, 1), '2d': ('D2', 2, False, 2, 2), '3d': ('D3', 4, False, 3, 4), 'a1d': ('Layered1', 2, True, 1, 1), 'a2d': ('Layered2', 4, True, 2, 2),
                'cube': ('Cube', 4, False, 3, 4), 'acube': ('LayeredCube', 4, True, 3, 4)}

    def texture(self, args):
        """tex and tld4 with a texture object. False for another instruction."""
        m = re.fullmatch(r'(?:tex(\.base|\.level|\.grad)?|tld4\.([rgba]))\.(1d|2d|3d|a1d|a2d|cube|acube)\.(v4\.(?:u32|s32|f32|f16)|v2\.f16x2)\.(s32|f32)', self.op)
        if not m:
            return False
        detail, component, geometry, result, coordinates = m[1] or '.base', m[2], m[3], m[4], m[5]
        shape, size, layered, used, slope = self.TEXTURES[geometry]
        fetch = coordinates == 's32'
        require(not fetch or geometry == '1d' and detail == '.base' and not component, 'whole-number coordinates are there for tex.1d of linear memory alone')
        require(not component or geometry == '2d' and 'f16' not in result, 'tld4 is there for .2d without .f16 alone')
        require(len(args) >= 2 + {'.base': 0, '.level': 1, '.grad': 2}[detail], 'wrong operand count')
        dest, _, resident = (x.strip() for x in args[0].partition('|'))
        items = self.group(dest)
        require(len(items) == (2 if result == 'v2.f16x2' else 4), 'wrong number of registers')
        found = re.fullmatch(r'\[\s*(%?\w+)\s*,\s*(\{[^{}]*\}|%?\w+)\s*\]', args[1])
        require(found and (found[2][0] == '{' or not fetch), 'expected [texture object, {coordinates}]: a sampler of its own is not there')
        at = self.group(found[2]) if found[2][0] == '{' else [found[2]]
        require(len(at) == size, 'wrong number of coordinates')
        real = lambda x: f'::emu::bits<float>({self.raw(x, "rf")})'
        three = lambda xs: '{' + ', '.join([real(x) for x in xs[:used]] + ['0.0f'] * (3 - used)) + '}'
        rest, more = args[2:], ''
        if detail == '.level':
            more = f', {real(rest.pop(0))}'
        elif detail == '.grad':
            slopes = [self.group(x) for x in rest[:2]]
            require(all(len(x) == slope for x in slopes), 'wrong number of derivatives')
            more, rest = f', 0.0f, {three(slopes[0])}, {three(slopes[1])}', rest[2:]
        require(not any(x.startswith('{') for x in rest), 'an offset of a texture read is not there')
        require(len(rest) <= (not fetch and geometry != '3d' and detail != '.grad'), 'a depth compare is there without .grad and .3d alone')
        for x in rest:
            self.raw(x, 'rf')  # a texture of colors does not look at the value to compare with
        layer = f'::int32_t({self.word(at[0])})' if fetch or layered else f'{"rgba".index(component)}' if component else '0'
        shape = 'Fetch' if fetch else 'Gather' if component else shape
        ns = '::emu::ptx::texture::'
        where = '{0.0f, 0.0f, 0.0f}' if fetch else three(at[layered:])
        self.code.append(f'{{ const auto texel = {ns}read({self.read(found[1], "l")}, {ns}Shape::{shape}, {ns}Detail::{"Gradient" if detail == ".grad" else detail[1:].capitalize()}, {layer}, {where}{more});')
        for i, item in enumerate(items):
            if item != '_':
                if result == 'v2.f16x2':
                    self.write(item, 'r', f'texel.half[{2 * i}] | ::uint32_t(texel.half[{2 * i + 1}]) << 16')
                elif result == 'v4.f16':
                    self.write(item, 'h', f'texel.half[{i}]')
                else:
                    kind = getattr(self.regs.get(item), 'kind', 'r')
                    require(kind == 'r' or kind == 'f' and result == 'v4.f32', f'expected a register of 32 bits, got {item}')
                    self.write(item, kind, f'texel.word[{i}]' if kind == 'r' else f'::emu::bits<float>(texel.word[{i}])')
        if resident:
            self.write(resident, 'p', 'texel.resident')
        self.code.append('}')
        return True

    # The type of the surface, and where x, y and z are among the coordinates. A layer is z. A name of three dimensions or a layer of two has one number more
    SURFACES = {'1d': ('1D', 1, (0, None, None)), '2d': ('2D', 2, (0, 1, None)), '3d': ('3D', 4, (0, 1, 2)), 'a1d': ('1DLayered', 2, (1, None, 0)), 'a2d': ('2DLayered', 4, (1, 2, 0))}

    # sured.b: the operations and operand types that ptxas 13.5 takes for an sm_121a, with the C type of each
    REDUCTIONS = {('add', 'u32'): '::uint32_t', ('add', 's32'): '::uint32_t', ('add', 'u64'): '::uint64_t',
                  **{(op, t): c for op in ('min', 'max') for t, c in (('u32', '::uint32_t'), ('s32', '::int32_t'), ('u64', '::uint64_t'), ('s64', '::int64_t'))},
                  ('and', 'b32'): '::uint32_t', ('or', 'b32'): '::uint32_t'}

    def reduction(self, args):
        """sured.b with a surface object, at a byte offset as a GB10 has it. tests/ptx_surface_reduce/README.md has the rules."""
        m = re.fullmatch(r'sured\.b\.(add|min|max|and|or)\.(1d|2d|3d)\.([us](?:32|64)|b32)\.(trap|clamp|zero)', self.op)
        require(m and (m[1], m[3]) in self.REDUCTIONS, 'unsupported opcode')
        op, geometry, ctype, mode = m[1], m[2], self.REDUCTIONS[m[1], m[3]], m[4]
        require(len(args) == 2, 'wrong operand count')
        found = re.fullmatch(r'\[\s*(%?\w+)\s*,\s*(\{[^{}]*\}|%?\w+)\s*\]', args[0])
        require(found, 'expected [surface object, {coordinates}]')
        at = self.group(found[2]) if found[2][0] == '{' else [found[2]]
        kind, size, order = self.SURFACES[geometry]
        require(len(at) == size, 'wrong number of coordinates')
        at = [self.word(x) for x in at]
        where = ', '.join('0u' if i is None else at[i] for i in order)
        wide = m[3].endswith('64')
        reg = self.regs.get(args[1])
        require(reg and reg.kind == ('l' if wide else 'r'), f'expected a register of {"l" if wide else "r"}, got {args[1]}')
        value = f'{ctype}({self.read(args[1], reg.kind)})'
        self.code.append(f'::emu::ptx::surface::reduce<::emu::ptx::surface::k{op.capitalize()}>({self.read(found[1], "l")}, '
                         f'::emu::ptx::surface::k{kind}, {where}, ::cudaBoundaryMode{mode.capitalize()}, {value});')
        return True

    def surface(self, args):
        """suld.b and sust.b with a surface object: bytes as they are, and sured.b. False for another instruction."""
        if self.op.startswith('sured.b.'):
            return self.reduction(args)
        m = re.fullmatch(r'su(ld|st)\.b\.(1d|2d|3d|a1d|a2d)(?:\.v([24]))?\.b(8|16|32|64)\.(trap|clamp|zero)', self.op)
        if not m:
            return False
        load, geometry, count, width, mode = m[1] == 'ld', m[2], int(m[3] or 1), int(m[4]), m[5]
        require(count * width <= 128, 'more than 16 bytes at once')
        require(len(args) == 2, 'wrong operand count')
        items, place = args if load else args[::-1]
        items = self.group(items) if items[0] == '{' else [items]
        require(len(items) == count, 'wrong number of registers')
        found = re.fullmatch(r'\[\s*(%?\w+)\s*,\s*(\{[^{}]*\}|%?\w+)\s*\]', place)
        require(found, 'expected [surface object, {coordinates}]')
        at = self.group(found[2]) if found[2][0] == '{' else [found[2]]
        kind, size, order = self.SURFACES[geometry]
        require(len(at) == size, 'wrong number of coordinates')
        at = [self.word(x) for x in at]
        where = ', '.join('0u' if i is None else at[i] for i in order)
        call = f'::emu::ptx::surface::{"load" if load else "store"}({self.read(found[1], "l")}, ::emu::ptx::surface::k{kind}, {where}, ::cudaBoundaryMode{mode.capitalize()}, part);'
        allowed = {8: 'hr', 16: 'h', 32: 'rf', 64: 'ld'}[width]  # of 8 bits, the lower ones of a register
        if load:
            require(len(set(items)) == len(items), 'duplicate destination')
            self.code.append(f'{{ ::uint{width}_t part[{count}]; {call}')
            for i, item in enumerate(items):
                reg = self.regs.get(item)
                require(reg and reg.kind in allowed, f'expected a register of {" or ".join(allowed)}, got {item}')
                self.write(item, reg.kind, f'part[{i}]' if reg.kind in 'hrl' else f'::emu::bits<{TYPES[reg.kind]}>(part[{i}])')
            self.code.append('}')
            return True
        values = []
        for item in items:
            reg = self.regs.get(item)
            require(reg and reg.kind in allowed, f'expected a register of {" or ".join(allowed)}, got {item}')
            value = self.read(item, reg.kind)
            values.append(f'::uint{width}_t({value})' if reg.kind in 'hrl' else f'::emu::bits<::uint{width}_t>({value})')
        self.code.append(f'{{ const ::uint{width}_t part[] = {{{", ".join(values)}}}; {call} }}')
        return True

    def selector(self, token, register):
        """An immediate, or a 16-bit register where PTX takes one. The instruction itself refuses what is out of range."""
        reg = self.regs.get(token)
        if reg and reg.kind == 'n':
            return f'::emu::ptx::immediate<{self.read(token, "n")}>()'
        if reg and register:
            return self.read(token, 'h')
        require(re.fullmatch(r'\d', token), f'expected an immediate{" or 16-bit register" if register else ""}, got {token}')
        return token + 'u'

    def product(self, name, args):
        sparse, scaled = name.startswith('mma.sp'), 'block_scale' in name
        require(len(args) == 4 + 2 * sparse + 4 * scaled, 'wrong operand count')
        types = spelling(name)[1]
        wide = types[0] == 'f64'
        floats = lambda t: 'ld' if wide else 'rf' if t == 'f32' else 'r'
        d, a, b, c = map(self.group, args[:4])
        # What ptxas has: FP32 registers for factors without scales, but not for FP16, dense BF16 and TF32, and A of m8n8k16
        plain = not scaled and types[1] != 'f16' and (sparse or types[1] not in ('bf16', 'tf32'))
        kinds = [floats('f32' if plain and '.m8n8k16.' not in name else ''), floats('f32' if plain else ''), floats(types[3])]
        for label, items, allowed in zip('abc', (a, b, c), kinds):
            self.code.append(f'const ::uint{64 if wide else 32}_t {label}[] = {{' + ', '.join(self.raw(x, allowed) for x in items) + '};')
        self.code.append(f'::uint{64 if wide else 32}_t d[{len(d)}];')
        self.code.append(f'static_assert(::emu::ptx::fits(form, d, a, b, c), "{name}: wrong number of registers");')
        more, rest = '', args[4:]
        if sparse:
            more += f', {self.read(rest[0], "r")}, {self.selector(rest[1], False)}'
            rest = rest[2:]
        for i in range(0, len(rest), 2):
            pick = self.group(rest[i + 1])
            require(len(pick) == 2, 'expected {byte, thread}')
            more += f', {self.read(rest[i], "r")}, ::emu::mma::Pick{{{self.selector(pick[0], True)}, {self.selector(pick[1], True)}}}'
        self.code.append(f'::emu::mma::sync(form, d, a, b, c{more});')
        self.write_raw(d, floats(types[0]), 'd')

    def wmma(self, args):
        """wmma.load, wmma.store and wmma.mma. What comes after .aligned stands in any order, but for the types. The library refuses at compile time what an sm_121a does not have."""
        m = re.fullmatch(r'wmma\.(load\.[abc]|store\.d|mma|mma\.(?:xor|and)\.popc)\.sync\.aligned((?:\.[\w:]+)+)', self.op)
        if not m:
            return False
        what, words = m[1], m[2][1:].split('.')
        shapes = [x for x in words if x in WMMA]
        layouts = [x for x in words if x in ('row', 'col')]
        spaces = [x for x in words if x in ('global', 'shared', 'shared::cta')]
        rounds = [x for x in words if x in ('rn', 'rz', 'rm', 'rp')]
        types = [x for x in words if x in WMMA_TYPES]
        saturate = 'satfinite' in words
        require(len(shapes) == 1 and len(shapes + layouts + spaces + rounds + types) + saturate == len(words), 'unknown words in the name')
        ns, size = '::emu::ptx::wmma::', ', '.join(re.findall(r'\d+', shapes[0]))
        kind = lambda t: '::emu::mma::Type::' + t
        rows = lambda layout: str(layout == 'row').lower()
        wide = types[:1] == ['f64']
        held = lambda t: 'ld' if wide else 'rf' if t == 'f32' else 'r'
        if what.startswith('mma'):
            require(len(layouts) == 2 and not spaces and len(rounds) <= wide and len(args) == 4, 'expected two layouts, four operands, and a rounding only for f64')
            require(len(types) == 2 or len(types) == 4 and types[1] == types[2] != 'f16', 'expected the types of D, A, B and C, or for FP16 those of D and C')
            types = [types[0], 'f16', 'f16', types[1]] if len(types) == 2 else types
            d, t, _, c = types
            popc = what != 'mma'
            require(popc == (t == 'b1') and (not saturate or t in ('u8', 's8', 'u4', 's4')), 'the name mixes what does not go together')
            require((d, c) in {'f16': [(x, y) for x in ('f16', 'f32') for y in ('f16', 'f32')], 'bf16': [('f32', 'f32')], 'tf32': [('f32', 'f32')], 'f64': [('f64', 'f64')]}.get(t, [('s32', 's32')]), 'no such accumulator')
            groups = [self.group(x) for x in args]
            self.code.append('{')
            for label, items, allowed in zip('abc', groups[1:], (held(t), held(t), held(c))):
                self.code.append(f'const ::uint{64 if wide else 32}_t {label}[] = {{' + ', '.join(self.raw(x, allowed) for x in items) + '};')
            self.code.append(f'::uint{64 if wide else 32}_t d[{len(groups[0])}];')
            self.code.append(f'{ns}product<{size}, {kind(d)}, {kind(t)}, {kind(c)}, {rows(layouts[0])}, {rows(layouts[1])}>(d, a, b, c, {str(saturate).lower()}, {str("xor" in what).lower()}, '
                             f'::emu::mma::Form::{rounds[0] if rounds else "rn"});')
            self.write_raw(groups[0], held(d), 'd')
            self.code.append('}')
            return True
        require(len(layouts) == len(types) == 1 and len(spaces) < 2 and not rounds and not saturate and len(args) in (2, 3), 'expected one layout, one type and at most one memory')
        load = what.startswith('load')
        items = self.group(args[0 if load else 1])
        place = self.spot(args[1 if load else 0], 'shared' if spaces and spaces[0] != 'global' else '') + (', ' + self.word(args[2]) if len(args) == 3 else '')
        self.code.append(f'{{ ::uint{64 if wide else 32}_t r[{len(items)}]' + (';' if load else ' = {' + ', '.join(self.raw(x, held(types[0])) for x in items) + '};'))
        if load:
            self.code.append(f"{ns}load<'{what[-1]}', {size}, {kind(types[0])}, {rows(layouts[0])}>(r, {place});")
            self.write_raw(items, held(types[0]), 'r')
        else:
            self.code.append(f'{ns}store<{size}, {kind(types[0])}, {rows(layouts[0])}>({place.split(", ")[0]}, r{"".join(", " + x for x in place.split(", ")[1:])});')
        self.code.append('}')
        return True

    def rows(self, name, args):
        require(len(args) == 2, 'expected two operands')
        if name.startswith('mov'):
            self.code.append('::uint32_t d[1];')
            self.code.append(f'::emu::mma::movmatrix(form, d[0], {self.raw(args[1], "rf")});')
            self.write_raw([args[0]], 'rf', 'd')
            return
        load = name.startswith('ld')
        registers, address = args if load else args[::-1]
        items = self.group(registers)
        self.code.append(f'static_assert(form.registers() == {len(items)}, "{name}: wrong number of registers");')
        m = re.fullmatch(r'\[\s*(%?\w+)\s*(?:\+\s*([0-9]{1,6})\s*)?\]', address)
        require(m, 'expected [register] or [register+offset]')
        # In shared memory a GB10 looks at the lower half of an address alone.
        value = f'::uint32_t({self.raw(m[1], "rl")})' if '.shared' in name else self.read(m[1], 'l')
        pointer = f'::emu::ptx::row(form, {value} + {m[2] or 0}u)'
        if load:
            self.code.append(f'::uint32_t d[{len(items)}]; ::emu::mma::ldmatrix(form, d, {pointer});')
            self.write_raw(items, 'rf', 'd')
        else:
            values = ', '.join(self.raw(x, 'rf') for x in items)
            self.code.append(f'const ::uint32_t r[] = {{{values}}}; ::emu::mma::stmatrix(form, {pointer}, r);')

    def bit_operation(self, args):
        op = self.op
        kinds, fn = BIT_OPS[op]
        require(len(args) == len(kinds), 'wrong bit operation operand count')
        src = []
        for i, (token, k) in enumerate(zip(args[1:], kinds[1:]), start=1):
            if k != 'r':
                src.append(self.read(token, k))
            elif op == 'fns.b32' and i == 3 and re.fullmatch(r'-[1-9][0-9]{0,9}', token):
                require(int(token) >= -2147483648, 'offset outside s32')
                src.append(str(int(token) & 0xffffffff) + 'u')
            else:
                value = self.word(token)
                if token not in self.regs:
                    if op.startswith(('bfe.', 'bfi.')) and i >= len(kinds) - 2:
                        require(int(token, 0) <= 255, 'position and length must be in 0..255')
                    if op == 'fns.b32' and i == 2:
                        require(int(token, 0) < 32, 'base outside 0..31')
                src.append(value)
        if op.startswith(('bfe.', 'bfi.')):
            src.append(f'"{op}: position and length must be in 0..255"')
        if fn in ('~', '!'):
            value = f'{fn}{src[0]}'
        elif fn in ('&', '|', '^', '&&', '||', '!='):
            value = f'{src[0]} {fn} {src[1]}'
        else:
            value = f'{fn}({", ".join(src)})'
        self.write(args[0], kinds[0], value)

    def truth(self, args):
        combine = LOP3[self.op]
        require(len(args) == (6 if combine else 5), 'wrong logic operand count')
        dest = [item.strip() for item in args[0].split('|')]
        require(len(dest) == (2 if combine else 1), 'expected a word and a predicate with .or or .and')
        q = self.read(args[5], 'p') if combine else None
        values = ', '.join(self.word(t) for t in args[1:4])
        token = args[4]
        if token in self.regs:
            table = self.read(token, 'n')
        else:
            require(re.fullmatch(r'0|[1-9][0-9]{0,2}|0[xX][0-9a-fA-F]{1,8}', token) and int(token, 0) <= 255,
                    'expected an 8-bit truth table immediate')
            table = self.word(token)
        name = self.prefix + 'logic' + str(len(self.opcodes))
        self.code.append(f'const ::uint32_t {name} = ::emu::ptx::bitops::logic<{table}>({values});')
        if not combine or dest[0] != '_':
            self.write(dest[0], 'r', name)
        if combine:
            self.write(dest[1], 'p', f'({name} != 0) {combine} {q}')

    def mixed_sat_byte(self, args, kinds, fn):
        physical, signed = MIXED_SAT_BYTE[self.op]
        regs = [self.regs.get(arg) for arg in args]
        if not all(reg and reg.kind == kind for reg, kind in zip(regs, physical)):
            return False
        source = self.read(args[1], physical[1])
        result = f'{fn}({TYPES[kinds[1]]}({source}))'
        if signed:
            result = f'::uint32_t(::int8_t({result}))'
        self.write(args[0], physical[0], result)
        return True

    def instruction(self, args):
        op = self.op
        plain = async_global(op)
        if plain:
            require(plain[0], plain[1])
            require(not any(arg.startswith('[') and '+' in arg for arg in args), f'{op}: an address with an offset is not lowered, as on {plain[0]}')
            self.op = plain[0]
            try:
                self.instruction(args)
            finally:
                self.op = op
            return
        base = None if op in CACHE or op in LOADS or op in GLOBAL_LDST or op in GENERIC else hinted_base(op)
        if base:
            if '.L2::cache_hint' in op:
                require(args, 'expected a cache policy')
                self.code.append(f'::emu::ptx::policy({self.read(args.pop(), "l")});')
            self.op = base
            try:
                self.instruction(args)
            except Refuse:
                self.op = op
                raise
            self.op = op
            return
        wide_fp16 = self.regs.get(args[0]) if op in WIDE_FP16_DEST and len(args) == 2 else None
        if wide_fp16 and wide_fp16.kind in ('r', 'l'):
            source = self.read(args[1], 'f')
            self.write(args[0], wide_fp16.kind, f'{WIDE_FP16_DEST[op]}({source})')
            return
        if op in LOCAL_DISPLACED_OPS and any(arg.startswith('[') and '+' in arg for arg in args):
            self.displaced_local(args)
            return
        # An explicit barrier update retires local states. An async data
        # operation with implicit byte completion does not overwrite the
        # saved pre-arrival count or the phase named by a local state.
        if self.tokens and (op.startswith(('mbarrier.init.', 'mbarrier.inval.', 'mbarrier.arrive',
                                           'mbarrier.expect_tx.', 'mbarrier.complete_tx.'))
                            or op in MB_COPY):
            self.tokens.clear()
        wide_half = self.regs.get(args[1]) if op in WIDE_HALF_WIDEN and len(args) == 2 else None
        if wide_half and wide_half.kind in ('r', 'l'):
            kind, fn = WIDE_HALF_WIDEN[op]
            value = self.read(args[1], wide_half.kind)
            self.write(args[0], kind, f'{fn}(::uint16_t({value}))')
        elif op in CONST_DISPLACED_OPS and any(arg.startswith('[') and '+' in arg for arg in args):
            self.displaced_const(args)
        elif op in SCALAR:
            kinds, fn = SCALAR[op]
            if op in DEFAULT_ROUNDING and op not in CUB_SUMS:
                require(self.fmad_off, 'default rounding requires --fmad-off and CUDA --fmad=false')
            require(len(args) == len(kinds), 'wrong scalar operand count')
            if op in MIXED_SAT_BYTE and self.mixed_sat_byte(args, kinds, fn):
                return
            src = ', '.join(self.read(x, k) for x, k in zip(args[1:], kinds[1:]))
            if op in ARITHMETIC or op in MIXED or op in DEFAULT_ROUNDING:
                src = f'"{op}: ambiguous NaN payloads", {src}'
            value = f'{fn}({src})'
            kind = kinds[0]
            dest = self.regs.get(args[0])
            if op in WIDE_INT_DESTS and dest and dest.kind in ('r', 'l'):
                kind = dest.kind
                signed = str(WIDE_INT_DESTS[op]).lower()
                value = f'::emu::ptx::cvtint::extend<{TYPES[kind]}, {signed}>({value})'
            elif (op in BYTE_INT_CVT and dest and dest.kind in REG_WIDTH and kind in REG_WIDTH
                  and REG_WIDTH[dest.kind] > REG_WIDTH[kind]):
                kind = dest.kind
                value = f'::emu::ptx::cvtint::extend<{TYPES[kind]}, {str(BYTE_INT_CVT[op]).lower()}>({value})'
            self.write(args[0], kind, value)
        elif op in BIT_OPS:
            self.bit_operation(args)
        elif op in GLOBAL_LDST and op not in CACHE:  # forms of CACHE keep their lowering
            self.global_ldst(args)
        elif op in ATOM_ORDER:
            self.atom_order(args)
        elif op in LOCAL_LDST:
            self.local_ldst(args)
        elif op in ATOM_SCALAR:
            self.atom_scalar(args)
        elif op in MEM_ORDER:
            is_load, vk, raw, shared, order = MEM_ORDER[op]
            require(len(args) == 2, 'expected two operands for memory-ordered ld/st')
            addr_tok = args[1] if is_load else args[0]
            require(addr_tok.startswith('[') and addr_tok.endswith(']'), 'expected bracketed address')
            inner = addr_tok[1:-1].strip()
            ak = self.regs[inner].kind if inner in self.regs else ''
            require(ak in (('r', 'l') if shared else ('l',)), 'invalid address register kind')
            addr_expr = self.read(inner, ak)
            ns = '::emu::ptx::memorder::'
            if is_load:
                self.write(args[0], vk, f'{ns}load<{TYPES[vk]}, {raw}, {str(shared).lower()}, {order}>({addr_expr})')
            else:
                self.code.append(f'{ns}store<{TYPES[vk]}, {raw}, {str(shared).lower()}, {order}>({addr_expr}, {self.read(args[1], vk)});')
        elif op in SHARED_LDST:
            self.shared_ldst(args)
        elif op in CARRY_OPS:
            kinds, fn, reads_cc, writes_cc = CARRY_OPS[op]
            require(len(args) == len(kinds), 'wrong carry-chain operand count')
            require(not reads_cc or self.has_cc, 'carry-flag consumer without prior .cc producer in same asm')
            cc = self.prefix + 'cc'
            if not self.cc_declared:
                self.code.append(f'::uint32_t {cc} = 0u;')
                self.cc_declared = True
            # A 32-bit source can be an immediate, as in libcu++'s `addc.u32 %1, 0, 0;`.
            src = ', '.join(self.word(x) if k == 'r' else self.read(x, k) for x, k in zip(args[1:], kinds[1:]))
            self.write(args[0], kinds[0], f'{fn}({src}, {cc})')
            if writes_cc:
                self.has_cc = True
        elif op in LOP3:
            self.truth(args)
        elif op in FLOAT_ADDS:
            self.add_components(args)
        elif op in ATOM128:
            self.atomic(args)
        elif op in GENERIC_DISPLACED_OPS and any(arg.startswith('[') and '+' in arg for arg in args):
            self.displaced_generic(args)
        elif op in GENERIC_LDST:  # after displaced forms, before GENERIC: generic addresses of every space that a GB10 reads
            self.generic_ldst(args)
        elif op in ATOM_F64:
            self.atom_f64(args)
        elif op in ATOM_GENERIC and op not in GENERIC:  # forms of GENERIC keep their lowering
            self.atom_generic(args)
        elif op in GENERIC:
            self.generic(args)
        elif op in ('mov.u32', 'mov.b32') and len(args) == 2 and args[1] in GB10_SMEM_SPECIAL:
            self.code.append('::emu::running_lane();')
            self.write(args[0], 'r', GB10_SMEM_SPECIAL[args[1]])
        elif op in MOVES:
            self.move(args)
        elif op in SELECT:
            self.select(args)
        elif op in INTEGER_TESTS:
            self.integer_test(args)
        elif op in INTEGER_LANES:
            self.integer_lane(args)
        elif op in CACHE or op in ENTRY_PARAM_LD:
            self.cache(args)
        elif op in CONST_LD:
            self.const_ld(args)
        elif op in MB_OPS and self.has_private_barrier(args):
            self.private_barrier(args)
        elif op in MB_ARRIVE and MB_ARRIVE[op][1]:
            self.counted_state(args)
        elif self.tensor(args) or self.wmma(args) or self.bulk(args) or self.texture(args) or self.surface(args):
            pass
        elif op in MMA:
            self.mma(args)
        elif (op, len(args)) in EXTREMA:
            kind, frac, ftz, nan, magnitude = EXTREMA[op, len(args)]
            flags = ', '.join(str(v).lower() for v in (op.startswith('max.'), ftz, nan, magnitude))
            src = ', '.join(self.read(x, kind) for x in args[1:])
            fn = f'::emu::ptx::extremum<{frac}, {len(args) - 1}, {flags}>'
            self.write(args[0], kind, f'{fn}({src})')
        elif op in MATRIX:
            require(len(args) == 2, 'expected destination and address')
            n = MATRIX[op]
            ptr = self.address(args[1], 'r')
            self.result(args[0], 'r', n, f'::emu::ptx::matrix_load<{n}>({ptr})')
        elif op in ADDRESS:
            operation, space, kinds, generic = ADDRESS[op]
            require(len(args) == len(kinds), 'wrong state-space operand count')
            src = ', '.join(self.read(x, k) for x, k in zip(args[1:], kinds[1:]))
            ns = '::emu::ptx::'
            fn = f'{ns}address<{ns}Query::{operation}, {ns}Space::{space}, {str(generic).lower()}>'
            msg = f'{op}: invalid, unbound or unavailable address space or rank'
            self.write(args[0], kinds[0], f'{fn}("{msg}", {src})')
        elif op in POLICIES:
            self.createpolicy(op, args)
        elif op in LOADS or op in COPIES:
            if '.L2::cache_hint' in op:
                require(args, 'expected a cache policy')
                self.code.append(f'::emu::ptx::policy({self.read(args.pop(), "l")});')
            if op in LOADS:
                require(len(args) == 2, 'expected destination and address')
                kind, n = LOADS[op]
                weights = 'true' if '.nc.' in op else 'false'
                ptr = self.global_nc_address(args[1]) if weights else self.address(args[1], 'l')
                self.result(args[0], kind, n, f'::emu::ptx::load<{TYPES[kind]}, {n}, {weights}>({ptr})')
            else:
                size = self.regs.get(args[2]) if len(args) in (3, 4) else None
                if size and size.kind == 'n':  # a constant of the program
                    args[2] = self.read(args[2], 'n')
                    self.code.append(f'static_assert({" || ".join(f"{args[2]} == {n}" for n in COPIES[op])}, "{op}: a size it does not have");')
                else:
                    require(len(args) in (3, 4) and args[2] in COPIES[op], 'unsupported copy size or arity')
                dst, src = self.shared_place(args[0]), self.spot(args[1], '')
                count = ', ' + self.extent(args[3], args[2]) if len(args) == 4 else ''
                if dst in self.shared_inputs:
                    dst = f'::emu::ptx::SharedInput{{{dst}, {dst}_full}}'
                self.code.append(f'::emu::ptx::copy<{args[2]}>({dst}, {src}{count});')
        elif op in WARP:
            self.warp(args)
        elif op in BARRIER:
            self.barrier(args)
        elif op == 'cp.async.wait_all':
            require(not args, 'unexpected operands')
            self.code.append('::emu::ptx::commit(); ::emu::ptx::wait<0>();')
        elif op == 'cp.async.wait_group':
            require(len(args) == 1, 'expected an immediate')
            n = args[0] if re.fullmatch('[0-9]{1,9}', args[0]) else self.read(args[0], 'n')
            self.code.append(f'::emu::ptx::wait<{n}>();')
        elif op == 'cp.async.commit_group':
            require(not args, 'unexpected operands')
            self.code.append('::emu::ptx::commit();')
        elif op in PREFETCH:
            require(len(args) == 1, 'expected address')
            self.code.append(f'::emu::ptx::prefetch({self.address(args[0], "l")});')
        elif op in ('griddepcontrol.wait', 'griddepcontrol.launch_dependents'):
            require(not args, 'unexpected operands')
            self.code.append('::emu::ptx::grid_dependency();')
        else:
            raise Refuse('unsupported opcode')

    def guarded(self, guard, rest):
        """@p and @!p before an instruction of one lane: it runs or it does not, and what it would write keeps its value."""
        fields = rest.split(None, 1)
        self.op = SPELLINGS.get(fields[0], fields[0])
        truth = self.read(guard[2], 'p')
        require(self.op in SCALAR or self.op in WIDE_HALF_WIDEN or self.op in BIT_OPS or self.op.startswith('mov.'), 'a predicate before this instruction is not supported')
        self.opcodes.append(self.op)
        before = {name: (reg.readable, reg.written) for name, reg in self.regs.items()}
        self.code.append(f'if ({guard[1]}{truth}) {{')
        self.instruction(operands(fields[1].strip() if len(fields) > 1 else ''))
        self.code.append('}')
        for name, reg in self.regs.items():
            reg.readable, reg.written = before[name]

    def wide_double_to_half(self, args):
        dest = self.regs.get(args[0]) if len(args) == 2 else None
        if not dest or dest.kind not in ('r', 'l'):
            return False
        source = self.read(args[1], 'd')
        self.write(args[0], dest.kind, f'{WIDE_DOUBLE_TO_HALF[self.op]}({source})')
        return True

    def compile(self):
        text = re.sub(r'/\*.*?\*/|//[^\n]*', ' ', self.asm.template, flags=re.S).strip()
        if not text:  # it only keeps the compiler from looking through its operands
            require(all(self.regs['%' + str(i)].readable for i, _ in enumerate(self.asm.operands)), 'an output that nothing writes')
            return ' '.join(['do {', *self.code, *(f'::emu::ptx::output({name}_out, {name});' for name in self.outputs), '} while (false)'])
        scoped = text.startswith('{') and text.endswith('}')
        if scoped:
            text = text[1:-1].strip()
        require(text.endswith(';'), 'expected a semicolon')
        for line in text[:-1].split(';'):
            fields = line.split(None, 1)
            require(fields, 'empty instruction')
            guard = re.fullmatch(r'@(!?)([a-zA-Z_%][\w%]*)', fields[0])
            if guard and len(fields) == 2:
                self.guarded(guard, fields[1])
                continue
            self.op = SPELLINGS.get(fields[0], fields[0])
            args = fields[1].strip() if len(fields) > 1 else ''
            if self.op.startswith('@') or self.op.endswith(':'):
                self.op = line.strip()
                raise Refuse('predicates and labels are not supported')
            if self.op == '.reg':
                require(scoped and not self.opcodes, 'expected local register declarations at block start')
                self.declare(args)
            else:
                self.opcodes.append(self.op)
                operands_list = operands(args)
                if self.op not in WIDE_DOUBLE_TO_HALF or not self.wide_double_to_half(operands_list):
                    self.instruction(operands_list)
        require(self.opcodes, 'asm without instructions')
        # An escaped name may mask a special register. Only an initialized
        # local may do so, even in a template that also writes other outputs.
        for name, reg in self.regs.items():
            if name.startswith('%%') and not reg.written:
                self.op = '.reg'
                raise Refuse(f'uninitialized escaped register {name}')
        for i, name in enumerate(self.outputs):
            require(self.regs['%' + str(i)].written, f'output %{i} never written')
            if self.asm.volatile:
                self.code.append(f'::emu::ptx::consume({name});')
            self.code.append(f'::emu::ptx::output({name}_out, {name});')
        fence = '::emu::ptx::clobber();' if self.asm.memory else ''
        return 'do { ' + fence + ' '.join(self.code) + fence + ' } while (false)'


def translate(source, strict=False, *, fmad_off=False):
    """Return GNU C++ preprocessed source and counts of lowered or refused opcodes."""
    # Search lexically: a raw string can contain the marker on its own line.
    # Before the marker only the statements of <cuda/ptx> are of PTX, and the others belong to the host.
    tokens = TOKEN.finditer(source)
    out, started = [], False
    report = {key: collections.Counter() for key in ('lowered', 'refused')}
    pos = 0
    for token in tokens:
        if token[0] == START:
            require(not started, 'duplicate ptx_traps.h translation marker')
            started = True
            out.append(source[pos:token.start()])
            pos = token.end()
            continue
        require(not started or token[0] not in ASM, 'unmarked asm after ptx_traps.h')
        if token[0] != MARKER:
            continue
        out.append(source[pos:token.start()])
        statement = Asm(source, tokens)
        try:
            pos = statement.parse_operands()
        except Refuse as error:
            raise Refuse(f'{statement.template}: {error}') from error
        if not statement.operands and re.fullmatch(r'\.globl \w+', statement.template):
            out.append('__asm__(' + json.dumps(statement.template) + ')')  # not PTX: libstdc++'s <iostream> links its start with this
            continue
        program = Program(statement, fmad_off=fmad_off)
        try:
            code = program.compile()
        except Refuse as error:
            message = f'unsupported PTX {program.op}: {error}'
            if strict:
                raise Refuse(message) from error
            report['refused'][program.op] += 1
            code = '::emu::stop(' + json.dumps(message) + ')'
        else:
            report['lowered'].update(program.opcodes)
        out.append(code)
        if statement.markers:
            # The statement held line markers. Restate where the rest of its last line is, without the include flags 1 and 2.
            last = statement.markers[-1]
            line, name, flags = LINE_MARKER.fullmatch(last[0]).groups()
            keep = ''.join(' ' + f for f in flags.split() if f in ('3', '4'))
            out.append(f'\n# {int(line) + source.count(chr(10), last.end() + 1, pos)} {name}{keep}\n')
        else:
            out.append('\n' * max(0, source.count('\n', token.start(), pos) - code.count('\n')))
    require(started or out, 'expected ptx_traps.h translation marker (use -E -DCUDA_EMULATOR_TRANSLATE_PTX)')
    out.append(source[pos:])
    return ''.join(out), report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=pathlib.Path, help='marked g++ -E output, with or without -P')
    parser.add_argument('-o', '--output', type=pathlib.Path, required=True, help='translated .ii file')
    parser.add_argument('--strict', action='store_true', help='fail translation instead of trapping an unsupported opcode at use')
    parser.add_argument('--fmad-off', action='store_true',
                        help='declare CUDA --fmad=false: lower default-rounding add, sub and mul')
    parser.add_argument('--report', type=pathlib.Path, help='write JSON instruction counts')
    args = parser.parse_args()
    try:
        paths = [args.input, args.output] + ([args.report] if args.report else [])
        require(len({p.resolve() for p in paths}) == len(paths), 'use separate input, output and report files')
        result, report = translate(args.input.read_text(), args.strict, fmad_off=args.fmad_off)
        args.output.write_text(result)
        if args.report:
            args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    except (OSError, Refuse) as error:
        parser.exit(1, f'{args.input}: {error}\n')


if __name__ == '__main__':
    main()
