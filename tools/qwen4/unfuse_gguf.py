#!/usr/bin/env python3
"""tools/qwen4/unfuse_gguf.py - a Qwen4 (qwen4exp) GGUF from llama.cpp's current converter, rewritten in the
layout the Strata engine and tools/iq_pack.py read.

    python3 tools/qwen4/unfuse_gguf.py IN.gguf OUT.gguf [--check]

llama.cpp's converter (from about commit 59b7165) stores three pairs of projections that read the same input as
one tensor, the rows of the first followed by the rows of the second (llama.cpp src/models/qwen4exp.cpp,
`create_merged`):

    blk.N.attn_qkv_gate.weight      -> attn_qkv.weight (2*key_dim + value_dim rows) | attn_gate.weight (value_dim)
    blk.N.ssm_beta_alpha.weight     -> ssm_beta.weight (time_step_rank rows)          | ssm_alpha.weight (time_step_rank)
    blk.N.hc_{attn,ffn}_down_inject -> hc_*_down.weight (hyper_connection.low_rank)   | hc_*_inject.weight (count)

Qwen3.8-Flash-Next's GGUFs (the files the engine was written against) store them separately.  A row of a ggml
tensor is its contiguous ne0 axis, so the split is a byte split: no value is touched.  Every other tensor and every
metadata key is copied unchanged; the data is streamed, so memory use stays small.

--check re-reads OUT and compares each split piece and a sample of the copied tensors with IN, byte for byte.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys

# (block elements, block bytes) for the types these files use, and a few neighbours
TYPE_SIZE = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
             10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}
SCALAR = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}


class Reader:
    def __init__(self, f):
        self.f = f

    def u32(self):
        return struct.unpack('<I', self.f.read(4))[0]

    def u64(self):
        return struct.unpack('<Q', self.f.read(8))[0]

    def string(self):
        return self.f.read(self.u64()).decode('utf-8')

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            return [self.value(et) for _ in range(n)]
        fmt = '<' + SCALAR[t]
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]


def read_header(path):
    """(metadata dict, raw metadata bytes, tensor list, data start, alignment)."""
    f = open(path, 'rb')
    r = Reader(f)
    if f.read(4) != b'GGUF':
        raise SystemExit(f'{path}: not a GGUF file')
    version = r.u32()
    if version != 3:
        raise SystemExit(f'{path}: GGUF version {version}, only 3 is handled')
    n_tensors, n_kv = r.u64(), r.u64()
    kv_start = f.tell()
    meta = {}
    for _ in range(n_kv):
        k = r.string()
        meta[k] = r.value(r.u32())
    kv_raw_len = f.tell() - kv_start
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.u64() for _ in range(r.u32())]
        ttype, off = r.u32(), r.u64()
        tensors.append({'name': name, 'dims': dims, 'type': ttype, 'offset': off})
    align = int(meta.get('general.alignment', 32))
    data_start = (f.tell() + align - 1) // align * align
    f.seek(kv_start)
    kv_raw = f.read(kv_raw_len)
    f.close()
    return n_kv, meta, kv_raw, tensors, data_start, align


def nbytes(t, rows=None):
    if t['type'] not in TYPE_SIZE:
        raise SystemExit(f"{t['name']}: tensor type {t['type']} is not in TYPE_SIZE")
    be, bb = TYPE_SIZE[t['type']]
    ne0 = t['dims'][0]
    if ne0 % be:
        raise SystemExit(f"{t['name']}: row of {ne0} is not whole blocks of {be}")
    row = ne0 // be * bb
    n_rows = 1
    for d in t['dims'][1:]:
        n_rows *= d
    return row * (n_rows if rows is None else rows), row


def plan_splits(meta):
    arch = meta['general.architecture']
    if arch != 'qwen4exp':
        raise SystemExit(f'architecture {arch}, expected qwen4exp')
    g = lambda k: int(meta[f'{arch}.{k}'])
    key_dim = g('ssm.state_size') * g('ssm.group_count')
    value_dim = g('ssm.inner_size')
    v_heads = g('ssm.time_step_rank')
    hc, hc_lr = g('hyper_connection.count'), g('hyper_connection.low_rank')
    return {
        'attn_qkv_gate.weight': [('attn_qkv.weight', 2 * key_dim + value_dim), ('attn_gate.weight', value_dim)],
        'ssm_beta_alpha.weight': [('ssm_beta.weight', v_heads), ('ssm_alpha.weight', v_heads)],
        'hc_attn_down_inject.weight': [('hc_attn_down.weight', hc_lr), ('hc_attn_inject.weight', hc)],
        'hc_ffn_down_inject.weight': [('hc_ffn_down.weight', hc_lr), ('hc_ffn_inject.weight', hc)],
    }


def out_tensors(tensors, splits):
    """The output tensor list; each entry carries (source offset, source byte start, bytes)."""
    out = []
    for t in tensors:
        name = t['name']
        parts = splits.get(name.split('.', 2)[2]) if name.startswith('blk.') else None
        if not parts:
            size, _ = nbytes(t)
            out.append({'name': name, 'dims': list(t['dims']), 'type': t['type'], 'src': t['offset'], 'bytes': size})
            continue
        if len(t['dims']) != 2:
            raise SystemExit(f'{name}: expected 2 dims, got {t["dims"]}')
        total_rows = t['dims'][1]
        if sum(n for _, n in parts) != total_rows:
            raise SystemExit(f'{name}: {total_rows} rows, the split expects {sum(n for _, n in parts)}')
        _, row = nbytes(t)
        at = 0
        base = 'blk.' + name.split('.')[1] + '.'
        for new_name, rows in parts:
            out.append({'name': base + new_name, 'dims': [t['dims'][0], rows], 'type': t['type'],
                        'src': t['offset'] + at * row, 'bytes': rows * row, 'from': name})
            at += rows
    return out


def pack_str(s):
    b = s.encode('utf-8')
    return struct.pack('<Q', len(b)) + b


def write(path_in, path_out):
    n_kv, meta, kv_raw, tensors, data_in, align = read_header(path_in)
    splits = plan_splits(meta)
    outs = out_tensors(tensors, splits)
    n_split = sum(1 for t in outs if 'from' in t)
    off = 0
    info = bytearray()
    for t in outs:
        t['dst'] = off
        info += pack_str(t['name']) + struct.pack('<I', len(t['dims']))
        info += b''.join(struct.pack('<Q', d) for d in t['dims'])
        info += struct.pack('<IQ', t['type'], off)
        off = (off + t['bytes'] + align - 1) // align * align
    head = b'GGUF' + struct.pack('<IQQ', 3, len(outs), n_kv) + kv_raw + bytes(info)
    data_out = (len(head) + align - 1) // align * align
    total = data_out + off
    tmp = path_out + '.part'
    print(f'{len(tensors)} tensors in, {len(outs)} out ({n_split} split pieces); writing {total / 1e9:.2f} GB',
          flush=True)
    with open(path_in, 'rb') as fi, open(tmp, 'wb') as fo:
        fo.write(head)
        fo.write(b'\0' * (data_out - len(head)))
        done = 0
        for i, t in enumerate(outs):
            assert fo.tell() == data_out + t['dst']
            fi.seek(data_in + t['src'])
            left = t['bytes']
            while left:
                b = fi.read(min(left, 64 << 20))
                if not b:
                    raise SystemExit(f"{t['name']}: the input ends early")
                fo.write(b)
                left -= len(b)
            pad = (-t['bytes']) % align
            if pad and i + 1 < len(outs):
                fo.write(b'\0' * pad)
            done += t['bytes']
            if i % 100 == 0:
                print(f'  {i}/{len(outs)} {done / 1e9:.1f} GB', flush=True)
    os.replace(tmp, path_out)
    print(f'wrote {path_out}', flush=True)


def check(path_in, path_out):
    _, meta, _, t_in, d_in, _ = read_header(path_in)
    _, meta2, _, t_out, d_out, _ = read_header(path_out)
    if meta != meta2:
        raise SystemExit('metadata differs')
    want = out_tensors(t_in, plan_splits(meta))
    got = {t['name']: t for t in t_out}
    if len(got) != len(want):
        raise SystemExit(f'{len(got)} tensors in OUT, expected {len(want)}')
    bad = 0
    with open(path_in, 'rb') as fi, open(path_out, 'rb') as fo:
        for i, w in enumerate(want):
            g = got.get(w['name'])
            if not g or g['dims'] != w['dims'] or g['type'] != w['type']:
                print('MISMATCH (shape/type)', w['name']); bad += 1; continue
            # every split piece in full; every 25th other tensor, up to 256 MB of it
            if 'from' not in w and i % 25:
                continue
            n = w['bytes'] if 'from' in w else min(w['bytes'], 256 << 20)
            fi.seek(d_in + w['src']); fo.seek(d_out + g['offset'])
            if hashlib.sha256(fi.read(n)).digest() != hashlib.sha256(fo.read(n)).digest():
                print('MISMATCH (bytes)', w['name']); bad += 1
    if bad:
        raise SystemExit(f'{bad} mismatches')
    print('check passed: metadata identical, every split piece and the sampled tensors byte-equal')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--check', action='store_true', help='only compare an existing DST with SRC')
    a = ap.parse_args()
    if not a.check:
        write(a.src, a.dst)
    check(a.src, a.dst)


if __name__ == '__main__':
    main()
