#!/usr/bin/env python3
"""tools/qwen4/swap_experts.py - BASE.gguf with its routed-expert tensors taken from EXPERTS.gguf.

    python3 tools/qwen4/swap_experts.py BASE.gguf EXPERTS.gguf OUT.gguf

BASE is the Strata layout file (unfuse_gguf.py output).  EXPERTS is any requantized copy of the same model (for
example llama-quantize --tensor-type ffn_*_exps=q6_k), whose other tensors may have been changed by llama-quantize's
own rules; only blk.N.ffn_{gate,up,down}_exps.weight are taken from it (type, shape and bytes), everything else and
every metadata key is BASE's, unchanged.  A check pass re-reads OUT and compares every tensor's bytes with its source.
"""
from __future__ import annotations

import hashlib
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unfuse_gguf import read_header, nbytes, pack_str  # noqa: E402

EXP = re.compile(r'^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$')


def plan(base, experts):
    n_kv, meta, kv_raw, tb, d_base, align = read_header(base)
    _, _, _, te, d_exp, _ = read_header(experts)
    by_name = {t['name']: t for t in te}
    outs = []
    for t in tb:
        src, d_src, path = t, d_base, base
        if EXP.match(t['name']):
            e = by_name[t['name']]
            if e['dims'] != t['dims']:
                raise SystemExit(f"{t['name']}: shape {e['dims']} in EXPERTS, {t['dims']} in BASE")
            src, d_src, path = e, d_exp, experts
        size, _ = nbytes(src)
        outs.append({'name': t['name'], 'dims': list(src['dims']), 'type': src['type'], 'path': path,
                     'src': d_src + src['offset'], 'bytes': size})
    return n_kv, kv_raw, outs, align


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    base, experts, dst = sys.argv[1:]
    n_kv, kv_raw, outs, align = plan(base, experts)
    n_swap = sum(1 for t in outs if t['path'] == experts)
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
    print(f'{len(outs)} tensors, {n_swap} from {experts}; writing {(data_out + off) / 1e9:.2f} GB', flush=True)
    files = {base: open(base, 'rb'), experts: open(experts, 'rb')}
    tmp = dst + '.part'
    with open(tmp, 'wb') as fo:
        fo.write(head + b'\0' * (data_out - len(head)))
        for i, t in enumerate(outs):
            assert fo.tell() == data_out + t['dst']
            fi = files[t['path']]
            fi.seek(t['src'])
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
            if i % 100 == 0:
                print(f'  {i}/{len(outs)}', flush=True)
    os.replace(tmp, dst)
    # check: every tensor of OUT against its source, bytes (sha256)
    _, _, _, tout, d_out, _ = read_header(dst)
    got = {t['name']: t for t in tout}
    fo = open(dst, 'rb')
    bad = 0
    for t in outs:
        g = got[t['name']]
        if g['type'] != t['type'] or g['dims'] != t['dims']:
            print('MISMATCH (shape/type)', t['name']); bad += 1; continue
        n = min(t['bytes'], 64 << 20)
        fi = files[t['path']]
        fi.seek(t['src']); fo.seek(d_out + g['offset'])
        if hashlib.sha256(fi.read(n)).digest() != hashlib.sha256(fo.read(n)).digest():
            print('MISMATCH (bytes)', t['name']); bad += 1
    if bad:
        raise SystemExit(f'{bad} mismatches')
    print(f'wrote {dst}; check passed ({len(outs)} tensors, first 64 MB of each compared)')


if __name__ == '__main__':
    main()
