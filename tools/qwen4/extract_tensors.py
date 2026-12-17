#!/usr/bin/env python3
"""tools/qwen4/extract_tensors.py IN.gguf OUT.gguf NAME [NAME ...] - a small GGUF with IN's metadata and only the named
tensors (bytes unchanged), e.g. a requantized output.weight for the engine's --native-head-gguf."""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unfuse_gguf import read_header, nbytes, pack_str  # noqa: E402

src, dst, names = sys.argv[1], sys.argv[2], sys.argv[3:]
n_kv, meta, kv_raw, tensors, d_in, align = read_header(src)
by = {t['name']: t for t in tensors}
outs, off, info = [], 0, bytearray()
for n in names:
    t = by[n]; size, _ = nbytes(t)
    outs.append((t, off, size))
    info += pack_str(n) + struct.pack('<I', len(t['dims'])) + b''.join(struct.pack('<Q', d) for d in t['dims'])
    info += struct.pack('<IQ', t['type'], off)
    off = (off + size + align - 1) // align * align
head = b'GGUF' + struct.pack('<IQQ', 3, len(outs), n_kv) + kv_raw + bytes(info)
data = (len(head) + align - 1) // align * align
with open(src, 'rb') as fi, open(dst + '.part', 'wb') as fo:
    fo.write(head + b'\0' * (data - len(head)))
    for t, o, size in outs:
        fo.seek(data + o); fi.seek(d_in + t['offset']); fo.write(fi.read(size))
os.replace(dst + '.part', dst)
print(f'wrote {dst}: ' + ', '.join(f"{t['name']} type {t['type']} {s / 1e6:.0f} MB" for t, _, s in outs))
