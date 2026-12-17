#!/usr/bin/env python3
"""tools/qwen4/mtp_from_gguf.py - Strata's MTP runtime folder (dense.bin, dense.txt, experts.bin) from llama.cpp's
Qwen4 MTP sidecar GGUF (`convert_hf_to_gguf.py --mtp`, one block blk.<n_layer> with nextn.* tensors).

    python3 tools/qwen4/mtp_from_gguf.py MTP.gguf OUT_DIR [--draft-vocab FILE]

The output is what tools/mtp_rt.py writes from Strata's own MTP GGUF, for the geometry the engine is compiled for
(include/strata/kernels/cpu/expert.hpp H/FF/NE): the same names, kinds, 256-byte alignment and expert blob layout.
Differences from that path, all checked against llama.cpp src/models/qwen4exp.cpp (graph_mtp):
  * llama.cpp's converter already folds the Gemma-style RMSNorm gammas to (1 + w), so the F32 norms are copied as
    they are (mtp_rt adds the 1 to the raw checkpoint's values).
  * eh_proj [2*n_embd -> n_embd] reads concat(enorm(e), hnorm(h)): its first n_embd inputs are fc_embedding, the
    rest fc_hidden (a per-row byte split of the Q8_0 blocks).
  * hc_*_down_inject is [down rows | inject rows]; the router and shared-expert gate are F32 holding BF16 values.
  * the routed experts arrive as Q8_0 and are re-quantized to Q2_0 with tools/mtp_pack.py's error-minimizing scale.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "terminal" / "tools"))
import unfuse_gguf as U  # noqa: E402
from mtp_pack import q2_0  # noqa: E402


def q8_rows_dequant(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    b = raw.reshape(rows * cols // 32, 34)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    return (b[:, 2:].view(np.int8).astype(np.float32) * d).reshape(rows, cols)


def bf16_of_f32(a: np.ndarray, name: str) -> np.ndarray:
    u = a.astype('<f4').view(np.uint32)
    if np.count_nonzero(u & 0xFFFF):        # not exactly BF16: round to nearest even
        print(f"  note: {name} is not exactly BF16, rounded")
        u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype('<u2')


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--draft-vocab", help="a draft_vocab.bin to copy beside (same tokenizer)")
    a = ap.parse_args()
    _, meta, _, tensors, ds, _ = U.read_header(a.gguf)
    arch = meta["general.architecture"]
    n_layer = int(meta[f"{arch}.block_count"]) - 1
    H = int(meta[f"{arch}.embedding_length"]); FF = int(meta[f"{arch}.expert_feed_forward_length"])
    NE = int(meta[f"{arch}.expert_count"]); HC = int(meta[f"{arch}.hyper_connection.count"])
    LR = int(meta[f"{arch}.hyper_connection.low_rank"])
    pre = f"blk.{n_layer}."
    T = {t["name"]: t for t in tensors}
    f = open(a.gguf, "rb")

    def raw(name):
        t = T[pre + name]
        n, _ = U.nbytes(t)
        f.seek(ds + t["offset"])
        return np.frombuffer(f.read(n), dtype=np.uint8), t

    def f32(name):
        r, t = raw(name)
        assert t["type"] == 0, (name, t["type"])
        return r.view('<f4')

    dense = []      # (strata name, kind, rows, cols, bytes)

    def put_f32(src, dst):
        a32 = f32(src)
        dense.append((dst, "f32", 1, a32.size, a32.tobytes()))

    def put_bf16(dst, u16_rows):
        dense.append((dst, "bf16", u16_rows.shape[0], u16_rows.shape[1], u16_rows.tobytes()))

    def put_q8(dst, src_bytes, rows, cols):
        assert len(src_bytes) == rows * cols // 32 * 34, dst
        dense.append((dst, "q8_0", rows, cols, bytes(src_bytes)))

    # ---- norms (already 1 + w)
    put_f32("nextn.enorm.weight", "pre_fc_norm_embedding.weight")
    put_f32("nextn.hnorm.weight", "pre_fc_norm_hidden.weight")
    put_f32("nextn.hc_head_norm.weight", "hyper_connection_mixer.hc_norm.weight")
    put_f32("hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight")
    put_f32("hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight")
    put_f32("attn_q_norm.weight", "self_attn.q_norm.weight")
    put_f32("attn_k_norm.weight", "self_attn.k_norm.weight")
    put_f32("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight")
    put_f32("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight")

    # ---- hyper-connections (BF16, [out rows][in cols] as ggml stores them)
    def bf16_2d(name):
        r, t = raw(name)
        assert t["type"] == 30, (name, t["type"])
        return r.view('<u2').reshape(t["dims"][1], t["dims"][0])
    put_bf16("hyper_connection_mixer.input_mix_weight_down.weight", bf16_2d("nextn.hc_head_down.weight"))
    put_bf16("hyper_connection_mixer.input_mix_weight_up.weight", bf16_2d("nextn.hc_head_up.weight"))
    for llama, strata in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        di = bf16_2d(f"{llama}_down_inject.weight")
        assert di.shape == (LR + HC, HC * H), di.shape
        put_bf16(f"{strata}.input_mix_weight_down.weight", np.ascontiguousarray(di[:LR]))
        put_bf16(f"{strata}.block_inject_weight.weight", np.ascontiguousarray(di[LR:]))
        put_bf16(f"{strata}.input_mix_weight_up.weight", bf16_2d(f"{llama}_up.weight"))

    # ---- router and shared-expert gate (F32 holding BF16)
    put_bf16("mlp.gate.weight", bf16_of_f32(f32("ffn_gate_inp.weight"), "router").reshape(NE, H))
    put_bf16("mlp.shared_expert_gate.weight", bf16_of_f32(f32("ffn_gate_inp_shexp.weight"), "shexp gate").reshape(1, H))

    # ---- Q8_0 projections
    r, t = raw("nextn.eh_proj.weight")
    assert t["type"] == 8 and t["dims"] == [2 * H, H], t
    rows = r.reshape(H, 2 * H // 32, 34)
    put_q8("fc_embedding.weight", np.ascontiguousarray(rows[:, : H // 32]).tobytes(), H, H)
    put_q8("fc_hidden.weight", np.ascontiguousarray(rows[:, H // 32:]).tobytes(), H, H)
    for llama, strata in (("attn_q", "self_attn.q_proj"), ("attn_k", "self_attn.k_proj"), ("attn_v", "self_attn.v_proj"),
                          ("attn_output", "self_attn.o_proj"), ("ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
                          ("ffn_up_shexp", "mlp.shared_expert.up_proj"), ("ffn_down_shexp", "mlp.shared_expert.down_proj")):
        r, t = raw(llama + ".weight")
        assert t["type"] == 8, (llama, t["type"])
        put_q8(strata + ".weight", r.tobytes(), t["dims"][1], t["dims"][0])
    # the indexer's q and k (BF16 here) as one Q8_0 [q rows | k rows] like mtp_rt's index_qk_proj (the drafter's dense
    # attention does not read it; written so the folder holds what mtp_rt's does)
    qk = np.concatenate([bf16_2d("indexer.q_proj.weight"), bf16_2d("indexer.k_proj.weight")])
    qkf = (qk.astype(np.uint32) << 16).view(np.float32)
    from mtp_pack import q8_0 as q8_ref
    put_q8("self_attn.indexer.index_qk_proj.weight", q8_ref(qkf).tobytes(), qk.shape[0], qk.shape[1])

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines, off = [], 0
    with open(out / "dense.bin", "wb") as fo:
        for name, kind, r_, c_, data in dense:
            pad = (-off) % 256
            fo.write(b"\0" * pad)
            off += pad
            fo.write(data)
            lines.append(f"{name} {kind} {r_} {c_} {off} {len(data)}")
            off += len(data)
    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- routed experts: Q8_0 -> Q2_0, the engine's blob layout (mtp_rt.blob_of with this geometry)
    def exps(name):
        r, t = raw(name)
        assert t["type"] == 8 and t["dims"][2] == NE, (name, t)
        return r.reshape(NE, -1), t["dims"]
    g, gd = exps("ffn_gate_exps.weight"); u, _ = exps("ffn_up_exps.weight"); d, dd = exps("ffn_down_exps.weight")
    assert gd[:2] == [H, FF] and dd[:2] == [FF, H], (gd, dd)
    blob = 3 * (H * FF * 18 // 64)
    err = []
    with open(out / "experts.bin", "wb") as fo:
        for e in range(NE):
            gw = q8_rows_dequant(g[e], FF, H); uw = q8_rows_dequant(u[e], FF, H); dw = q8_rows_dequant(d[e], H, FF)
            gu = q2_0(np.concatenate([gw, uw])).reshape(2 * FF, H // 64, 18)
            dn = q2_0(dw).reshape(H, FF // 64, 18)
            inter = np.empty_like(gu)
            inter[0::2] = gu[:FF]
            inter[1::2] = gu[FF:]
            b = inter[:, :, 2:].tobytes() + dn[:, :, 2:].tobytes() + inter[:, :, :2].tobytes() + dn[:, :, :2].tobytes()
            assert len(b) == blob, (len(b), blob)
            fo.write(b)
            if e % 64 == 0:   # a reconstruction check on one projection
                cq = dn.reshape(-1, 18)
                sc = cq[:, :2].copy().view(np.float16).astype(np.float32)
                codes = np.stack([(cq[:, 2:] >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
                rec = ((codes - 1.0) * sc).reshape(H, FF)
                err.append(float(np.linalg.norm(rec - dw) / np.linalg.norm(dw)))
    if a.draft_vocab:
        shutil.copy(a.draft_vocab, out / "draft_vocab.bin")
    print(f"dense.bin {off} B ({len(lines)} tensors), experts.bin {NE * blob} B ({NE} x {blob}); "
          f"Q2_0 relative error of sampled down projections {np.mean(err):.3f} -> {out}")
    for l in lines:
        print("  " + l)
    return 0


if __name__ == "__main__":
    sys.exit(main())
