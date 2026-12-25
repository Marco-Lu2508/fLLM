#!/usr/bin/env python3
"""Independent numpy reference for the Qwen3.8 hyper-connection NextN (MTP) block.

Written from Strata's source (engine/src/core/mtp.cpp stage order and the
terminal/tools/qwen4_direct.py + qwen4_mtp_rt.py tensor mapping), not from the
Rust code it checks. Reads the tiny fixture dump produced by the Rust test
`dump_q4_mtp_fixture_for_reference` (block tensors + one warmup pass + a chain
of three draft steps) and recomputes every logits row.

Stage order per step (Strata `record_front`/`record_rest`, translated):
  streams' = eh_proj( [enorm(emb); hnorm(streams)] per stream, embedding half broadcast )
             = fc_embedding . enorm(emb)  +  fc_hidden . hnorm(streams)   (add_streams_broadcast)
  attn input = hc_read(attn gate): group-RMS over each stream, down -> silu(x/HC) -> up -> sigmoid,
               mixed = mean_n(gate_n * normed_n); inject weights = 2*sigmoid((inject . normed)/HC)
  attention: q/k/v from mixed (dense, no indexer in the block), q/k RMSNorm, RoPE, append
             K/V to the block's own cache, dense causal attention over all cached rows,
             output-gate sigmoid multiply, o_proj
  streams += inject_attn * attn_out   (per stream)
  ffn input = hc_read(ffn gate); MoE: softmax router top-k with renormalised weights,
             per-expert silu(gate)*up -> down, plus the shared expert scaled by
             sigmoid(shared_gate . x)
  streams += inject_ffn * mlp_out
  collapsed = head_mixer(streams); logits = head(collapsed)   (head: final norm inside Linear load)

Usage: q4_mtp_ref.py DUMP.json [--mutate sign|gate]
Prints the max relative error per logits row and the max streams error.
"""
import json, sys
import numpy as np

def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps) * w).astype(np.float32)

def silu(x):
    return x / (1.0 + np.exp(-x))

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def lin(mat, x):
    """mat: [out, in] row-major (GGUF dims [in, out] flattened); x: [..., in]."""
    return (x @ mat.T).astype(np.float32)

class Ref:
    def __init__(self, d, mutate=None):
        self.d = d
        self.mutate = mutate
        t = d["tensors"]; dims = d["dims"]
        L = d["layers"]
        self.p = f"blk.{L}"
        def W(name):
            # Linear::load(rows, cols) validates Tensor.shape == [cols, rows] and forward reads
            # data row-major [rows, cols]: out[i] = dot(x, data[i*cols..]). The GGUF dims here are
            # [cols, rows] with cols fastest, so the [out, in] matrix is flat.reshape([cols, rows]).T
            # read with that layout - equivalently reshape([rows, cols]) in numpy C order.
            dd = dims[name]
            a = np.array(t[name], dtype=np.float32).reshape(dd[::-1]).copy()  # [out, in]
            if mutate == "sign" and "hc_head" in name:
                a = -a
            return a
        self.W = W
        self.emb = W("token_embd.weight")          # [vocab, hidden]
        self.head = W("output.weight")              # [vocab, hidden]
        self.out_norm = np.array(t["output_norm.weight"], dtype=np.float32)
        # eh_proj (Strata: fc_embedding = first N columns, fc_hidden = next N). Rust reads it as
        # Linear(rows=hidden, cols=2*hidden); forward reads data row-major [out, in]. For the
        # transposed storage branch Rust rebuilds data[i + 2h*o] = old[o + h*i], which is exactly
        # reshape([hidden, 2*hidden]).T flattened - i.e. the same [out, in] matrix as W() below.
        _eh_w = W(f"{self.p}.nextn.eh_proj.weight")
        # This fixture stores eh_proj transposed ([hidden, 2*hidden] dims): Rust's transposed
        # branch rebuilds the [hidden, 2*hidden] row-major matrix, which is W().T here.
        self.eh = _eh_w.T.copy() if _eh_w.shape == (2 * d["hidden"], d["hidden"]) else _eh_w
        self.enorm = np.array(t[f"{self.p}.nextn.enorm.weight"], dtype=np.float32)
        self.hnorm = np.array(t[f"{self.p}.nextn.hnorm.weight"], dtype=np.float32)
        self.gates = {}
        for kind, pre in [("attn", f"{self.p}.hc_attn"), ("ffn", f"{self.p}.hc_ffn"), ("head", f"{self.p}.nextn.hc_head")]:
            g = {"norm": np.array(t[f"{pre}_norm.weight"], dtype=np.float32),
                 "down": W(f"{pre}_down.weight"), "up": W(f"{pre}_up.weight")}
            if kind != "head":
                g["inject"] = W(f"{pre}_inject.weight")
            self.gates[kind] = g
        self.q = W(f"{self.p}.attn_q.weight"); self.k = W(f"{self.p}.attn_k.weight"); self.v = W(f"{self.p}.attn_v.weight")
        self.o = W(f"{self.p}.attn_output.weight")
        self.qn = np.array(t[f"{self.p}.attn_q_norm.weight"], dtype=np.float32)
        self.kn = np.array(t[f"{self.p}.attn_k_norm.weight"], dtype=np.float32)
        self.router = W(f"{self.p}.ffn_gate_inp.weight")
        self.sh_gate_w = W(f"{self.p}.ffn_gate_inp_shexp.weight") if f"{self.p}.ffn_gate_inp_shexp.weight" in t else None
        self.sh_gate_mat = W(f"{self.p}.ffn_gate_shexp.weight") if f"{self.p}.ffn_gate_shexp.weight" in t else None
        self.sh_gate = self.sh_gate_mat
        self.sh_up = W(f"{self.p}.ffn_up_shexp.weight"); self.sh_down = W(f"{self.p}.ffn_down_shexp.weight")
        self.experts = d["moe"]["experts"]; self.used = d["moe"]["used"]
        dims_e = dims[f"{self.p}.ffn_gate_exps.weight"]  # [in, expert_ff, experts]
        # Expert tensors are [in, ff, experts] / [ff, hidden, experts] in GGUF dims; Rust slices
        # row blocks per expert (load_rows), so expert e is the C-order chunk e of the flat data
        # reshaped [experts, out, in] for gate/up and [experts, hidden, ff] for down.
        def exps3(name):
            # load_rows reading: flat data chunked per expert, each chunk [rows, cols] C-order
            # with rows = dims[1], cols = dims[0] for gate/up ([in, ff, E] -> [ff, in] per expert).
            dd = dims[name]
            a = np.array(t[name], dtype=np.float32)
            E = dd[2]
            return a.reshape(E, dd[1], dd[0])
        self.exp_gate = exps3(f"{self.p}.ffn_gate_exps.weight")
        self.exp_up = exps3(f"{self.p}.ffn_up_exps.weight")
        # down_exps: flat rows are [hidden, ff] per expert in file order; reshape C-order gives
        # [experts, hidden, ff] directly only if dims are [ff, hidden, experts]... use the
        # load_rows reading: chunk e*hidden*ff .. (e+1)*hidden*ff as [hidden, ff].
        _dd = np.array(t[f"{self.p}.ffn_down_exps.weight"], dtype=np.float32)
        _E = d["moe"]["experts"]; _H = d["hidden"]; _FF = _dd.size // (_E * _H)
        # load_rows chunking: dims [ff, hidden, experts], chunk e is [hidden, ff] C-order.
        self.exp_down = _dd.reshape(_E, _H, _FF)
        self.K = []  # per-position K rows [kv_heads*head_dim]
        self.V = []

    def hc_read(self, streams, g, eps):
        # streams [rows, hc, hidden]
        rows, hc, hidden = streams.shape
        flat = streams.reshape(rows * hc, hidden)
        # group RMS: per-stream norm over hidden, weight slice per stream
        w = g["norm"].reshape(hc, hidden)
        normed = rmsnorm(flat, np.tile(w, (rows, 1)), eps).reshape(rows, hc, hidden)
        # Rust Gate::mix reads the WHOLE normed vector (hc*hidden) through down/up/inject per row:
        # down is [lowrank, hc*hidden], applied to the flattened streams, not per stream.
        flatn = normed.reshape(rows, hc * hidden)
        low = silu(lin(g["down"], flatn) / hc)                       # [rows, lowrank]
        gates = sigmoid(lin(g["up"], low)).reshape(rows, hc, hidden)
        mixed = np.mean(gates * normed, axis=1)                     # [rows, hidden]
        inject = None
        if "inject" in g:
            iv = lin(g["inject"], flatn)                            # [rows, hc]
            inject = (2.0 * sigmoid(iv / hc)).astype(np.float32)
        return mixed.astype(np.float32), inject

    def rope(self, x, pos, heads, hd, dims_rot, neox, base=10000.0):
        # x [rows, heads, hd]; rotate first dims_rot dims, NeoX pairing (i, i+dims/2)
        out = x.copy()
        half = dims_rot // 2
        if half == 0:
            return out
        freqs = 1.0 / (base ** (np.arange(half, dtype=np.float32) * 2.0 / dims_rot))
        ang = np.outer(np.asarray(pos, dtype=np.float32), freqs)  # [rows, half]
        cos = np.cos(ang)[:, None, :]; sin = np.sin(ang)[:, None, :]
        a = x[:, :, :half]; b = x[:, :, half:dims_rot]
        out[:, :, :half] = a * cos - b * sin
        out[:, :, half:dims_rot] = a * sin + b * cos
        return out.astype(np.float32)

    def step(self, ids, streams, lengths):
        d = self.d
        hidden = d["hidden"]; hc = d["hc"]; eps = d["eps"]
        ids = list(ids); rows = len(ids)
        streams = np.array(streams, dtype=np.float32).reshape(rows, hc, hidden)
        emb = rmsnorm(self.emb[np.array(ids)], self.enorm, eps)             # [rows, hidden]
        hn = rmsnorm(streams.reshape(rows, hc * hidden), self.hnorm, eps).reshape(rows, hc, hidden)
        concat = np.concatenate([np.broadcast_to(emb[:, None, :], (rows, hc, hidden)), hn], axis=-1)
        streams = lin(self.eh, concat.reshape(rows * hc, 2 * hidden)).reshape(rows, hc, hidden)
        # attention
        mixed, inj = self.hc_read(streams, self.gates["attn"], eps)
        heads, kv_heads, hd = d["heads"], d["kv_heads"], d["head_dim"]
        qfull = lin(self.q, mixed)
        q_rows = heads * hd
        output_gate = qfull.shape[-1] == 2 * q_rows
        if output_gate:
            # per-head interleaved [plain, gate] when arch starts with qwen35, else halves
            if d["arch"].startswith("qwen35"):
                q = qfull.reshape(rows, heads, 2 * hd)[:, :, :hd].reshape(rows, q_rows)
                gate = qfull.reshape(rows, heads, 2 * hd)[:, :, hd:].reshape(rows, q_rows)
            else:
                q = qfull[:, :q_rows]; gate = qfull[:, q_rows:]
        else:
            q = qfull; gate = None
        k = lin(self.k, mixed); v = lin(self.v, mixed)
        q = q.reshape(rows, heads, hd); k3 = k.reshape(rows, kv_heads, hd); v3 = v.reshape(rows, kv_heads, d["value_dim"])
        q = rmsnorm(q, self.qn, eps); k3 = rmsnorm(k3, self.kn, eps)
        dims_rot = d["rope"]["dims"]; neox = d["rope"]["neox"]
        positions = [int(l) - 1 for l in lengths]
        q = self.rope(q, positions, heads, hd, dims_rot, neox)
        k3 = self.rope(k3, positions, kv_heads, hd, dims_rot, neox)
        for r in range(rows):
            self.K.append(k3[r].reshape(-1).copy()); self.V.append(v3[r].reshape(-1).copy())
        K = np.array(self.K).reshape(-1, kv_heads, hd)   # [T, kv_heads, hd]
        V = np.array(self.V).reshape(-1, kv_heads, d["value_dim"])
        # repeat-kv
        rep = heads // kv_heads
        Ke = np.repeat(K, rep, axis=1) if rep > 1 else K
        Ve = np.repeat(V, rep, axis=1) if rep > 1 else V
        cur = len(self.K)
        attn = np.zeros((rows, heads, d["value_dim"]), dtype=np.float32)
        for r in range(rows):
            upto = cur - rows + r + 1
            scores = np.einsum("hd,thd->ht", q[r], Ke[:upto]) / np.sqrt(hd)  # [heads, upto]
            scores = scores - scores.max(axis=-1, keepdims=True)
            w = np.exp(scores); w /= w.sum(axis=-1, keepdims=True)
            attn[r] = np.einsum("ht,thd->hd", w, Ve[:upto])
        if gate is not None:
            attn = (attn.reshape(rows, q_rows) * sigmoid(gate)).reshape(rows, heads, d["value_dim"])
        branch = lin(self.o, attn.reshape(rows, heads * d["value_dim"]))
        streams = streams + inj[:, :, None] * branch[:, None, :]
        # ffn (MoE + shared)
        mixed, inj = self.hc_read(streams, self.gates["ffn"], eps)
        logits_r = lin(self.router, mixed)  # [rows, experts]
        m = logits_r.max(axis=-1, keepdims=True)
        ex = np.exp(logits_r - m); probs = ex / ex.sum(axis=-1, keepdims=True)
        out = np.zeros((rows, d["hidden"]), dtype=np.float32)
        for r in range(rows):
            order = np.argsort(-probs[r], kind="stable")[:self.used]
            ws = probs[r][order]; ws = ws / ws.sum()
            acc = np.zeros(d["hidden"], dtype=np.float32)
            for e, wgt in zip(order, ws):
                h = silu(mixed[r] @ self.exp_gate[e].T) * (mixed[r] @ self.exp_up[e].T)
                acc += np.float32(wgt) * (h @ self.exp_down[e].T)
            if self.sh_gate is not None:
                scale = float(sigmoid(np.array([float((self.sh_gate_w[0] * mixed[r]).sum())]))[0])
            else:
                scale = 1.0
            hg = mixed[r] @ self.sh_gate_mat.T
            hs = (silu(hg) * (mixed[r] @ self.sh_up.T)) @ self.sh_down.T
            out[r] = acc + np.float32(scale) * hs
        streams = streams + inj[:, :, None] * out[:, None, :]
        if self.mutate == "gate":
            # Wrong head mixer: plain mean of the group-normalised streams, no low-rank gate.
            _flat = streams.reshape(-1, streams.shape[-1])
            _w = self.gates["head"]["norm"].reshape(streams.shape[1], streams.shape[2])
            _normed = rmsnorm(_flat, np.tile(_w, (streams.shape[0], 1)), eps).reshape(streams.shape)
            collapsed = np.mean(_normed, axis=1)
        else:
            collapsed, _ = self.hc_read(streams, self.gates["head"], eps)
        logits = lin(self.head, collapsed)
        return logits[-1], streams.reshape(-1)

def relerr(a, b):
    a = np.array(a, dtype=np.float64); b = np.array(b, dtype=np.float64)
    scale = np.maximum(np.abs(b).max(), 1e-12)
    return float(np.abs(a - b).max() / scale)

def main():
    path = sys.argv[1]
    mutate = sys.argv[2] if len(sys.argv) > 2 else None
    d = json.load(open(path))
    ref = Ref(d, mutate=mutate)
    w = d["warmup"]
    logits, streams = ref.step(w["rows"], w["streams"], [1, 2, 3])
    errs = [("warmup logits", relerr(logits, w["logits"])), ("warmup streams", relerr(streams, w["streams_out"]))]
    cur = np.array(w["streams_out"], dtype=np.float32)
    hidden = d["hidden"]; hc = d["hc"]
    cur = cur[len(cur) - hc * hidden:]
    for i, cs in enumerate(d["chain"][1:]):
        tok = cs["token"]
        logits, streams = ref.step([tok], cur.tolist(), [4 + i])
        errs.append((f"chain{i+1} logits", relerr(logits, cs["logits"])))
        errs.append((f"chain{i+1} streams", relerr(streams, cs["streams"])))
        cur = streams[len(streams) - hc * hidden:]
    worst = 0.0
    for name, e in errs:
        print(f"{name}: max rel err {e:.3e}")
        worst = max(worst, e)
    print(f"WORST {worst:.3e} mutate={mutate}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
