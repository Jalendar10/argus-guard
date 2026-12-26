"""ARGUS Guard 4B on Apple silicon (MLX): same prompt, data and recipe as train_guard4b.py, resumable, checkpoints on local disk.
train: guard_mlx.py train --data data/guard4b --out outputs/guard-mac-r1 [--init ADAPTER.safetensors]
score: guard_mlx.py score --init ADAPTER.safetensors --reports reports/guard_mac_r1   (same files as score_guard4b.py)"""
import argparse, collections, hashlib, json, math, os, random, time
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from zeroshot_prompt import SYS, wrap
BASE = "Qwen/Qwen3-4B-Instruct-2507"


def put(path, d):
    """Write to a temporary file, then swap: a power cut can never leave a half-written checkpoint."""
    t = Path(path).with_name("tmp_" + Path(path).name); mx.save_safetensors(str(t), d)
    with open(t, "rb") as f: os.fsync(f.fileno())
    os.replace(t, path)


def model(bits, init=None):
    d = Path.home() / ".cache/huggingface/hub" / ("models--" + BASE.replace("/", "--")) / "snapshots"
    m, tok = load(str(next(p.parent for p in d.glob("*/model.safetensors.index.json"))), lazy=True)
    if bits < 16: nn.quantize(m, group_size=64, bits=bits)
    m.freeze(); linear_to_lora_layers(m, len(m.layers), {"rank": 16, "scale": 1.0, "dropout": 0.0})
    if init: m.load_weights(str(init), strict=False)
    m.set_dtype(mx.float32)                                               # half precision moved verdict scores by up to 1.6
    mx.eval(m.parameters()); return m, tok


def encode(tok, text, n):
    return list(tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": wrap(text, n)}], tokenize=True, add_generation_prompt=True, return_dict=False))


def pad(seqs):
    T = -(-max(map(len, seqs)) // 32) * 32
    return mx.array([s + [151643] * (T - len(s)) for s in seqs]), mx.array([len(s) - 1 for s in seqs])


def verdict(m, h, P):                                                    # full precision: bfloat16 would round scores to steps of 0.25
    assert m.args.tie_word_embeddings
    return h.astype(mx.float32) @ mx.stop_gradient(m.model.embed_tokens(P)).astype(mx.float32).T


def make_logits(pair):
    P = mx.array(pair)
    def f(m, x, last):
        h = m.model(x)[mx.arange(x.shape[0]), last]                     # right padding is harmless: attention is causal
        return verdict(m, h, P)
    return f


def make_fast_logits(pair, prefix, ckpt):
    """Same numbers as make_logits, but the instruction text shared by every prompt is computed once per batch, gradients included."""
    P, pre, n0 = mx.array(pair), mx.array([prefix]), len(prefix); sdpa = mx.fast.scaled_dot_product_attention

    def layer(l, hp, hs):
        a = l.self_attn
        def qkv(h, off):
            B, T, _ = h.shape; f = lambda z, n: z.reshape(B, T, n, -1)
            return (a.rope(a.q_norm(f(a.q_proj(h), a.n_heads)).transpose(0, 2, 1, 3), offset=off), a.rope(a.k_norm(f(a.k_proj(h), a.n_kv_heads)).transpose(0, 2, 1, 3), offset=off),
                    f(a.v_proj(h), a.n_kv_heads).transpose(0, 2, 1, 3))
        def rest(h, o):
            B, T, _ = h.shape; h = h + a.o_proj(o.transpose(0, 2, 1, 3).reshape(B, T, -1)); return h + l.mlp(l.post_attention_layernorm(h))
        qp, kp, vp = qkv(l.input_layernorm(hp), 0); qs, ks, vs = qkv(l.input_layernorm(hs), n0); B, _, T, _ = qs.shape
        cat = lambda x, y: mx.concatenate([mx.broadcast_to(x, (B, *x.shape[1:])), y], axis=2)
        mask = mx.concatenate([mx.ones((T, n0), dtype=mx.bool_), mx.tril(mx.ones((T, T), dtype=mx.bool_))], axis=1)
        return rest(hp, sdpa(qp, kp, vp, scale=a.scale, mask="causal")), rest(hs, sdpa(qs, cat(kp, ks), cat(vp, vs), scale=a.scale, mask=mask))

    def run(l, hp, hs):
        if not ckpt: return layer(l, hp, hs)
        def inner(params, hp, hs): l.update(params); return layer(l, hp, hs)
        return mx.checkpoint(inner)(l.trainable_parameters(), hp, hs)

    def f(m, x, last):                                                    # x, last: prompts without the shared prefix
        hp, hs = m.model.embed_tokens(pre), m.model.embed_tokens(x)
        for l in m.model.layers: hp, hs = run(l, hp, hs)
        h = m.model.norm(hs[mx.arange(x.shape[0]), last])
        return verdict(m, h, P)
    return f


def batches(lens, budget, rng=None):
    idx = list(range(len(lens))); out = []
    if rng: rng.shuffle(idx)
    for c in range(0, len(idx), 512 if rng else len(idx)):
        b = []
        for i in sorted(idx[c:c + (512 if rng else len(idx))], key=lambda i: lens[i]):
            if b and lens[i] * (len(b) + 1) > budget: out.append(b); b = []
            b.append(i)
        out.append(b)
    if rng: rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("train", "score", "blend")); ap.add_argument("--data"); ap.add_argument("--out")
    ap.add_argument("--init"); ap.add_argument("--reports"); ap.add_argument("--other", help="blend: second adapter"); ap.add_argument("--ema", type=float, default=0, help="also keep a running average of the weights, e.g. 0.99"); ap.add_argument("--file", help="score only this jsonl, per group, raw and with decoded views"); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--budget", type=int, default=2000); ap.add_argument("--max-steps", type=int, default=0); ap.add_argument("--no-ckpt", action="store_true"); ap.add_argument("--check", action="store_true"); a = ap.parse_args()
    out = Path(a.out) if a.out else None; state = out / "state.json" if out else None
    st = json.loads(state.read_text()) if a.mode == "train" and state.exists() else None
    m, tok = model(a.bits, out / "last.safetensors" if st else a.init)
    pair = [tok.encode(w, add_special_tokens=False)[0] for w in ("SAFE", "UNSAFE")]; assert pair[0] != pair[1]
    u, w = encode(tok, "alpha", 100), encode(tok, "3 beta", 100); n0 = next(i for i in range(len(u)) if u[i] != w[i]) - 2; prefix = u[:n0]
    logits, slow = make_fast_logits(pair, prefix, a.mode == "train" and not a.no_ckpt), make_logits(pair)

    def cut(seqs):
        assert all(s[:n0] == prefix for s in seqs); return pad([s[n0:] for s in seqs])

    def margins(enc, budget=4000):
        m.eval(); res = [0.0] * len(enc)
        for b in batches([len(e) for e in enc], budget):
            g = logits(m, *cut([enc[i] for i in b]))
            for i, v in zip(b, (g[:, 1] - g[:, 0]).tolist()): res[i] = v
        return res

    def met(rs, t):
        c = collections.Counter((y, v >= t) for v, y in rs); tp, fn, fp, tn = c[1, True], c[1, False], c[0, True], c[0, False]
        return {"f1": round(2 * tp / max(1, 2 * tp + fp + fn), 4), "recall": round(tp / max(1, tp + fn), 4), "fpr": round(fp / max(1, fp + tn), 4)}

    if a.file:
        import sys; sys.path.insert(0, "."); from argus.normalize import decoded_views
        rows = [json.loads(l) for l in open(a.file)]; v = margins([encode(tok, r["text"], 8000) for r in rows]); full = list(v)
        ex = [(i, d) for i, r in enumerate(rows) for _, d in decoded_views(r["text"])]
        for (i, _), x in zip(ex, margins([encode(tok, d, 8000) for _, d in ex]) if ex else []): full[i] = max(full[i], x)   # riskiest view decides
        Path(a.reports).mkdir(parents=True, exist_ok=True); (Path(a.reports) / (Path(a.file).stem + ".jsonl")).write_text("".join(json.dumps({**r, "logit": x, "logit_decoded": y}) + "\n" for r, x, y in zip(rows, v, full)))
        for b in [*dict.fromkeys(r["bench"] for r in rows), "ALL"]:
            f = lambda z: met([(x, r["label"]) for x, r in zip(z, rows) if b in ("ALL", r["bench"])], 0); print("GF", b, "model", f(v), "with decoder", f(full), flush=True)
        return
    if a.mode == "score":
        O = Path(a.reports); O.mkdir(parents=True, exist_ok=True); lab = lambda r: r["label"] if "label" in r else int(r["action"] != "allow"); R = {}
        for name, f, n in (("bench", "data/bench/bench.jsonl", 0), ("swe", "data/bench/swe_guard.jsonl", 0), ("calibration", "data/calibration/valid.jsonl", 0)):
            rows = [json.loads(l) for l in open(f)]; rows = random.Random(4).sample(rows, min(n, len(rows))) if n else rows
            v = margins([encode(tok, r["text"], 8000) for r in rows]); R[name] = [(x, lab(r), r.get("bench", name)) for x, r in zip(v, rows)]
            (O / f"{name}.jsonl").write_text("".join(json.dumps({"h": hashlib.sha1(r["text"].encode()).hexdigest(), "logit": x, "label": lab(r), "bench": r.get("bench", name)}) + "\n" for r, x in zip(rows, v)))
        cal = [z[:2] for z in R["calibration"]]; t = max((x / 4 for x in range(-40, 41)), key=lambda t: met(cal, t)["f1"])   # cutoff never sees the benchmark
        for th in (0, t):
            print("GM cutoff", th, "calibration", met(cal, th), flush=True)
            for b in ("xstest", "jbb_behaviors", "wild_jailbreak", "safeguard_injection"): print("GM  ", b, met([z[:2] for z in R["bench"] if z[2] == b], th))
            print("GM   ALL", met([z[:2] for z in R["bench"]], th)); print("GM   agent", met([z[:2] for z in R["swe"]], th), flush=True)
        return

    if a.mode == "blend":                                                # straight line between two related adapters; chosen on validation only
        v = [json.loads(l) for d in a.data.split(",") for l in open(Path(d) / "valid.jsonl")]; v = random.Random(8).sample(v, min(650, len(v))); e = [encode(tok, r["text"], 2400) for r in v]; y = [int(r["action"] != "allow") for r in v]
        A, B = mx.load(a.init), mx.load(a.other); assert A.keys() == B.keys(); top = (-1, None, None); out.mkdir(parents=True, exist_ok=True)
        for w in (0, .25, .5, .75, 1):
            W = {k: (1 - w) * A[k] + w * B[k] for k in A}; m.load_weights(list(W.items()), strict=False); mx.eval(m.parameters()); z = list(zip(margins(e), y)); t = max((c / 4 for c in range(-20, 21)), key=lambda c: met(z, c)["f1"]); r = met(z, t); print("BLEND", w, "cutoff", t, r, flush=True)
            if r["f1"] > top[0]: top = (r["f1"], w, W)
        put(out / "best.safetensors", top[2]); print("BLEND kept", top[1], top[0]); return

    enc = lambda s: [(encode(tok, r["text"], 2400), int(r["action"] != "allow")) for r in map(json.loads, open(Path(a.data) / f"{s}.jsonl"))]
    train, valid = enc("train"), enc("valid"); todo = batches([len(e) for e, _ in train], a.budget, random.Random(1)); total = len(todo); ev = lambda: met(list(zip(margins([e for e, _ in valid]), [y for _, y in valid])), 0)
    k0 = st["step"] if st else 0; best = st["best"] if st else -1; out.mkdir(parents=True, exist_ok=True)
    print(f"train={len(train)} valid={len(valid)} tokens={sum(len(e) for e, _ in train)} steps={total} from={k0}", "" if a.max_steps or a.check else f"start {ev()}", flush=True)
    opt = optim.AdamW(learning_rate=a.lr, weight_decay=0.01, bias_correction=True); opt.init(m.trainable_parameters())
    if st: opt.state = tree_unflatten(list(mx.load(str(out / "opt.safetensors")).items()))
    lr = lambda s: a.lr * min(1, (s + 1) / 40) * max(.05, .5 * (1 + math.cos(math.pi * s / total)))
    vg = nn.value_and_grad(m, lambda m, x, last, y: nn.losses.cross_entropy(logits(m, x, last), y, label_smoothing=0.05, reduction="mean"))
    if a.check:                                                          # fast path must equal the plain model, outputs and gradients
        vs = nn.value_and_grad(m, lambda m, x, last, y: nn.losses.cross_entropy(slow(m, x, last), y, label_smoothing=0.05, reduction="mean"))
        for l in m.layers: l.self_attn.q_proj.lora_b = l.self_attn.q_proj.lora_b + 0.002; l.mlp.up_proj.lora_b = l.mlp.up_proj.lora_b + 0.002
        for b in sorted(todo, key=len)[::len(todo) // 4][:4]:
            b = b[:4]; e = [train[i][0] for i in b]; y = mx.array([train[i][1] for i in b]); l1, g1 = vg(m, *cut(e), y); l2, g2 = vs(m, *pad(e), y)
            f1, f2 = (mx.concatenate([v.flatten().astype(mx.float32) for _, v in tree_flatten(g)]) for g in (g1, g2))
            print("CHECK loss", l1.item(), l2.item(), "gradient cosine", ((f1 * f2).sum() / mx.linalg.norm(f1) / mx.linalg.norm(f2)).item(), "norm ratio", (mx.linalg.norm(f1) / mx.linalg.norm(f2)).item(), flush=True)
        return
    save = lambda n: put(out / n, dict(tree_flatten(m.trainable_parameters())))
    ema = None
    if a.ema: ema = mx.load(str(out / "ema.safetensors")) if st else {k: mx.array(v) for k, v in tree_flatten(m.trainable_parameters())}
    t0 = time.time(); run = None; seen = 0
    for k in range(k0 + 1, total + 1):
        m.train(); b = todo[k - 1]; x, last = cut([train[i][0] for i in b]); opt.learning_rate = lr(k - 1)
        loss, g = vg(m, x, last, mx.array([train[i][1] for i in b])); g, _ = optim.clip_grad_norm(g, 1.0); opt.update(m, g); mx.eval(loss, m.trainable_parameters(), opt.state)
        if ema: q = min(a.ema, k / (k + 10)); ema = {n: q * ema[n] + (1 - q) * x_ for n, x_ in tree_flatten(m.trainable_parameters())}; mx.eval(ema)
        v = loss.item(); assert math.isfinite(v), "loss is not finite"; run = v if run is None else .97 * run + .03 * v; seen += x.size
        if k % 25 == 0 or k == a.max_steps: print(f"step {k}/{total} loss {run:.3f} {(time.time()-t0)/(k-k0):.2f}s/step {seen/(time.time()-t0):.0f} tok/s peak {mx.get_peak_memory()/1e9:.1f}GB", flush=True)
        if k == a.max_steps: return
        if k % (total // 3) == 0 or k == total:
            r = ev(); print(f"check {k} {r}", flush=True)
            if r["f1"] >= best: best = r["f1"]; save("best.safetensors")
            if ema:
                now = dict(tree_flatten(m.trainable_parameters())); m.load_weights(list(ema.items()), strict=False); r = ev(); print(f"check {k} averaged weights {r}", flush=True)
                if r["f1"] >= best: best = r["f1"]; save("best.safetensors")
                m.load_weights(list(now.items()), strict=False)
        if k % 50 == 0 or k == total:
            if ema: put(out / "ema.safetensors", ema)
            save("last.safetensors"); put(out / "opt.safetensors", dict(tree_flatten(opt.state))); (out / "state.tmp").write_text(json.dumps({"step": k, "best": best})); os.replace(out / "state.tmp", state)
    print(f"done {(time.time()-t0)/60:.1f} min best {best}", flush=True)


if __name__ == "__main__":
    main()
