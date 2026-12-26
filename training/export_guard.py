"""Merge an MLX Guard adapter into Qwen3-4B and write ordinary Hugging Face weights: export_guard.py ADAPTER.safetensors OUTDIR"""
import json, shutil, sys
from pathlib import Path
import mlx.core as mx
BASE = next(p.parent for p in (Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots").glob("*/model.safetensors.index.json"))


def main(adapter, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); A = mx.load(adapter); names = {k[:-7] for k in A if k.endswith(".lora_a")}; idx = json.loads((BASE / "model.safetensors.index.json").read_text()); done = set()
    for f in sorted(set(idx["weight_map"].values())):
        W = mx.load(str(BASE / f))
        for k in list(W):
            n = k.removesuffix(".weight")
            if n in names: W[k] = (W[k].astype(mx.float32) + (A[n + ".lora_a"] @ A[n + ".lora_b"]).T).astype(mx.bfloat16); mx.eval(W[k]); done.add(n)
        mx.save_safetensors(str(out / f), W, metadata={"format": "pt"}); del W
    assert done == names, names - done
    for p in BASE.iterdir():
        if p.suffix in (".json", ".txt") or p.name == "LICENSE": shutil.copy(p, out / p.name)
    shutil.copy("ollama/chat_template.jinja", out / "chat_template.jinja"); print("merged", len(done), "layers into", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
