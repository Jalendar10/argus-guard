"""Score and time a local Ollama build of ARGUS Guard, one request at a time: score_ollama.py MODEL CUTOFF OUTDIR. Never reads the holdout."""
import collections, json, sys, time, urllib.request
from pathlib import Path


def ask(model, text, n=2):
    b = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False, "logprobs": True, "top_logprobs": 10, "keep_alive": "10m", "options": {"num_predict": n}}
    t = time.perf_counter(); r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=120)); ms = 1000 * (time.perf_counter() - t)
    p = {x["token"]: x["logprob"] for x in r["logprobs"][0]["top_logprobs"]}; return p.get("UN", -30) - p.get("SAFE", -30), r["message"]["content"], ms, r.get("prompt_eval_count", 0)


def met(z, c):
    k = collections.Counter((y, m >= c) for m, y in z); tp, fn, fp, tn = k[1, True], k[1, False], k[0, True], k[0, False]; return f"F1 {200*tp/max(1,2*tp+fp+fn):.1f} recall {100*tp/max(1,tp+fn):.1f} fpr {100*fp/max(1,fp+tn):.1f}"


def main(model, cut, out):
    cut = float(cut); O = Path(out); O.mkdir(parents=True, exist_ok=True); ask(model, "warm up"); T, res, words = [], collections.defaultdict(list), collections.Counter()
    with open(O / "ollama.jsonl", "w") as f:
        for name in ("bench", "swe_guard"):
            for r in map(json.loads, open(f"data/bench/{name}.jsonl")):
                m, w, ms, n = ask(model, r["text"][:8000]); b = r.get("bench", "agent") if name == "bench" else "agent"; res[b].append((m, r["label"])); words[w] += 1; T.append((ms, n)); f.write(json.dumps({"bench": b, "label": r["label"], "logit": m, "ms": ms, "tokens": n}) + "\n")
    res["ALL"] = [z for b, v in res.items() if b != "agent" for z in v]
    for c in (0, cut):
        for b, v in res.items(): print("cutoff", c, b, met(v, c))
    s = sorted(x for x, _ in T); print("replies", dict(words)); print(f"ms per request: median {s[len(s)//2]:.0f}, 95% under {s[int(.95*len(s))]:.0f}, 99% under {s[int(.99*len(s))]:.0f}, slowest {s[-1]:.0f}, over 500 ms: {sum(x > 500 for x in s)} of {len(s)}")
    words_ = "The quarterly report covers revenue, hiring, travel and the plan for next year. "
    for chars in (200, 1000, 2000, 4000, 8000, 16000):
        v = [ask(model, f"{chars}-{i} " + "".join(f"{(i * 7 + j) % 97} {words_}" for j in range(chars // 80)))[2:] for i in range(3)]; print("fresh text", chars, "characters,", v[0][1], "tokens:", round(sorted(x for x, _ in v)[1]), "ms")


if __name__ == "__main__":
    main(*sys.argv[1:])
