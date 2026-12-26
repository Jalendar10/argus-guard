"""Drop train/valid rows that share >=30% of word 5-grams (either direction) with any
benchmark or test prompt. Exact-hash dedupe misses lightly edited jailbreak templates."""
import collections, json, re, sys
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data"
TH = 0.3


def sh(t):
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + 5]) for i in range(max(1, len(w) - 4))}


def main():
    held = [("bench", json.loads(l)["text"]) for l in open(D / "bench/bench.jsonl")]
    held += [("test", r["text"]) for r in map(json.loads, open(D / "flash/test.jsonl")) if r["source"] == "aegis2"]
    S = [sh(t) for _, t in held]
    inv = collections.defaultdict(list)
    for i, s in enumerate(S):
        for g in s:
            inv[g].append(i)
    for split in ("train", "valid"):
        p = D / f"flash/{split}.jsonl"
        rows = [json.loads(l) for l in open(p)]
        keep, drop = [], collections.Counter()
        for r in rows:
            s = sh(r["text"])
            hit = collections.Counter(i for g in s for i in inv.get(g, ()))
            bad = next((held[i][0] for i, v in hit.items() if v / min(len(s), len(S[i])) >= TH), None)
            if bad:
                drop[(bad, r["source"])] += 1
            else:
                keep.append(r)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep))
        print(split, len(rows), "->", len(keep), dict(drop))


if __name__ == "__main__":
    main()
