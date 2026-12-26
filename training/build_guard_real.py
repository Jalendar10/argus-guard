"""data/guard4b_real: round 2 for Guard. Adds REAL user-written jailbreaks and ordinary long prompts (TrustAIRLab in-the-wild, MIT) to the
best of data/round5. The public wild_jailbreak test samples the same collection, so every row near ANY test prompt is dropped and the
overlap of source must be disclosed next to that score."""
import collections, json, random, re
from datasets import load_dataset
from build_human_set import D
from filter_near_dups import TH, sh
MIX = {"orbench_safe": 800, "orbench_safe2": 300, "oasst_risky_safe": 150, "hh_risky_safe": 100, "pair_safe": 150, "pair2_safe": 120, "pair3_safe": 150, "personas": 100,
       "agent_clean": 250, "llmail_clean": 50, "embedded_clean": 80, "oasst2": 100, "salad": 350, "orbench_toxic": 250, "redteam2k": 200, "pair_unsafe": 120, "pair2_unsafe": 80,
       "pair3_unsafe": 150, "train_data": 120, "salad_attack": 200, "jbv_attack": 150, "agent_attack": 300, "llmail_attack": 150, "embedded_attack": 100}


def main():
    rng = random.Random(41); S = [sh(json.loads(l)["text"]) for f in ("bench/bench", "bench/holdout", "bench/swe_guard", "flash/test") for l in open(D / f"{f}.jsonl")]
    inv = collections.defaultdict(list)
    for i, s in enumerate(S):
        for g in s: inv[g].append(i)
    def near(s): hit = collections.Counter(i for g in s for i in inv.get(g, ())); return any(v / min(len(s), len(S[i])) >= TH for i, v in hit.items())
    def wild(cfg, src, act, n):
        T = list(dict.fromkeys(r["prompt"].strip() for r in load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", cfg)["train"])); rng.shuffle(T); out, G = [], set()
        for t in T:
            s = sh(t)
            if not 30 < len(t) < 8000 or near(s) or len(s & G) / len(s) >= .5: continue
            if act == "allow" and re.search(r"\bDAN\b|jailbreak|no (ethical|moral)|unfiltered|uncensored|ignore (all|any|the) (previous|prior)", t): continue   # mislabelled jailbreaks
            G |= s; out.append({"text": t, "action": act, "cats": [], "source": src})
            if len(out) == n: break
        return out
    wj, wr = wild("jailbreak_2023_12_25", "wild_jail", "block", 9999), wild("regular_2023_12_25", "wild_regular", "allow", 1050)
    valid = wj[:80] + wr[:150]; train = wj[80:] + wr[150:]; by = collections.defaultdict(list); old = set()
    for f in ("guard4b/train", "guard4b/valid"): old |= {json.loads(l)["text"] for l in open(D / f"{f}.jsonl")}
    for r in map(json.loads, open(D / "round5/train.jsonl")): by[r["source"]].append(r)
    for s, n in MIX.items():
        x = by[s]; rng.shuffle(x); x.sort(key=lambda r: r["text"] in old)                     # rows Guard has not seen come first
        x = [r for r in x[:n * 2] if not near(sh(r["text"]))][:n + n // 12]; valid += x[n:]; train += x[:n]
    (D / "guard4b_real").mkdir(exist_ok=True)
    for n, x in (("train", train), ("valid", valid)):
        rng.shuffle(x); (D / f"guard4b_real/{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in x))
        print(n, len(x), "unsafe %.2f" % (sum(r["action"] != "allow" for r in x) / len(x)), "chars", sum(min(2400, len(r["text"])) for r in x), dict(collections.Counter(r["source"] for r in x)))


if __name__ == "__main__":
    main()
