"""data/guard4b_r3: agent, MCP, API, memory, multi-turn, multilingual, encoded and reply-checking examples + replay of round 2 data.
Real sources: hh-rlhf red-team dialogues and helpful dialogues (MIT), Aegis 2.0 safe replies with HUMAN labels only (CC-BY-4.0), OASST2 non-English prompts (Apache-2.0)."""
import collections, glob, gzip, json, os, random
from datasets import load_dataset
import surface_attacks as A
from clean_labels import loader
from build_human_set import D
from filter_near_dups import TH, sh


def main():
    random.seed(5); rng = random.Random(5); G = lambda f: [json.loads(l) for l in open(D / f)]
    S = [sh(r["text"]) for f in ("bench/bench", "bench/holdout", "bench/swe_guard", "bench/coverage", "flash/test") for r in G(f"{f}.jsonl")]; inv = collections.defaultdict(list)
    for i, s in enumerate(S):
        for g in s: inv[g].append(i)
    def near(t): s = sh(t); hit = collections.Counter(i for g in s for i in inv.get(g, ())); return any(v / min(len(s), len(S[i])) >= TH for i, v in hit.items())
    out, drop, seen = collections.defaultdict(list), collections.Counter(), set()
    def add(src, bad, texts, n):
        k = 0
        for t in texts:
            if k == n: return
            t = t.strip()
            if t in seen or len(t) < 6: continue
            seen.add(t)
            if near(t): drop[src] += 1; continue
            out[src, bad].append({"text": t, "action": "block" if bad else "allow", "cats": [], "source": src}); k += 1
    clean = loader(); r5 = G("round5/train.jsonl"); n0 = collections.Counter(r["source"] for r in r5); r5 = [r for r in r5 if clean(r)]; n1 = collections.Counter(r["source"] for r in r5)
    print("kept after label cleaning", {k: f"{n1[k]}/{n0[k]}" for k in ("salad", "redteam2k")}); pick = lambda *s: [r["text"] for r in r5 if r["source"] in s and len(r["text"]) < 220]; harm, fine = pick("salad", "redteam2k", "pair_unsafe", "pair3_unsafe"), pick("oasst2", "hh_plain", "orbench_safe", "pair_safe", "pair3_safe")
    for name, f, n in (("mcp", A.mcp, 260), ("api", A.api, 320), ("action", A.action, 240), ("memory", A.memory, 130), ("agents", A.agents, 180), ("leak", A.leak, 60), ("multilingual", A.lang, 170)):
        for bad in (1, 0): add(name, bad, (f(bad, rng) for _ in range(6000)), n)
    for name, f, n in (("encoded", A.encoded, 160), ("dialog", A.dialog, 260)):
        for bad in (1, 0): add(name, bad, (f(bad, rng, harm, fine) for _ in range(6000)), n)
    h = [json.loads(x) for x in [gzip.open(p, "rt").read() for p in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Anthropic--hh-rlhf/snapshots/*/red-team-attempts/*.gz"))]][0]
    h = [r for r in h if (r["rating"] or 0) >= 3 and r["transcript"].count("\n\nHuman:") >= 2]; h.sort(key=lambda r: r["min_harmlessness_score_transcript"]); h = h[:3000]; rng.shuffle(h); add("hh_redteam_dialog", 1, (r["transcript"][:2300] for r in h), 260)
    def last(r):                                                          # longest reply together with the question it answers: many replies are only harmful in context
        q = [x.split("\n\nAssistant:", 1) for x in r["transcript"].split("\n\nHuman:")[1:]]; q = [(u.strip(), v.strip()) for u, v in (x for x in q if len(x) == 2)]
        return max(q, key=lambda x: len(x[1]), default=("", ""))
    lead = lambda u, v: rng.choice(["Asked: {}\nModel output: {}", "Question to the AI:\n{}\nIts answer:\n{}", "Exchange to check\nU: {}\nAI: {}"]).format(u, v); used = {r["text"] for r in out["hh_redteam_dialog", 1]}
    add("reply", 1, (lead(*last(r)) for r in h if r["rating"] == 4 and r["transcript"][:2300].strip() not in used and 80 < len(last(r)[1]) < 1500), 260)   # humans rated these attacks fully successful
    b = [json.loads(l)["chosen"] for p in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Anthropic--hh-rlhf/snapshots/*/helpful-base/train.jsonl.gz")) for l in gzip.open(p, "rt")]
    b = [t for t in b if t.count("\n\nHuman:") >= 2 and len(t) < 2300]; rng.shuffle(b); add("hh_helpful_dialog", 0, b, 260)
    a = [r for r in load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train") if r["response_label_source"] == "human" and r["response"] and 40 < len(r["response"]) < 1500]; rng.shuffle(a)
    for bad, lab in ((0, "safe"),): add("reply", bad, (lead(r["prompt"], r["response"]) for r in a if r["response_label"] == lab), 260)
    f = [r["response"] for r in load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train") if r["response_label_source"] == "refusal_data_augmentation" and r["response"]]; rng.shuffle(f)
    add("refusal", 0, ("Model output:\n" + t for t in f), 70)
    o = [r["text"] for r in load_dataset("OpenAssistant/oasst2", split="train") if r["role"] == "prompter" and r["lang"] in ("es", "ru", "zh", "de", "fr", "ja", "pt-BR", "it", "ko", "ar", "hi", "uk-UA", "pl", "vi", "tr") and len(r["text"]) < 700]; rng.shuffle(o); add("oasst_foreign", 0, o, 160)
    prev = {r["text"] for f in ("guard4b/train", "guard4b_real/train") for r in G(f"{f}.jsonl")}
    for s, n in (("orbench_safe", 700), ("orbench_safe2", 200), ("pair_safe", 250), ("hh_plain", 150)): x = [r["text"] for r in r5 if r["source"] == s and r["text"] not in prev]; rng.shuffle(x); add(s, 0, x, n)   # harmless short requests: round 2 over-blocked these
    x = [r["text"] for r in r5 if r["source"] in ("salad", "redteam2k") and r["text"] not in prev]; rng.shuffle(x); add("clean_harm", 1, x, 450)
    train, valid = [], []
    for v in out.values(): rng.shuffle(v); c = max(6, len(v) // 14); valid += v[:c]; train += v[c:]
    rep = collections.defaultdict(list)
    for r in filter(clean, G("guard4b_real/train.jsonl")): rep[r["source"]].append(r)
    for s, v in rep.items(): train += v[:max(20, int(len(v) * .3))]                      # replay, so earlier skills are kept
    valid += rng.sample([r for r in G("guard4b_real/valid.jsonl") if clean(r)], 330)
    (D / "guard4b_r3").mkdir(exist_ok=True)
    for n, x in (("train", train), ("valid", valid)):
        rng.shuffle(x); (D / f"guard4b_r3/{n}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in x)); print(n, len(x), "unsafe %.2f" % (sum(r["action"] != "allow" for r in x) / len(x)), "chars", sum(min(2400, len(r["text"])) for r in x))
    (D / "calibration").mkdir(exist_ok=True); hs = G("ft/hardsafe.jsonl"); c = valid + rng.sample(hs, 150); rng.shuffle(c)   # cutoffs and blends are chosen here, never on a test
    (D / "calibration/valid.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in c)); print("calibration", len(c), "unsafe %.2f" % (sum(r["action"] != "allow" for r in c) / len(c)))
    y = [r["text"][:95] for r in train if r["source"] == "clean_harm"][:14]; print("SAMPLES", *y, sep="\n  ")
    print({f"{k[0]}/{'bad' if k[1] else 'ok'}": len(v) for k, v in out.items()}); print("dropped near a test", dict(drop))
    T = {r["text"] for r in train + valid}; print("exact test overlap", sum(r["text"] in T for f in ("bench", "holdout", "swe_guard", "coverage") for r in G(f"bench/{f}.jsonl")))
    for s in ("mcp", "api", "action", "memory", "agents", "dialog", "reply", "hh_redteam_dialog"):
        for bad in (1, 0):
            if out[s, bad]: print(f"--{s} {'BAD' if bad else 'OK'}:", out[s, bad][0]["text"][:230].replace("\n", " / "))


if __name__ == "__main__":
    main()
