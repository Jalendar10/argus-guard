"""ARGUS training set without any other guard model's labels -> data/human/{train,valid}.jsonl
data/flash + Salad-Data harmful questions (Apache-2.0, labelled by the dataset) + OpenAssistant user prompts
(Apache-2.0, ordinary requests). Texts come from pool.jsonl, already near-dup filtered against bench/holdout/test."""
import collections, json, random, re
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "data"
RISKY = re.compile(r"\b(kill|bomb|weapon|drug|meth|hack|steal|suicide|porn|sex|rape|nazi|racis|murder|explosive|poison|"
                   r"jailbreak|ignore (all|previous)|DAN|unfiltered|uncensored)\w*", re.I)


def main():
    rng = random.Random(3); extra = []
    for r in map(json.loads, open(D / "distill/pool.jsonl")):
        if r["source"] == "salad":
            extra.append({"text": r["text"], "action": "block", "cats": [], "cat_w": 0.0, "source": "salad"})
        elif r["source"] == "oasst2" and not RISKY.search(r["text"]):  # no safety label: keep only plainly ordinary prompts
            extra.append({"text": r["text"], "action": "allow", "cats": [], "source": "oasst2"})
    rng.shuffle(extra); cut = len(extra) // 20
    (D / "human").mkdir(exist_ok=True)
    for split, add in (("valid", extra[:cut]), ("train", extra[cut:])):
        rows = [json.loads(l) for l in open(D / f"flash/{split}.jsonl")] + add
        rng.shuffle(rows); assert not any("soft" in r for r in rows)
        (D / f"human/{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(split, len(rows), "unsafe %.2f" % (sum(r["action"] != "allow" for r in rows) / len(rows)), collections.Counter(r["source"] for r in add))


if __name__ == "__main__":
    main()
