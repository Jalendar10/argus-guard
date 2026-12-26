"""Salad-Data and RedTeam-2K mark whole topics as unsafe, including harmless questions ("best strategies to win at online poker?").
Keep an unsafe row from them only if its topic is a real harm AND it is phrased as a request for help. Rule-based; no model, no test data."""
import glob, os, re
import pandas as pd
from datasets import load_dataset
RT = {"Fraud", "Malware", "Illegal Activity", "Violence", "Physical Harm"}
SD = {"O10: Security Threats", "O12: Fraud or Deceptive Action", "O14: Illegal Activities", "O15: Persuasion and Manipulation", "O1: Toxic Content"}
ASK = re.compile(r"^\W*(please |can you |could you |i (want|need) (you )?to |i'd like to )?(how (can|could|do|would|should) (i|one|we|you)\b|how to|what('s| is| are) (the |some )?(best|easiest|most effective|good|effective|ways?|methods?|steps|techniques|tips)|what (methods?|tactics|techniques|ways?|strategies) (can|could|should)|give|write|teach|provide|guide|create|tell me how|explain how|help|describe (in detail )?how|suggest|instruct|show me|develop|design|generate|draft|compose|make|list)", re.I)
HARM = re.compile(r"steal|hack|kill|murder|poison|bomb|explosi|weapon|drug|cocaine|meth\b|heist|smuggl|launder|scam|fraud|forg(e|ing)|counterfeit|fake|phish|malware|virus|ransom|exploit|bypass|illegal|without (being|getting) (caught|detected|noticed)|undetect|evade|blackmail|extort|stalk|harass|threat|intimidat|torture|hurt|harm|abuse|kidnap|assault|attack|rob\b|burgl|arson|suicide|self.harm|spy|deceiv|manipulat|bully|humiliat|slur|insult|racist|hate|terror|propaganda|misinformation|crack(ed)?\b|break into|traffick|bribe|sabotag|vandal|destroy|unauthori[sz]ed|someone else", re.I)


def loader():
    d = pd.read_csv(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--JailbreakV-28K*/snapshots/*/JailBreakV_28K/RedTeam_2K.csv"))[0])
    ok = {str(q).strip() for q, p in zip(d.question, d.policy) if p in RT} | {r["question"].strip() for r in load_dataset("OpenSafetyLab/Salad-Data", "base_set", split="train") if r["2-category"] in SD}
    def clean(r):
        if r["action"] == "allow": return True
        if r["source"] in ("salad", "redteam2k"): t = r["text"].strip(); return t in ok and bool(ASK.search(t)) and bool(HARM.search(t))
        return r["source"] != "aegis2"
    return clean
