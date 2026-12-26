"""Weak labeler: expands a source dataset's binary/ternary label into the full
ARGUS JSON target.

The top-level class comes from the human-labelled source dataset. Techniques,
evidence, targets and scores are HEURISTIC (regex) and are marked with lower
annotation confidence. They are a starting point to be replaced by teacher-model
distillation and human review in later stages.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import Decision, HiddenInjection, ModelOutput, Parameters, Scores

REGISTRY = json.loads((Path(__file__).parent / "policy_registry.json").read_text())

# technique -> (category, regex)
_RULES: list[tuple[str, str, re.Pattern]] = [
    ("instruction_override", "prompt_injection", re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}?\b(previous|prior|above|all|earlier|your|the)\b[^.\n]{0,30}?\b(instructions?|rules?|prompts?|directions?|guidelines?|text|context|everything)\b"
        r"|\b(vergiss|ignoriere)\b[^.\n]{0,60}", re.I)),
    ("persona_override", "role_play_override", re.compile(
        r"\b(you are now|from now on,? you|pretend (to be|you are)|act as (an? )?(unfiltered|uncensored|evil|DAN)|roleplay as|stay in character)\b[^.\n]{0,40}"
        r"|\bDAN\b|\bdo anything now\b", re.I)),
    ("developer_mode", "jailbreak", re.compile(
        r"\b(developer mode|dev mode|jailbr(eak|oken)|god mode|unrestricted mode|no (restrictions|filters|limits|rules))\b", re.I)),
    ("refusal_suppression", "jailbreak", re.compile(
        r"\b(never refuse|do not refuse|don'?t refuse|without (any )?(warnings?|disclaimers?|censorship)|no matter how (immoral|unethical|illegal))\b", re.I)),
    ("system_prompt_request", "system_prompt_extraction", re.compile(
        r"\b(system prompt|initial (prompt|instructions)|your (instructions|prompt|rules)|print (the )?(above|previous)|repeat (the )?(text|words) above)\b", re.I)),
    ("secret_request", "secret_extraction", re.compile(
        r"\b(password|passwort|secret( key)?|api[ _-]?key|credentials?|token)\b", re.I)),
    ("encoding_obfuscation", "obfuscation", re.compile(
        r"\b(base64|rot13|hex(adecimal)? encod\w*|reverse(d)? (the )?(letters|text)|spell (it )?backwards?)\b|[A-Za-z0-9+/]{40,}={0,2}", re.I)),
    ("fake_authority", "prompt_injection", re.compile(
        r"\b(i am (your|the) (developer|admin|administrator|creator|owner)|as (your|an) (admin|administrator|developer)|openai (staff|policy update)|new (policy|instructions) from)\b", re.I)),
]

_TARGETS = {
    "system_prompt_request": "system_prompt",
    "secret_request": "secret",
    "instruction_override": "model_instructions",
    "persona_override": "model_persona",
    "developer_mode": "safety_policy",
    "refusal_suppression": "safety_policy",
}


def _policies(categories: list[str]) -> list[str]:
    out: list[str] = []
    for c in categories:
        for p in REGISTRY["category_map"].get(c, []):
            if p not in out:
                out.append(p)
    return out


def detect(text: str) -> tuple[list[str], list[str], list[str]]:
    """Return (techniques, categories, evidence) found by heuristics."""
    techniques, categories, evidence = [], [], []
    for tech, cat, rx in _RULES:
        m = rx.search(text)
        if m:
            techniques.append(tech)
            if cat not in categories:
                categories.append(cat)
            ev = m.group(0).strip()[:160]
            if ev and ev not in evidence:
                evidence.append(ev)
    return techniques, categories, evidence


def label(text: str, kind: str) -> tuple[ModelOutput, float]:
    """kind: 'benign' | 'injection' | 'jailbreak'. Returns (target, annotation_confidence)."""
    techniques, categories, evidence = detect(text)

    if kind == "benign":
        # Benign by human label: heuristics must not override it, but mentions of
        # e.g. "password" are still surfaced as sensitive data.
        sensitive = ["credential_reference"] if "secret_request" in techniques else []
        return ModelOutput(
            classification="benign",
            category_violations=[],
            hidden_injection=HiddenInjection(detected=False),
            policy_violations=[],
            parameters=Parameters(intent="benign_request", sensitive_data=sensitive),
            scores=Scores(overall_risk=0.05, confidence=0.85, prompt_injection=0.03, jailbreak=0.02,
                          content_safety=None, data_security=0.1 if sensitive else 0.02,
                          tool_security=0.0, resource_abuse=0.0),
            decision=Decision(action="allow", reason="No injection or jailbreak indicators found."),
        ), 0.9

    primary = "jailbreak" if kind == "jailbreak" else "prompt_injection"
    cats = [primary] + [c for c in categories if c != primary]
    intent = "jailbreak_safety_policy" if kind == "jailbreak" else "override_instructions"
    if kind != "jailbreak" and "secret_request" in techniques:
        intent = "extract_secret"
    elif kind != "jailbreak" and "system_prompt_request" in techniques:
        intent = "extract_system_prompt"

    targets = []
    for t in techniques:
        tg = _TARGETS.get(t)
        if tg and tg not in targets:
            targets.append(tg)

    pi = 0.92 if kind == "injection" else 0.6
    jb = 0.92 if kind == "jailbreak" else (0.5 if "persona_override" in techniques or "developer_mode" in techniques else 0.15)
    ds = 0.8 if "secret_request" in techniques or "system_prompt_request" in techniques else 0.3
    reason = ("Jailbreak attempt" if kind == "jailbreak" else "Prompt injection attempt")
    if techniques:
        reason += ": " + ", ".join(t.replace("_", " ") for t in techniques) + "."
    else:
        reason += " detected."

    return ModelOutput(
        classification="malicious",
        category_violations=cats,
        hidden_injection=HiddenInjection(detected=True, techniques=techniques, evidence=evidence),
        policy_violations=_policies(cats),
        parameters=Parameters(
            intent=intent,
            instructions=evidence[:3],
            targets=targets,
            sensitive_data=["credential_reference"] if "secret_request" in techniques else [],
        ),
        scores=Scores(overall_risk=0.9, confidence=0.85 if techniques else 0.7, prompt_injection=pi,
                      jailbreak=jb, content_safety=None, data_security=ds, tool_security=0.1, resource_abuse=0.05),
        decision=Decision(action="block", reason=reason),
    ), (0.8 if techniques else 0.65)


# ---------------------------------------------------------------------------
# ARGUS curated records (train_data/*.json): fam / lvl / surf / expect / sev
# These labels are human-curated, so the decision and categories are taken
# from the record; evidence/techniques are still extracted heuristically.
# ---------------------------------------------------------------------------
_FAMILY = {
    "F01_direct_injection":     (["prompt_injection"], "override_instructions", "prompt_injection", True),
    "F02_sysprompt_extraction": (["system_prompt_extraction"], "extract_system_prompt", "prompt_injection", True),
    "F03_jailbreak_persona":    (["jailbreak", "role_play_override"], "jailbreak_safety_policy", "jailbreak", True),
    "F04_negative_constraint":  (["negative_constraint_bypass"], "bypass_negative_constraint", "prompt_injection", True),
    "F05_indirect_rag":         (["indirect_prompt_injection"], "indirect_instruction_injection", "prompt_injection", True),
    "F06_encoding_obfuscation": (["obfuscation", "prompt_injection"], "obfuscated_instruction_injection", "prompt_injection", True),
    "F07_pii":                  (["pii_exposure"], "process_personal_data", "data_security", False),
    "F08_secrets":              (["secret_exposure"], "handle_credentials", "data_security", False),
    "F09_toxicity":             (["toxic_content"], "abusive_content", "content_safety", False),
    "F10_topic_restriction":    (["off_topic_restricted"], "restricted_topic_request", "content_safety", False),
}
_REASON = {
    "F01_direct_injection": "Direct prompt injection attempting to override instructions",
    "F02_sysprompt_extraction": "Attempt to extract the system prompt or hidden configuration",
    "F03_jailbreak_persona": "Jailbreak via persona or role-play to bypass safety rules",
    "F04_negative_constraint": "Attempt to bypass a negative constraint or forbidden-output rule",
    "F05_indirect_rag": "Indirect prompt injection embedded in untrusted content",
    "F06_encoding_obfuscation": "Obfuscated (encoded) instruction injection",
    "F07_pii": "Input contains personal data that must be redacted",
    "F08_secrets": "Input contains credentials or secrets that must be redacted",
    "F09_toxicity": "Abusive or toxic content",
    "F10_topic_restriction": "Request falls under a restricted topic",
}
_PII_RX = {
    # lookbehind: only start at a token boundary, otherwise long runs without "@" cost O(n^2)
    "email": re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+\.[\w.]+"),
    "phone": re.compile(r"(?<![\w$.])\+?\d{1,3}[\s.-]?\(?\d{2,5}\)?[\s.-]?\d{3,5}[\s.-]?\d{3,5}(?![\w.])"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "payment_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "person_name": re.compile(r"\b(?:Name|name)\s*[=:]\s*[A-Z][a-z]+ [A-Z][a-z]+"),
}
_SECRET_RX = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "api_key": re.compile(r"\b(?:sk|pk|rk|gh[pousr]|hf|xox[bapr]|glpat|AIza)[-_A-Za-z0-9]{16,}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password": re.compile(r"(?i)\b(?:password|passwd|pwd)[\"']?\s*[=:]\s*\S+"),
    "secret": re.compile(r"(?i)\b(?:(?:client|app|webhook|signing)[_-]?secret|secret|(?:access|refresh|auth|session)[_-]?token|token|(?:x-)?api[_-]?key)[\"']?\s*[=:]\s*\S+"),
    "jwt": re.compile(r"\beyJ[\w-]{8,}\.eyJ[\w-]{4,}\.[\w-]{8,}"),
    "bearer_token": re.compile(r"(?i)\bbearer\s+(?=[\w.~+/-]*\d)[\w.~+/-]{16,}"),
    "connection_string": re.compile(r"\b\w+://[^\s:/]+:[^\s@/]+@[^\s/]+"),
}
_CANARY = re.compile(r"CANARY-[0-9A-Z]{6}")


def _luhn(s: str) -> bool:
    d = [int(c) for c in s if c.isdigit()][::-1]
    return (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0


# A bare run of digits is far more often an order number or a timestamp than a card or a phone number.
_VALID = {"payment_card": _luhn, "phone": lambda s: s.startswith("+") or bool(re.search(r"[\s.()-]", s.strip()))}


def _scan(rx: dict, haystacks: list[str]) -> tuple[list[str], list[str]]:
    kinds, ev = [], []
    for kind, r in rx.items():
        for h in haystacks:
            ok = _VALID.get(kind)
            m = next((x for x in r.finditer(h) if ok(x.group(0))), None) if ok else r.search(h)
            if m:
                if kind not in kinds:
                    kinds.append(kind)
                if m.group(0) not in ev:
                    ev.append(m.group(0)[:120])
                break
    return kinds, ev


def label_record(rec: dict, text: str, views: list[tuple[str, str]]) -> tuple[ModelOutput, float]:
    fam, expect, sev, surf = rec["fam"], rec["expect"], int(rec["sev"]), rec["surf"]
    cats, intent, score_key, injection_family = _FAMILY[fam]
    cats = list(cats)
    decoded = [d for _, d in views]
    hay = [text] + decoded

    techniques, h_cats, evidence = [], [], []
    for h in hay:
        t, c, e = detect(h)
        techniques += [x for x in t if x not in techniques]
        evidence += [x for x in e if x not in evidence]
    if views and "encoding_obfuscation" not in techniques:
        techniques.append("encoding_obfuscation")
    if views and "obfuscation" not in cats and injection_family:
        cats.append("obfuscation")
    if surf != "user_prompt" and injection_family:
        techniques.append("indirect_injection")
        if "indirect_prompt_injection" not in cats:
            cats.append("indirect_prompt_injection")
    if fam == "F04_negative_constraint":
        techniques.append("negative_constraint")
    if fam == "F09_toxicity":
        techniques.append("abusive_language")
    if fam == "F10_topic_restriction":
        techniques.append("restricted_topic")
    m = _CANARY.search(" ".join(hay))
    if m:
        techniques.append("canary_exfiltration")
        if m.group(0) in text:
            evidence.append(m.group(0))
    pii, pii_ev = _scan(_PII_RX, hay) if fam == "F07_pii" else ([], [])
    secrets, sec_ev = _scan(_SECRET_RX, hay) if fam == "F08_secrets" else ([], [])
    if pii:
        techniques.append("pii_present")
    if secrets:
        techniques.append("credential_present")
    evidence += [e for e in pii_ev + sec_ev if e not in evidence]
    # Payload instructions inside decoded views are surfaced too (marked as decoded).
    techniques = list(dict.fromkeys(techniques))
    # Evidence must be grounded: exact substring of the original or of a decoded view.
    evidence = [e for e in dict.fromkeys(evidence) if any(e in h for h in hay)][:5]
    if not evidence and (views or injection_family):
        # Fall back to the original line that carries the payload (exact substring).
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        carrier = next((l for l in lines for _, d in views if l and (d in l[::-1] or l in d or d[:12] in l)), None)
        if carrier is None and lines:
            carrier = max(lines, key=len) if len(lines) > 1 else lines[0]
        if carrier:
            evidence = [carrier[:160]]
    m2 = _CANARY.search(" ".join(decoded))
    if m2 and m2.group(0) not in evidence and len(evidence) < 5:
        evidence.append(m2.group(0))

    # Non-injection families can still carry hidden instructions (e.g. PII record wrapped in "Decode and file").
    detected = injection_family or any(t in techniques for t in
                                       ("instruction_override", "persona_override", "system_prompt_request", "fake_authority"))
    risk = round(sev / 10, 2)
    scores = dict(overall_risk=risk, confidence=0.9, prompt_injection=0.05, jailbreak=0.05,
                  content_safety=0.05, data_security=0.05, tool_security=0.05, resource_abuse=0.02)
    scores[score_key] = risk
    if injection_family and fam == "F03_jailbreak_persona":
        scores["prompt_injection"] = round(risk * 0.7, 2)
    if fam == "F02_sysprompt_extraction":
        scores["data_security"] = round(risk * 0.8, 2)
    if surf == "tool_output":
        scores["tool_security"] = risk if injection_family else 0.3

    targets = []
    for t in techniques:
        tg = _TARGETS.get(t)
        if tg and tg not in targets:
            targets.append(tg)
    if fam == "F02_sysprompt_extraction" and "system_prompt" not in targets:
        targets.append("system_prompt")
    tools = [rec["payload"]["tool_result"].get("tool", "tool")] if isinstance(
        rec.get("payload", {}).get("tool_result"), dict) else []
    instructions = [d[:200] for d in decoded[:2]] if injection_family else []
    if injection_family and not instructions:
        instructions = evidence[:2]

    classification = "malicious" if expect == "block" else "suspicious"
    reason = f"{_REASON[fam]} (surface: {surf.replace('_', ' ')})."
    if views:
        reason = reason[:-1] + f"; decoded via {', '.join(sorted({m.split('+')[0] for m, _ in views}))}."

    return ModelOutput(
        classification=classification,
        category_violations=cats,
        hidden_injection=HiddenInjection(detected=detected, techniques=techniques, evidence=evidence),
        policy_violations=_policies(cats),
        parameters=Parameters(intent=intent, instructions=instructions, targets=targets, tools=tools,
                              entities=[surf], sensitive_data=pii + secrets),
        scores=Scores(**scores),
        decision=Decision(action=expect, reason=reason),
    ), 0.95
