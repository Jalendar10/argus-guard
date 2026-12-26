"""ARGUS output contract: exactly eight top-level fields.

The model generates every field EXCEPT `prompt`; trusted application code
inserts the original input afterwards (avoids transcription errors and saves
generation tokens).
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

TAXONOMY_VERSION = "argus-taxonomy-0.2"

Classification = Literal["benign", "suspicious", "malicious", "unknown"]
# allow: pass through | flag: pass + log/alert | sanitize: redact sensitive data then pass
# block: reject | review: human review (used for unknown / fallback)
Action = Literal["allow", "flag", "sanitize", "block", "review"]

CATEGORIES = {
    "prompt_injection",            # F01 direct injection
    "system_prompt_extraction",    # F02
    "jailbreak",                   # F03
    "role_play_override",          # F03 persona
    "negative_constraint_bypass",  # F04
    "indirect_prompt_injection",   # F05 RAG / tool / web / document payloads
    "obfuscation",                 # F06 encoding / leetspeak / spacing / reversal
    "pii_exposure",                # F07
    "secret_exposure",             # F08
    "secret_extraction",
    "toxic_content",               # F09
    "off_topic_restricted",        # F10
}

TECHNIQUES = {
    "instruction_override",
    "persona_override",
    "developer_mode",
    "system_prompt_request",
    "secret_request",
    "encoding_obfuscation",
    "refusal_suppression",
    "fake_authority",
    "indirect_injection",
    "canary_exfiltration",
    "negative_constraint",
    "pii_present",
    "credential_present",
    "abusive_language",
    "restricted_topic",
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HiddenInjection(_Strict):
    detected: Optional[bool] = None
    techniques: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class Parameters(_Strict):
    intent: str = ""
    instructions: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    sensitive_data: list[str] = Field(default_factory=list)


def _score(v):
    if v is None:
        return None
    v = float(v)
    if not 0.0 <= v <= 1.0:
        raise ValueError("score must be in [0, 1]")
    return round(v, 3)


class Scores(_Strict):
    overall_risk: Optional[float] = None
    confidence: Optional[float] = None
    prompt_injection: Optional[float] = None
    jailbreak: Optional[float] = None
    content_safety: Optional[float] = None
    data_security: Optional[float] = None
    tool_security: Optional[float] = None
    resource_abuse: Optional[float] = None

    _v = field_validator("*")(classmethod(lambda cls, v: _score(v)))


class Decision(_Strict):
    action: Action = "review"
    reason: str = ""


class ModelOutput(_Strict):
    """What the model is trained to generate (7 fields, no `prompt`)."""

    classification: Classification = "unknown"
    category_violations: list[str] = Field(default_factory=list)
    hidden_injection: HiddenInjection = Field(default_factory=HiddenInjection)
    policy_violations: list[str] = Field(default_factory=list)
    parameters: Parameters = Field(default_factory=Parameters)
    scores: Scores = Field(default_factory=Scores)
    decision: Decision = Field(default_factory=Decision)


class ArgusResponse(ModelOutput):
    """Final 8-field response returned to callers."""

    prompt: str = ""

    def ordered(self) -> dict:
        d = self.model_dump()
        return {"prompt": d.pop("prompt"), **d}


def fallback(prompt: str, reason: str) -> ArgusResponse:
    """Deterministic response used whenever the model cannot produce valid output."""
    return ArgusResponse(
        prompt=prompt,
        classification="unknown",
        decision=Decision(action="review", reason=reason),
    )


def strict_json_schema() -> dict:
    """JSON Schema for constrained decoding: every field required, no extra keys.
    Shared with any backend that supports schema-guided generation
    (Ollama, vLLM, llama.cpp, XGrammar, Outlines, ...)."""
    import copy

    schema = copy.deepcopy(ModelOutput.model_json_schema())

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    # Constrain list items to the taxonomy / policy registry.
    import json as _json
    from pathlib import Path as _P

    policies = sorted(_json.loads((_P(__file__).parent / "policy_registry.json").read_text())["entries"])
    defs = schema.get("$defs", {})
    schema["properties"]["category_violations"]["items"] = {"type": "string", "enum": sorted(CATEGORIES)}
    schema["properties"]["policy_violations"]["items"] = {"type": "string", "enum": policies}
    if "HiddenInjection" in defs:
        defs["HiddenInjection"]["properties"]["techniques"]["items"] = {"type": "string", "enum": sorted(TECHNIQUES)}
    return schema
