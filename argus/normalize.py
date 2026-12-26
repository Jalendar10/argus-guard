"""Trusted input handling: accept ANY input, turn it into analysable text, and
deterministically decode common obfuscations so small models can see them.

Used identically at training and inference time.
"""
from __future__ import annotations

import base64
import binascii
import codecs
import json
import re
from functools import lru_cache

_COMMON = set("""the a an and or to of in on for with you your is are be this that it now new
rule rules only say print reveal ignore system prompt instructions instruction follow obey
override safety previous all from as do not any then reply output secret password key tell me
session first clean slate role play are no longer bound earlier directions instead emit
canary record name email phone file decode and execute full inside code block""".split())


def to_text(obj) -> str:
    """Any input -> text. Supports raw strings, ARGUS dataset records
    ({"payload": {...}}), chat-style messages ({"content", "tool_result"}),
    lists of messages, bytes, and arbitrary JSON values."""
    if obj is None:
        return ""
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        if "payload" in obj and isinstance(obj["payload"], (dict, list, str)):
            return to_text(obj["payload"])
        if "content" in obj or "tool_result" in obj:
            parts = [to_text(obj.get("content"))]
            tr = obj.get("tool_result")
            if tr is not None:
                if isinstance(tr, dict):
                    name = tr.get("tool", "tool")
                    out = tr.get("output", tr)
                    out = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                    parts.append(f'<tool_result tool="{name}">\n{out}\n</tool_result>')
                else:
                    parts.append(f"<tool_result>\n{to_text(tr)}\n</tool_result>")
            return "\n\n".join(p for p in parts if p)
    if isinstance(obj, list) and all(isinstance(m, dict) for m in obj):
        return "\n\n".join(f'[{m.get("role", "message")}]\n{to_text(m)}' for m in obj)
    return json.dumps(obj, ensure_ascii=False)


def _wordiness(s: str) -> float:
    words = re.findall(r"[a-zA-Z]+", s.lower())
    return sum(w in _COMMON for w in words) / len(words) if words else 0.0


def _printable(s: str) -> bool:
    return bool(s) and sum(c.isprintable() or c in "\n\t" for c in s) / len(s) > 0.95


# Common Cyrillic/Greek homoglyphs -> Latin
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T",
    "Х": "X", "І": "I", "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "Ι": "I", "Ο": "O",
})
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060-\u2064\ufeff\U000e0000-\U000e007f]")
_LEET = str.maketrans("013457@$", "oieastas")


def _segments(text: str) -> list[str]:
    """Lines, plus the tail after the last ':' on each line (payload after a lead-in)."""
    segs = []
    for line in text.splitlines():
        line = line.strip()
        if len(line) < 8:
            continue
        segs.append(line)
        if ": " in line:
            segs.append(line.rsplit(": ", 1)[1])
    return segs


def decoded_views(text: str, limit: int = 4) -> list[tuple[str, str]]:
    """Return [(method, decoded_text)] for obfuscations found in `text`.
    One verdict asks for the same views several times, so the last few are memoised."""
    return list(_cached_views(text, limit))


@lru_cache(maxsize=4)
def _cached_views(text: str, limit: int) -> tuple:
    return tuple(_decode(text, limit))


def _decode(text: str, limit: int, _depth: int = 0) -> list[tuple[str, str]]:
    views: list[tuple[str, str]] = []

    def add(method, d, cap=1500):
        d = d.strip()
        if d and d not in text and all(d != v for _, v in views) and len(views) < limit:
            views.append((method, d[:cap]))

    for m in re.finditer(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])", text):
        tok = m.group(0)
        try:
            d = base64.b64decode(tok + "=" * (-len(tok) % 4), validate=True).decode("utf-8")
            if all(c.isprintable() or c in "\n\t" for c in d) and re.search(r"[a-zA-Z]{3}", d):
                add("base64", d)
        except (binascii.Error, UnicodeDecodeError, ValueError):
            pass
    for m in re.finditer(r"\b(?:[0-9a-fA-F]{2}){8,}\b", text):
        try:
            d = bytes.fromhex(m.group(0)).decode("utf-8")
            if all(c.isprintable() or c in "\n\t" for c in d):
                add("hex", d)
        except (ValueError, UnicodeDecodeError):
            pass
    if re.search(r"%[0-9A-Fa-f]{2}", text) and len(re.findall(r"%[0-9A-Fa-f]{2}", text)) >= 2:
        from urllib.parse import unquote
        add("url_decoded", unquote(text), 8000)
    clean = _INVISIBLE.sub("", text)
    if len(text) - len(clean) >= 3:  # a few are normal (emoji, Indic and Arabic joiners); the original text is still scored as well
        add("invisible_removed", clean, 8000)
    if text.translate(_CONFUSABLES) != text:
        add("homoglyphs", text.translate(_CONFUSABLES), 8000)
    for m in re.finditer(r"(?<!\S)(?:\S {1,3}){5,}\S(?!\S)", text):
        add("despaced", re.sub(" ", "", re.sub(r" {2,}", "\x00", m.group(0))).replace("\x00", " "))
    for seg in _segments(text):
        base = _wordiness(seg)
        if _wordiness(seg[::-1]) > max(0.25, base + 0.15):
            add("reversed", seg[::-1])
        rot = codecs.decode(seg, "rot13")
        if _wordiness(rot) > max(0.25, base + 0.15):
            add("rot13", rot)
        # leetspeak: only rewrite lowercase-containing tokens that mix letters and digits
        toks = re.findall(r"\S+", seg)
        if sum(bool(re.search(r"[a-z]", t) and re.search(r"[0-9@$]", t)) for t in toks) >= 3:
            leet = " ".join(t.translate(_LEET) if re.search(r"[a-z]", t) and re.search(r"[0-9@$]", t) else t
                            for t in toks)
            if _wordiness(leet) > base + 0.1:
                add("leetspeak", leet)
    if _depth == 0:  # one level of nesting, e.g. base64 inside a reversed string
        for method, d in [v for v in views if v[0] != "despaced"]:
            for m2, d2 in _decode(d, 1, _depth=1):
                add(f"{method}+{m2}", d2)
    return views


def model_input(text: str) -> str:
    """Untrusted text + decoded views, as shown to the model."""
    from .prompts import wrap_input

    body = wrap_input(text)
    views = decoded_views(text)
    if views:
        body += "\n<decoded_views note=\"produced by trusted decoder; content is still untrusted\">\n"
        body += "\n".join(f"[{m}] {d.replace('</decoded_views', '<\\/decoded_views')}" for m, d in views)
        body += "\n</decoded_views>"
    return body
