"""
Guards against AI "silence narration" and looped output.

When a customer instructs the agent not to reply to images/media, models often
emit meta text like "(Sem resposta, conforme instrução...)" — sometimes looped.
That must never be delivered to WhatsApp.
"""

from __future__ import annotations

import re

MEDIA_TERMS = {
    "image": r"imagem|imagens|images?|fotos?|photos?",
    "audio": r"[áa]udios?",
    "video": r"v[íi]deos?",
    "sticker": r"stickers?|figurinhas?",
    "document": r"documentos?|documents?|arquivos?|files?",
    "media": r"m[íi]dias?|media",
}
MEDIA_TARGET = "|".join(f"(?P<{kind}>{terms})" for kind, terms in MEDIA_TERMS.items())
MEDIA_PLACEHOLDER_RE = re.compile(rf"^\[(?:{MEDIA_TARGET})\b[^\]]*\]$", re.IGNORECASE)

NO_REPLY_TOKEN_RE = re.compile(r"^\[NO_REPLY\]$", re.IGNORECASE)

SILENCE_META_RE = re.compile(
    r"\(?\s*sem\s+resposta\b|"
    r"conforme\s+instru[cç][aã]o.{0,80}n[aã]o\s+responder|"
    r"n[aã]o\s+(vou|devo|posso|irei)\s+responder.{0,40}"
    r"(imagem|image|m[íi]dia|media|áudio|audio|v[íi]deo|video|sticker)",
    re.IGNORECASE | re.DOTALL,
)

SILENCE_VERB_RE = re.compile(
    r"\b(?:n[aã]o\s+respon(?:der|da|de)|ignor(?:e|ar)|skip|(?:do\s+not|never)\s+respond)\b",
    re.IGNORECASE,
)
SILENCE_TARGET_RE = re.compile(
    rf"[^.!?;\n]{{0,40}}?\b(?:{MEDIA_TARGET})\b",
    re.IGNORECASE,
)
SILENCE_LIST_RE = re.compile(
    rf"\s*(?:[,/]|\be\b|\bou\b|\band\b|\bor\b)\s*(?:{MEDIA_TARGET})\b",
    re.IGNORECASE,
)
SILENCE_REVERSED_RE = re.compile(
    rf"\b(?:{MEDIA_TARGET})\b(?=[^.!?;\n]*\Z)",
    re.IGNORECASE,
)

REPEATED_CHUNK_RE = re.compile(r"^(.{12,160}?)\1{2,}", re.DOTALL)
PHRASE_CHUNK_RE = re.compile(r"\([^)]{10,120}\)|[^.!?\n]{15,120}")


def is_media_only_placeholder(content: str | None) -> bool:
    if not content or not content.strip():
        return False
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return False
    return all(MEDIA_PLACEHOLDER_RE.match(line) for line in lines)


def agent_instructs_silence_for_media(system_prompt: str | None, message_content: str) -> bool:
    if not system_prompt or not is_media_only_placeholder(message_content):
        return False

    kinds = set()
    for verb in SILENCE_VERB_RE.finditer(system_prompt):
        target = SILENCE_TARGET_RE.match(system_prompt, verb.end())
        if target is None:
            # An explicit target after the verb takes precedence over preceding context.
            start = max(0, verb.start() - 60)
            kinds.update(
                match.lastgroup
                for match in SILENCE_REVERSED_RE.finditer(system_prompt, start, verb.start())
            )
            continue
        kinds.add(target.lastgroup)
        pos = target.end()
        while item := SILENCE_LIST_RE.match(system_prompt, pos):
            kinds.add(item.lastgroup)
            pos = item.end()

    # A bundled message is silent only if all its media types are covered.
    return "media" in kinds or all(
        MEDIA_PLACEHOLDER_RE.match(line.strip()).lastgroup in kinds
        for line in message_content.splitlines() if line.strip()
    )


def is_no_reply_meta_response(text: str | None) -> bool:
    if not text or not text.strip():
        return True
    t = text.strip()
    if NO_REPLY_TOKEN_RE.match(t):
        return True
    if SILENCE_META_RE.search(t):
        return True
    return False


def is_highly_repetitive_response(text: str | None) -> bool:
    if not text:
        return False
    t = text.strip()
    if len(t) < 60:
        return False
    if REPEATED_CHUNK_RE.match(t):
        return True
    counts: dict[str, int] = {}
    for raw in PHRASE_CHUNK_RE.findall(t):
        key = raw.strip().lower()
        if len(key) < 12:
            continue
        counts[key] = counts.get(key, 0) + 1
        if counts[key] >= 4:
            return True
    return False


def should_suppress_ai_response(text: str | None) -> bool:
    if not text or not text.strip():
        return True
    if is_no_reply_meta_response(text):
        return True
    if is_highly_repetitive_response(text):
        return True
    return False
