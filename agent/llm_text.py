"""Texto de uma resposta do modelo.

Os modelos Gemini 3 às vezes devolvem a resposta em várias partes. O
langchain-google-genai 2.x entrega isso como lista (pedaços de texto e
blocos como {"type": "thinking"}), não como uma string.
"""


def message_text(content) -> str:
    """Junta as partes de texto de `content`. Ignora pensamento e outros blocos."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                pieces.append(str(item.get("text") or ""))
        return "".join(pieces)
    return str(content)
