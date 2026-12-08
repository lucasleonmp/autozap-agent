import pytest

from agent.graph import AutozapAgent
from agent.llm_text import message_text


@pytest.mark.parametrize("content, expected", [
    ("Olá", "Olá"),
    (None, ""),
    (["Obrigada pelas informações, Carlos.", " Já passei seu contato."],
     "Obrigada pelas informações, Carlos. Já passei seu contato."),
    (["Per", "feito"], "Perfeito"),
    ([{"type": "thinking", "thinking": "pensando"}, {"type": "text", "text": "Oi"}, " Carlos"], "Oi Carlos"),
    ([], ""),
])
def test_message_text_joins_only_text(content, expected):
    assert message_text(content) == expected


def test_split_reply_reaches_whatsapp_as_text():
    text = message_text(["**Perfeito**, Carlos.", " Já passei seu contato."])
    assert AutozapAgent._convert_to_whatsapp(text) == "*Perfeito*, Carlos. Já passei seu contato."
