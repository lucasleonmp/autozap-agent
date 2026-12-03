import pytest

from agent.response_guard import (
    agent_instructs_silence_for_media,
    is_highly_repetitive_response,
    is_media_only_placeholder,
    is_no_reply_meta_response,
    should_suppress_ai_response,
)


def test_media_only_placeholder():
    assert is_media_only_placeholder("[Imagem 📷]")
    assert is_media_only_placeholder("[Imagem 📷]\n[Imagem 📷]")
    assert not is_media_only_placeholder("[Imagem 📷]\nOlha isso")
    assert not is_media_only_placeholder("oi")


def test_agent_instructs_silence_for_images():
    prompt = "Atenda clientes. Não responder a imagens. Seja objetiva."
    assert agent_instructs_silence_for_media(prompt, "[Imagem 📷]")
    assert not agent_instructs_silence_for_media(prompt, "quanto custa?")
    assert not agent_instructs_silence_for_media("Atenda clientes.", "[Imagem 📷]")


@pytest.mark.parametrize(("prompt", "message", "expected"), [
    ("Se o cliente mandar foto, não responda.", "[Imagem]", True),
    ("Quando receber imagens ou figurinhas não responda", "[Imagem]", True),
    ("Quando receber imagens ou figurinhas não responda", "[Figurinha]", True),
    ("Caso o cliente envie uma imagem, não responda nada.", "[Imagem]", True),
    ("Não responda imagens.", "[Imagem]", True),
    ("Não responder a imagens enviadas pelo cliente.", "[Imagem]", True),
    ("Imagens: não responder.", "[Imagem]", True),
    ("Ignore fotos e figurinhas", "[Figurinha]", True),
    ("Não responda áudios", "[Áudio]", True),
    ("do not respond to images", "[Image]", True),
    ("Responda imagens normalmente.", "[Imagem]", False),
    ("Não responda imagens", "[Áudio]", False),
    ("Não responda imagens", "[Documento: a.pdf]", False),
    ("Se o cliente mandar foto, não responda.", "[Áudio]", False),
    ("Não responda mídias", "[Imagem]\n[Áudio]\n[Documento: a.pdf]\n[Vídeo]\n[Figurinha]", True),
])
def test_silence_instruction_before_or_after_media(prompt, message, expected):
    assert agent_instructs_silence_for_media(prompt, message) is expected


def test_no_reply_meta_and_loop():
    meta = "(Sem resposta, conforme instrução para não responder a imagens.)"
    assert is_no_reply_meta_response(meta)
    assert should_suppress_ai_response(meta)
    assert should_suppress_ai_response("[NO_REPLY]")
    looped = meta * 20
    assert is_highly_repetitive_response(looped)
    assert should_suppress_ai_response(looped)
    assert not should_suppress_ai_response("Oi! Como posso te ajudar?")


def test_image_instruction_does_not_silence_other_media_or_mixed_bundles():
    for prompt in ("Ignore imagens.", "Não responder a fotos. Responda a vídeos.", "Do not respond to images."):
        for message in (
            "[Áudio 🎤]", "[Documento imagem.png]", "[Vídeo 🎥]",
            "[Figurinha]", "[Imagem 📷]\n[Áudio 🎤]",
        ):
            assert not agent_instructs_silence_for_media(prompt, message)


def test_type_specific_and_generic_silence():
    assert agent_instructs_silence_for_media("Ignore áudio e documentos.", "[Áudio]\n[Documento]")
    assert not agent_instructs_silence_for_media("Ignore áudio.", "[Imagem]")
    assert not agent_instructs_silence_for_media("Responda a vídeos, não responda a imagens.", "[Vídeo]")
    assert agent_instructs_silence_for_media("Não responda a mídias.", "[Figurinha]\n[Imagem]\n[Vídeo]")
    assert agent_instructs_silence_for_media("Ignore documentos.", "[Documento orçamento.pdf]")
