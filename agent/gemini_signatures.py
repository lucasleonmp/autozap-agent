"""
Assinaturas de pensamento (thought signatures) do Gemini 3.

Os modelos Gemini 3 (inclusive o gemini-2.5-flash, que o Google passou a
redirecionar para o gemini-3.5-flash-lite) devolvem uma assinatura junto de
cada chamada de ferramenta. A conversa só pode continuar depois da
ferramenta se essa assinatura voltar no pedido seguinte. Sem ela, o Google
responde 400 ("Function call is missing a thought_signature").

O langchain-google-genai 2.x descarta essas assinaturas. Este módulo:
1. guarda as assinaturas da resposta em `additional_kwargs` da AIMessage;
2. devolve as assinaturas no pedido seguinte. Quando uma assinatura
   não existe (histórico antigo, outro modelo), usa o valor que o Google
   documenta para pular a checagem.
"""

import base64
import logging

from langchain_core.messages import AIMessage
from langchain_google_genai import chat_models as _chat_models


logger = logging.getLogger(__name__)

SIGNATURES_KEY = "__gemini_thought_signatures"
# Valor documentado pelo Google para chamadas sem assinatura original:
# https://ai.google.dev/gemini-api/docs/thought-signatures
SKIP_SIGNATURE = b"skip_thought_signature_validator"


def _function_call_parts(content):
    for part in content.parts:
        function_call = getattr(part, "function_call", None)
        if function_call is not None and function_call.name:
            yield part


def _install_response_hook() -> None:
    original = _chat_models._response_to_result
    if getattr(original, "_autozap_signatures", False):
        return

    def response_to_result(response, *args, **kwargs):
        result = original(response, *args, **kwargs)
        try:
            for candidate, generation in zip(response.candidates, result.generations):
                signatures = [
                    base64.b64encode(bytes(part.thought_signature or b"")).decode()
                    for part in _function_call_parts(candidate.content)
                ]
                message = getattr(generation, "message", None)
                if signatures and isinstance(message, AIMessage):
                    message.additional_kwargs[SIGNATURES_KEY] = signatures
        except Exception as exc:  # nunca derrubar a resposta por causa disso
            logger.warning("Assinaturas do Gemini não guardadas (%s)", type(exc).__name__)
        return result

    response_to_result._autozap_signatures = True
    _chat_models._response_to_result = response_to_result


def apply_thought_signatures(request, messages) -> None:
    """Coloca nas chamadas de ferramenta do pedido as assinaturas guardadas."""
    saved: list[bytes] = []
    for message in messages:
        if not isinstance(message, AIMessage) or not message.tool_calls:
            continue
        stored = message.additional_kwargs.get(SIGNATURES_KEY) or []
        for index in range(len(message.tool_calls)):
            encoded = stored[index] if index < len(stored) else ""
            saved.append(base64.b64decode(encoded) if encoded else b"")

    position = 0
    for content in request.contents:
        for part in _function_call_parts(content):
            signature = saved[position] if position < len(saved) else b""
            position += 1
            if not part.thought_signature:
                part.thought_signature = signature or SKIP_SIGNATURE


_install_response_hook()
