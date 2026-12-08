import base64

from google.ai.generativelanguage_v1beta.types import (
    Candidate, Content, FunctionCall, GenerateContentRequest, GenerateContentResponse, Part,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import chat_models

import agent.gemini_signatures as gs
from agent.graph import DeadlineGemini


def call_part(name, signature=b""):
    return Part(function_call=FunctionCall(name=name, args={}), thought_signature=signature)


def ai_with_calls(names, signatures=None):
    message = AIMessage(content="", tool_calls=[{"name": n, "args": {}, "id": n} for n in names])
    if signatures is not None:
        message.additional_kwargs[gs.SIGNATURES_KEY] = [base64.b64encode(s).decode() for s in signatures]
    return message


def test_response_keeps_signatures_on_the_message():
    response = GenerateContentResponse(candidates=[Candidate(content=Content(role="model", parts=[
        call_part("salvar", b"sig-1"), call_part("anotar"),
    ]))])
    result = chat_models._response_to_result(response)
    stored = result.generations[0].message.additional_kwargs[gs.SIGNATURES_KEY]
    assert [base64.b64decode(s) for s in stored] == [b"sig-1", b""]


def test_request_gets_saved_signatures_in_order():
    request = GenerateContentRequest(contents=[
        Content(role="user", parts=[Part(text="oi")]),
        Content(role="model", parts=[call_part("salvar")]),
        Content(role="model", parts=[call_part("anotar"), call_part("buscar")]),
    ])
    messages = [
        HumanMessage("oi"),
        ai_with_calls(["salvar"], [b"sig-1"]),
        ToolMessage("ok", tool_call_id="salvar"),
        ai_with_calls(["anotar", "buscar"], [b"sig-2", b""]),
    ]
    gs.apply_thought_signatures(request, messages)

    parts = [p for c in request.contents for p in gs._function_call_parts(c)]
    # Chamada paralela sem assinatura própria fica vazia, como o Gemini mandou.
    assert [bytes(p.thought_signature) for p in parts] == [b"sig-1", b"sig-2", b""]


def test_model_without_signatures_keeps_the_old_request():
    request = GenerateContentRequest(contents=[Content(role="model", parts=[call_part("salvar")])])
    gs.apply_thought_signatures(request, [ai_with_calls(["salvar"], [b""])])

    assert bytes(request.contents[0].parts[0].thought_signature) == b""


def test_message_without_record_uses_the_documented_skip_value():
    request = GenerateContentRequest(contents=[Content(role="model", parts=[call_part("salvar")])])
    gs.apply_thought_signatures(request, [ai_with_calls(["salvar"])])

    assert bytes(request.contents[0].parts[0].thought_signature) == gs.SKIP_SIGNATURE


def test_text_parts_are_untouched():
    request = GenerateContentRequest(contents=[Content(role="user", parts=[Part(text="oi")])])
    gs.apply_thought_signatures(request, [HumanMessage("oi")])

    assert bytes(request.contents[0].parts[0].thought_signature) == b""


def test_deadline_gemini_request_carries_the_signature():
    llm = DeadlineGemini(model="gemini-3.5-flash-lite", google_api_key="AIza-test")
    messages = [
        HumanMessage("oi"),
        ai_with_calls(["salvar"], [b"sig-1"]),
        ToolMessage("ok", tool_call_id="salvar", name="salvar"),
    ]
    request = llm._prepare_request(messages)

    parts = [p for c in request.contents for p in gs._function_call_parts(c)]
    assert [bytes(p.thought_signature) for p in parts] == [b"sig-1"]
