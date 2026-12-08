"""
============================================
Agent Graph - LangChain Agent with Memory & Tools
============================================
O cérebro do agente. Orquestra memória, RAG e ferramentas
em um loop de raciocínio (ReAct pattern).
"""

import asyncio
import logging
import os
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import SystemMessage, HumanMessage
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from supabase import Client

from .database import get_supabase, run_sync_db
from .gemini_signatures import apply_thought_signatures
from .llm_text import message_text
from .memory import MemoryManager
from .rag import RAGEngine
from .usage import UsageCallback
from .tools import create_tools
from .prompts import build_system_prompt
from .response_guard import agent_instructs_silence_for_media, should_suppress_ai_response


logger = logging.getLogger(__name__)
# The Edge retry joins the same in-flight turn: two 9 s waits plus backoff.
# Reserve the end of that window for the fallback and memory persistence.
EXECUTOR_DEADLINE_SECONDS = 14.0
FALLBACK_DEADLINE_SECONDS = 16.5
WRITE_TOOLS = {
    "schedule_appointment", "cancel_reschedule", "send_quote", "manage_quote_status",
    "request_price_change", "send_payment_link", "create_followup_task",
    "transfer_to_human", "create_update_lead", "register_note",
    "create_stay_reservation", "manage_stay_reservation", "request_ride", "cancel_ride",
}


class ModelDeadlineExceeded(RuntimeError):
    """A geração excedeu seu prazo antes de o executor concluir o turno."""


class DeadlineGemini(ChatGoogleGenerativeAI):
    def _prepare_request(self, messages, *args, **kwargs):
        request = super()._prepare_request(messages, *args, **kwargs)
        apply_thought_signatures(request, messages)
        return request

    async def _agenerate(self, *args, **kwargs):
        # The Google RPC can retry internally. Bound generation plus that backoff.
        try:
            async with asyncio.timeout(self.timeout):
                return await super()._agenerate(*args, **kwargs)
        except TimeoutError as exc:
            # AgentExecutor consumes TimeoutError as its own early stop.
            raise ModelDeadlineExceeded("Gemini generation deadline exceeded") from exc


class ToolExecutionTracker(BaseCallbackHandler):
    # A tool can write before raising or timing out, so record its start.
    run_inline = True

    def __init__(self):
        self.names: list[str] = []
        self.may_have_written = False

    def on_tool_start(self, serialized, input_str, *, inputs=None, **kwargs) -> None:
        name = serialized.get("name")
        if name:
            self.names.append(name)
        if name == "manage_stay_reservation" and (inputs or {}).get("action") == "list":
            return
        if name in WRITE_TOOLS:
            self.may_have_written = True


class AutozapAgent:
    """Agente principal do Autozap com memória, RAG e ferramentas."""

    def __init__(
        self,
        ai_api_key: str | None = None,
        ai_model: str | None = None,
        supabase: Client | None = None,
    ):
        if supabase is None:
            supabase = get_supabase()
        self.supabase = supabase

        # AI keys: request > env var > error
        resolved_key = (ai_api_key or os.environ.get("AI_API_KEY", "")).strip()
        resolved_model = (ai_model or os.environ.get("AI_MODEL", "gemini-2.5-flash")).strip()
        for prefix in ("models/", "google/"):
            if resolved_model.startswith(prefix):
                resolved_model = resolved_model[len(prefix):]
                break

        if not re.fullmatch(r"gemini-[A-Za-z0-9][A-Za-z0-9.-]*", resolved_model):
            raise ValueError("AI_MODEL must be a Gemini model for the Google provider")

        if not resolved_key:
            raise ValueError("AI_API_KEY must be provided via request or environment variable")

        if resolved_key.startswith("sk-"):
            raise ValueError("AI_API_KEY must be a Google credential")

        # Keep one LangChain attempt per generation. The per-call deadline also
        # bounds any SDK backoff, and the turn deadline bounds multiple calls.
        self.llm = DeadlineGemini(
            model=resolved_model,
            google_api_key=resolved_key,
            temperature=0.3,
            max_output_tokens=800,
            convert_system_message_to_human=False,
            timeout=8.0,
            max_retries=1,
        )

        # LLM leve para tarefas internas (resumos, extração)
        self.llm_lite = DeadlineGemini(
            model="gemini-2.5-flash-lite",
            google_api_key=resolved_key,
            temperature=0.1,
            max_output_tokens=300,
            timeout=4.0,
            max_retries=1,
        )

        self.memory_manager = MemoryManager(self.supabase)

        # OpenAI key for embeddings (RAG) — separate from Gemini LLM key
        openai_key = os.environ.get("OPENAI_API_KEY")
        self.rag_engine = RAGEngine(self.supabase, openai_key)

    async def process(
        self,
        lead_id: str,
        workspace_id: str,
        message: str,
        agent_config: dict,
        instance_id: str | None = None,
        chat_id: str | None = None,
        edge_knowledge_context: str | None = None,
        lead_name: str | None = None,
    ) -> dict:
        """Processa uma mensagem e retorna a resposta do agente."""
        async with MemoryManager.turn_lock(workspace_id, lead_id):
            return await self._process_turn(
                lead_id, workspace_id, message, agent_config, instance_id,
                chat_id, edge_knowledge_context, lead_name,
            )

    async def _process_turn(
        self,
        lead_id: str,
        workspace_id: str,
        message: str,
        agent_config: dict,
        instance_id: str | None,
        chat_id: str | None,
        edge_knowledge_context: str | None,
        lead_name: str | None,
    ) -> dict:
        turn_started = asyncio.get_running_loop().time()
        usage_callback = UsageCallback(self.supabase, workspace_id)
        llm_lite = self.llm_lite.with_config({"callbacks": [usage_callback]})

        # 1. CARREGAR MEMÓRIA
        memory = await self.memory_manager.load(lead_id, workspace_id)

        # 1b. SINCRONIZAR mensagens perdidas (hands-on / pausa)
        memory = await self.memory_manager.sync_missed_messages(lead_id, workspace_id, memory, message)

        # Checar se AI está pausada
        if memory.get("ai_paused"):
            return {"response": None, "status": "ai_paused"}

        # Deterministic silence: custom instructions say not to reply to this media
        if agent_instructs_silence_for_media(agent_config.get("system_prompt"), message):
            logger.debug("Resposta a mídia omitida por instrução do agente")
            return {"response": None, "status": "no_reply"}

        # The Edge Function already searched the KB and may include external catalog data.
        knowledge_context = edge_knowledge_context or ""
        if not knowledge_context:
            try:
                knowledge_context = await self.rag_engine.search(
                    workspace_id=workspace_id,
                    query=message,
                    agent_id=agent_config.get("id"),
                    llm=llm_lite,
                )
            except Exception as exc:
                logger.warning("Falha na busca da base de conhecimento (%s)", type(exc).__name__)

        # 3. CONSTRUIR PROMPT DINÂMICO
        # Registry construction checks entitlements. AgentExecutor already runs
        # synchronous @tool bodies in an executor via BaseTool._arun.
        tools = await run_sync_db(
            create_tools, self.supabase, workspace_id, lead_id,
            instance_id=instance_id, enabled_tools=agent_config.get("enabled_tools"),
        )
        memory_context = self.memory_manager.format_for_prompt(memory)
        is_returning = len(memory.get("history", [])) > 0

        system_prompt = build_system_prompt(
            agent_config={**agent_config, "enabled_tools": [tool.name for tool in tools]},
            memory_context=memory_context,
            knowledge_context=knowledge_context,
            lead_name=lead_name,
            is_returning=is_returning,
        )

        # 4. MONTAR AGENTE COM LANGCHAIN
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])

        agent = create_tool_calling_agent(self.llm, tools, prompt)
        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=False,
            max_iterations=5,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
            # The HTTP response is buffered. Plan via ainvoke so every
            # generation goes through DeadlineGemini._agenerate.
            stream_runnable=False,
        )

        # Preparar histórico de chat para LangChain
        chat_history = self.memory_manager.get_chat_messages(memory, limit=20)

        # 6. EXECUTAR AGENTE
        tracker = ToolExecutionTracker()
        try:
            async with asyncio.timeout_at(turn_started + EXECUTOR_DEADLINE_SECONDS):
                result = await executor.ainvoke({
                    "input": message,
                    "chat_history": chat_history,
                }, config={"callbacks": [usage_callback, tracker]})

            ai_response = message_text(result["output"])
            tools_used = [step[0].tool for step in result.get("intermediate_steps", [])]
        except Exception as exc:
            logger.warning("Falha ao executar agente (%s)", type(exc).__name__)
            tools_used = tracker.names
            if tracker.may_have_written:
                ai_response = "Recebi sua solicitação, mas não consegui verificar o resultado agora."
            else:
                async with asyncio.timeout_at(turn_started + FALLBACK_DEADLINE_SECONDS):
                    ai_response = await self._fallback_response(
                        system_prompt, chat_history, message, usage_callback
                    )

        # 7. Converter markdown para WhatsApp
        final_response = self._convert_to_whatsapp(ai_response)

        # 7b. Never deliver meta "I'm not replying" or looped garbage
        if should_suppress_ai_response(final_response):
            logger.debug("Resposta suprimida pela validação de saída")
            return {"response": None, "status": "no_reply", "tools_used": tools_used}

        # 8. SALVAR MEMÓRIA
        new_messages = [
            {"role": "user", "content": message},
            {"role": "assistant", "content": final_response},
        ]
        needs_compression = False
        try:
            needs_compression = await self.memory_manager.save(
                lead_id=lead_id,
                workspace_id=workspace_id,
                chat_id=chat_id or lead_id,
                new_messages=new_messages,
                current_memory=memory,
            )
        except Exception as exc:
            if not tracker.may_have_written:
                raise
            # A memory failure must not invite an HTTP retry of completed writes.
            logger.warning("Falha ao salvar memória após uso de ferramenta (%s)", type(exc).__name__)

        response = {
            "response": final_response,
            "status": "success",
            "tools_used": tools_used,
        }
        if needs_compression:
            self.memory_manager.schedule_compression(lead_id, workspace_id, llm_lite)
        return response

    async def _fallback_response(
        self, system_prompt: str, chat_history: list, message: str, usage_callback=None
    ) -> str:
        """Resposta direta sem ferramentas (fallback de segurança)."""
        messages = [SystemMessage(content=system_prompt)]
        messages.extend(chat_history[-10:])
        messages.append(HumanMessage(content=message))

        response = await self.llm.ainvoke(messages, config={"callbacks": [usage_callback]} if usage_callback else None)
        return message_text(response.content)

    @staticmethod
    def _convert_to_whatsapp(text: str) -> str:
        """Converte markdown para formatação WhatsApp."""
        if not text:
            return text

        import re

        result = text
        # **bold** → *bold*
        result = re.sub(r"\*\*(.+?)\*\*", r"*\1*", result)
        # __italic__ → _italic_
        result = re.sub(r"__(.+?)__", r"_\1_", result)
        # ### Header → *Header*
        result = re.sub(r"^#{1,3}\s+(.+)$", r"*\1*", result, flags=re.MULTILINE)
        # Remove code block markers
        result = re.sub(r"```[\w]*\n?", "", result)

        return result.strip()
