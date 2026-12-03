"""
============================================
Memory Manager - Long-term & Short-term Memory
============================================
Prioridade #1: Resolver o esquecimento do agente.

Três camadas de memória:
1. Buffer (curto prazo): Últimas 20 mensagens
2. Resumo (médio prazo): Resumo comprimido do histórico
3. Perfil Semântico (longo prazo): Fatos persistentes sobre o lead
"""

import asyncio
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from weakref import WeakValueDictionary
from supabase import Client
from langchain_core.messages import HumanMessage, AIMessage


logger = logging.getLogger(__name__)
_turn_locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = WeakValueDictionary()
SYNC_PAGE_SIZE = 30
MAX_SYNC_MESSAGES = 50


class MemoryManager:
    """Gerencia memória de curto, médio e longo prazo para cada lead."""

    def __init__(self, supabase: Client):
        self.supabase = supabase

    @staticmethod
    def turn_lock(workspace_id: str, lead_id: str) -> asyncio.Lock:
        # Shared by all agent instances in the worker, including different model configs.
        return _turn_locks.setdefault((workspace_id, lead_id), asyncio.Lock())

    async def load(self, lead_id: str, workspace_id: str) -> dict:
        """Carrega todas as camadas de memória de um lead."""
        result = (
            self.supabase.table("chat_memory")
            .select("id, conversation_history, conversation_summary, context_flags, lead_profile, last_interaction, active_agent_id, ai_paused")
            .eq("lead_id", lead_id)
            .eq("workspace_id", workspace_id)
            .maybe_single()
            .execute()
        )

        # NOTE: with supabase-py/postgrest, `.maybe_single().execute()` returns
        # None (not a response with data=None) when there are 0 rows. Guarding
        # only `result.data` raised `'NoneType' object has no attribute 'data'`,
        # crashing every first-message conversation and forcing the Edge Function
        # to fall back to the legacy engine (no tools).
        if not result or not result.data:
            return {
                "id": None,
                "history": [],
                "summary": None,
                "context_flags": {},
                "lead_profile": {},
                "ai_paused": False,
                "last_interaction": None,
                "active_agent_id": None,
            }

        data = result.data
        return {
            "id": data.get("id"),
            "history": data.get("conversation_history", []),
            "summary": data.get("conversation_summary"),
            "context_flags": data.get("context_flags", {}),
            "lead_profile": data.get("lead_profile", {}),
            # Read ai_paused from direct column first (set by frontend toggle),
            # then fallback to context_flags for backward compatibility (set by agent tools)
            "ai_paused": data.get("ai_paused") or data.get("context_flags", {}).get("ai_paused", False),
            "last_interaction": data.get("last_interaction"),
            "active_agent_id": data.get("active_agent_id"),
        }

    async def sync_missed_messages(
        self, lead_id: str, workspace_id: str, memory: dict, message: str | None = None,
    ) -> dict:
        """Sincroniza as mensagens recentes que ficaram fora da memória."""
        last_interaction = memory.get("last_interaction")
        if not last_interaction:
            return memory

        history = memory.get("history") or []
        previous_replies: Counter[str] = Counter()
        for item in reversed(history):
            if item.get("role") != "assistant":
                break
            content = item.get("content")
            if isinstance(content, str):
                previous_replies[content] += 1

        missed = []
        cursor = None
        sync_limit = MAX_SYNC_MESSAGES + 1 + previous_replies.total()
        try:
            while len(missed) < sync_limit:
                query = (
                    self.supabase.table("messages")
                    .select("id, content, direction, created_at")
                    .eq("workspace_id", workspace_id)
                    .eq("lead_id", lead_id)
                    .gt("created_at", last_interaction)
                    .in_("direction", ["inbound", "outbound", "outbound_manual"])
                    .order("created_at", desc=True)
                    .order("id", desc=True)
                    .limit(SYNC_PAGE_SIZE)
                )
                if cursor:
                    timestamp, row_id = cursor
                    query = query.or_(
                        f"created_at.lt.{timestamp},and(created_at.eq.{timestamp},id.lt.{row_id})"
                    )
                rows = query.execute().data or []
                for row in rows:
                    content = row.get("content")
                    if isinstance(content, str) and content.strip():
                        missed.append((row["direction"], content))
                if len(rows) < SYNC_PAGE_SIZE:
                    break
                cursor = (rows[-1]["created_at"], rows[-1]["id"])
        except Exception as exc:
            logger.warning("Falha ao sincronizar mensagens (%s)", type(exc).__name__)
            return memory

        missed.reverse()
        if missed and missed[-1] == ("inbound", message):
            missed.pop()  # The current turn is appended separately.

        # The outbound provider can persist the previous reply after last_interaction.
        synced = []
        for direction, content in missed:
            if direction == "outbound" and previous_replies[content] > 0:
                previous_replies[content] -= 1
                continue
            role = "user" if direction == "inbound" else "assistant"
            synced.append({"role": role, "content": content})
        synced = synced[-MAX_SYNC_MESSAGES:]
        return {**memory, "history": [*history, *synced], "synced_messages": synced}

    async def save(
        self,
        lead_id: str,
        workspace_id: str,
        new_messages: list[dict],
        current_memory: dict,
        chat_id: str | None = None,
        llm=None,
    ):
        """Acrescenta o turno à memória mais recente, sob a trava do lead."""
        message = new_messages[0]["content"] if new_messages else None
        latest = await self.load(lead_id, workspace_id)

        async def append_to(memory):
            missed = current_memory.get("synced_messages", [])
            prior_history = current_memory.get("history") or []
            if missed:
                prior_history = prior_history[:-len(missed)]
            if (
                memory["last_interaction"] != current_memory.get("last_interaction")
                or (memory.get("history") or []) != prior_history
            ):
                synced = await self.sync_missed_messages(lead_id, workspace_id, memory, message)
                missed = synced.get("synced_messages", [])
            return [*(memory.get("history") or []), *missed, *new_messages]

        history = await append_to(latest)
        summary = latest.get("summary")
        lead_profile = latest.get("lead_profile") or {}

        if len(history) > 20 and llm:
            try:
                compressed = await self._compress_history(history[:10], summary, llm)
                new_facts = await self._extract_lead_facts(history[:10], lead_profile, llm)
            except Exception as exc:
                logger.warning("Falha ao comprimir memória (%s)", type(exc).__name__)
            else:
                summary = compressed
                lead_profile = {**lead_profile, **new_facts}
                history = history[10:]

            # The model calls can yield while other writers update the same row.
            refreshed = await self.load(lead_id, workspace_id)
            if refreshed != latest:
                latest = refreshed
                history = await append_to(latest)
                summary = latest.get("summary")
                lead_profile = latest.get("lead_profile") or {}

        update_data = {
            "conversation_history": history,
            "conversation_summary": summary,
            "lead_profile": lead_profile,
            "last_interaction": datetime.now(timezone.utc).isoformat(),
        }

        if latest["id"]:
            (
                self.supabase.table("chat_memory").update(update_data)
                .eq("id", latest["id"])
                .eq("workspace_id", workspace_id)
                .eq("lead_id", lead_id)
                .execute()
            )
        else:
            update_data["lead_id"] = lead_id
            update_data["workspace_id"] = workspace_id
            update_data["chat_id"] = chat_id or lead_id
            self.supabase.table("chat_memory").insert(update_data).execute()

    async def _compress_history(
        self, messages: list[dict], previous_summary: str | None, llm
    ) -> str:
        """Comprime histórico antigo em um resumo conciso."""
        formatted = "\n".join(
            f"{m.get('role', 'unknown')}: {m.get('content', '')}" for m in messages
        )

        prompt = f"""Tarefa: Resumir a conversa abaixo mantendo TODOS os fatos importantes.
Resumo anterior: {previous_summary or 'Nenhum'}

Novas mensagens:
{formatted}

Instruções:
- Crie um resumo de no máximo 5 linhas.
- MANTENHA: nomes, datas, produtos, preferências, preços mencionados, decisões tomadas.
- IGNORE: saudações, "obrigado", "ok", conversa fiada.
- Retorne APENAS o texto do resumo."""

        response = await llm.ainvoke([HumanMessage(content=prompt)])
        if not isinstance(response.content, str) or not response.content.strip():
            raise ValueError("Conversation summary must be non-empty text")
        return response.content

    async def _extract_lead_facts(
        self, messages: list[dict], existing_profile: dict, llm
    ) -> dict:
        """Extrai fatos persistentes sobre o lead (memória de longo prazo)."""
        formatted = "\n".join(
            f"{m.get('role', 'unknown')}: {m.get('content', '')}" for m in messages
        )

        existing_str = "\n".join(f"- {k}: {v}" for k, v in existing_profile.items()) if existing_profile else "Nenhum"

        prompt = f"""Analise as mensagens abaixo e extraia FATOS NOVOS sobre o cliente.

Perfil existente:
{existing_str}

Mensagens:
{formatted}

Retorne um JSON com APENAS fatos NOVOS ou ATUALIZADOS. Exemplos de campos:
- "nome": nome do cliente
- "preferencia_horario": "manhã", "tarde", "noite"
- "produtos_interesse": ["produto A", "produto B"]
- "tom_preferido": "informal", "formal"
- "observacoes": "viaja dia 15", "tem urgência"
- "data_aniversario": se mencionada
- "empresa": se mencionada

Se não houver fatos novos, retorne {{}}
Retorne APENAS o JSON, sem explicações."""

        response = await llm.ainvoke([HumanMessage(content=prompt)])
        content = response.content.strip()
        # Limpa possíveis markdown code blocks.
        facts = json.loads(content.replace("```json", "").replace("```", "").strip())
        if not isinstance(facts, dict):
            raise ValueError("Lead facts must be a JSON object")
        return facts

    def format_for_prompt(self, memory: dict) -> str:
        """Formata a memória para inserção no system prompt."""
        parts = []

        if memory.get("summary"):
            parts.append(f"[📝 CONTEXTO ANTERIOR]\n{memory['summary']}")

        if memory.get("lead_profile"):
            profile_str = "\n".join(
                f"- {k}: {v}" for k, v in memory["lead_profile"].items()
            )
            parts.append(f"[👤 PERFIL DO CLIENTE]\n{profile_str}")

        return "\n\n".join(parts)

    def get_chat_messages(self, memory: dict, limit: int = 20) -> list:
        """Converte histórico em objetos LangChain Message."""
        messages = []
        history = memory.get("history", [])[-limit:]

        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))

        return messages
