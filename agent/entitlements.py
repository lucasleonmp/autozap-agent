import logging

from supabase import Client


logger = logging.getLogger(__name__)


def _subscription(supabase: Client, workspace_id: str, addon: str) -> dict | None:
    rows = (
        supabase.table("subscriptions")
        .select(f"{addon}, plan_type")
        .eq("workspace_id", workspace_id)
        .limit(1)
        .execute()
    ).data
    return rows[0] if rows else None


def workspace_has_addon(supabase: Client, workspace_id: str, addon: str) -> bool:
    """Consulta o add-on local ou a assinatura do principal em sub-workspaces."""
    try:
        sub = _subscription(supabase, workspace_id, addon)
        if sub is None:
            workspaces = (
                supabase.table("workspaces")
                .select("owner_id")
                .eq("id", workspace_id)
                .limit(1)
                .execute()
            ).data
            owner_id = workspaces[0].get("owner_id") if workspaces else None
            if not owner_id:
                return False

            # billing-auth.ts: o workspace principal é o mais antigo do proprietário.
            billing_workspaces = (
                supabase.table("workspaces")
                .select("id")
                .eq("owner_id", owner_id)
                .order("created_at")
                .limit(1)
                .execute()
            ).data
            if not billing_workspaces or billing_workspaces[0]["id"] == workspace_id:
                return False
            sub = _subscription(supabase, billing_workspaces[0]["id"], addon)

        return sub is not None and (sub.get(addon) is True or sub.get("plan_type") == "trial")
    except Exception as exc:
        logger.warning("Falha ao consultar %s (%s)", addon, type(exc).__name__)
        return False
