"""Shared synchronous Supabase client and its async request bridge."""

import asyncio
import os
from functools import lru_cache

import httpx
from supabase import Client, ClientOptions, create_client


@lru_cache(maxsize=1)
def get_supabase() -> Client:
    options = ClientOptions(
        postgrest_client_timeout=httpx.Timeout(1.5, connect=1.0, pool=1.0),
    )
    # Older supported releases predate PostgREST client-side retries.
    if hasattr(options, "postgrest_client_retry"):
        options.postgrest_client_retry = False
    client = create_client(
        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SERVICE_ROLE_KEY"], options=options,
    )
    # Initialize the shared HTTP pool before handing the client to multiple threads.
    _ = client.postgrest
    return client


async def run_sync_db(call, /, *args, **kwargs):
    return await asyncio.to_thread(call, *args, **kwargs)
