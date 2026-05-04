"""Sync Langfuse credentials from Settings into os.environ for get_client()."""

from __future__ import annotations

import os

from config import Settings


def sync_langfuse_env(settings: Settings) -> None:
    pk = settings.langfuse_public_key
    sk = settings.langfuse_secret_key
    if pk:
        os.environ["LANGFUSE_PUBLIC_KEY"] = pk.get_secret_value()
    if sk:
        os.environ["LANGFUSE_SECRET_KEY"] = sk.get_secret_value()
    if settings.langfuse_base_url:
        os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_base_url
        # Older docs / SDK paths use LANGFUSE_HOST; set both for compatibility.
        os.environ["LANGFUSE_HOST"] = settings.langfuse_base_url


def langfuse_configured(settings: Settings) -> bool:
    return bool(
        settings.langfuse_public_key
        and settings.langfuse_secret_key
        and settings.langfuse_base_url
    )
