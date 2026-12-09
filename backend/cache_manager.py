"""
cache_manager.py — Supabase hybrid cache for live city nutrition data.

Uses Supabase table `live_city_products` when credentials are available, with an
in-memory TTL dictionary fallback (always used as a fast local layer).

Environment variables:
    SUPABASE_URL  - Supabase project URL
    SUPABASE_KEY  - Supabase key (service/anon). Also accepts SUPABASE_ANON_KEY.

All DB operations fail silently (with a warning log) so the app never crashes
if Supabase is missing/misconfigured or the table does not exist yet.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TABLE_NAME = "live_city_products"
TTL_HOURS = 48
_MAX_MEMORY_ENTRIES = 256  # simple bounded cache

# ---------------------------------------------------------------------------
# In-memory TTL cache (fallback / fast layer)
# key -> {"updated_at": datetime, "products": list[dict], "availability_note": str, "data_source": str}
# ---------------------------------------------------------------------------

_memory_cache: dict[tuple[str, str], dict[str, Any]] = {}
_memory_lock = threading.Lock()


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _cache_key(city: str, query: str) -> tuple[str, str]:
    return (city.strip().lower(), query.strip().lower())


def _is_fresh(updated_at: datetime | None) -> bool:
    if updated_at is None:
        return False
    if updated_at.tzinfo is None:
        # Assume UTC for naive timestamps
        updated_at = updated_at.replace(tzinfo=timezone.utc)
    return _now_utc() - updated_at <= timedelta(hours=TTL_HOURS)


def _parse_dt(value: Any) -> datetime | None:
    """Parse a datetime from Supabase/ISO string or datetime."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        # Handle Z suffix
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def _memory_get(city: str, query: str) -> list[dict] | None:
    key = _cache_key(city, query)
    with _memory_lock:
        entry = _memory_cache.get(key)
        if not entry:
            return None
        if not _is_fresh(entry.get("updated_at")):
            # Expired; drop it.
            _memory_cache.pop(key, None)
            return None
        products = entry.get("products")
        return list(products) if isinstance(products, list) else None


def _memory_set(
    city: str,
    query: str,
    products: list[dict],
    *,
    data_source: str = "",
    availability_note: str = "",
    updated_at: datetime | None = None,
) -> None:
    key = _cache_key(city, query)
    with _memory_lock:
        # Simple bound: drop oldest-ish entry when over limit.
        if len(_memory_cache) >= _MAX_MEMORY_ENTRIES and key not in _memory_cache:
            try:
                oldest_key = min(
                    _memory_cache,
                    key=lambda k: _memory_cache[k].get("updated_at") or datetime.min.replace(tzinfo=timezone.utc),
                )
                _memory_cache.pop(oldest_key, None)
            except Exception:
                _memory_cache.clear()
        _memory_cache[key] = {
            "updated_at": updated_at or _now_utc(),
            "products": list(products),
            "data_source": data_source,
            "availability_note": availability_note,
        }


# ---------------------------------------------------------------------------
# Supabase client (lazy)
# ---------------------------------------------------------------------------

_supabase_client = None
_supabase_init_attempted = False
_supabase_lock = threading.Lock()


def _get_supabase_client():
    """
    Return a Supabase client if configured, else None.
    Never raises.
    """
    global _supabase_client, _supabase_init_attempted
    if _supabase_init_attempted:
        return _supabase_client

    with _supabase_lock:
        if _supabase_init_attempted:
            return _supabase_client
        _supabase_init_attempted = True
        try:
            url = os.environ.get("SUPABASE_URL", "").strip()
            # Accept SUPABASE_KEY as requested, but also support existing project names.
            key = (
                os.environ.get("SUPABASE_KEY", "").strip()
                or os.environ.get("SUPABASE_ANON_KEY", "").strip()
                or os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
            )
            if not url or not key:
                logger.info("Supabase cache disabled (SUPABASE_URL/SUPABASE_KEY not set). Using in-memory cache only.")
                _supabase_client = None
                return None

            from supabase import create_client  # imported lazily

            _supabase_client = create_client(url, key)
            return _supabase_client
        except Exception as e:
            logger.warning("Supabase cache unavailable; using in-memory cache only: %s", e)
            _supabase_client = None
            return None


def _normalize_products(products: list[dict] | None) -> list[dict]:
    if not isinstance(products, list):
        return []
    # Ensure dict items only.
    return [p for p in products if isinstance(p, dict)]


def _infer_data_source(products: list[dict]) -> str:
    sources = []
    seen = set()
    for p in products:
        src = str(p.get("data_source", "")).strip()
        if src and src.lower() not in seen:
            seen.add(src.lower())
            sources.append(src)
    return ", ".join(sources) if sources else "live"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_cached_city_products(city: str, query: str) -> list[dict]:
    """
    Return cached product records for (city, query) if fresh (< 48 hours).

    Checks local in-memory cache first, then Supabase `live_city_products`.
    Returns [] if no fresh cache exists or on any error.
    """
    city = (city or "").strip()
    query = (query or "").strip()
    if not city or not query:
        return []

    # 1) In-memory cache (fast path)
    try:
        mem = _memory_get(city, query)
        if mem is not None:
            return mem
    except Exception as e:
        logger.warning("In-memory cache read failed for city=%r query=%r: %s", city, query, e)

    # 2) Supabase cache
    client = _get_supabase_client()
    if client is None:
        return []

    try:
        # Query by city+query. Table stores the values as provided; we query exact first.
        resp = (
            client.table(TABLE_NAME)
            .select("product_json,data_source,availability_note,updated_at,city,query")
            .eq("city", city)
            .eq("query", query)
            .limit(1)
            .execute()
        )
        rows = getattr(resp, "data", None) or []
        if not rows:
            # Fallback for common case where query was stored normalized.
            resp2 = (
                client.table(TABLE_NAME)
                .select("product_json,data_source,availability_note,updated_at,city,query")
                .eq("city", city)
                .eq("query", query.lower())
                .limit(1)
                .execute()
            )
            rows = getattr(resp2, "data", None) or []
        if not rows:
            return []

        row = rows[0] if isinstance(rows[0], dict) else {}
        updated_at = _parse_dt(row.get("updated_at"))
        if not _is_fresh(updated_at):
            return []

        products = _normalize_products(row.get("product_json"))
        if not products:
            return []

        # Warm memory cache
        _memory_set(
            city,
            query,
            products,
            data_source=str(row.get("data_source") or ""),
            availability_note=str(row.get("availability_note") or ""),
            updated_at=updated_at,
        )
        return list(products)
    except Exception as e:
        # Fail silently (table may not exist yet, RLS may block, network issue, etc.)
        logger.warning("Supabase cache read failed (city=%r query=%r): %s", city, query, e)
        return []


def save_cached_city_products(
    city: str,
    query: str,
    products: list[dict],
    availability_note: str = "",
) -> None:
    """
    Upsert live products into `live_city_products` and update in-memory cache.

    Stores: city, query, product_json, data_source, availability_note, updated_at.
    Fails silently (logs warning) if DB/table is unavailable.
    """
    city = (city or "").strip()
    query = (query or "").strip()
    products = _normalize_products(products)
    if not city or not query or not products:
        return

    updated_at = _now_utc()
    data_source = _infer_data_source(products)
    availability_note = (availability_note or "").strip()

    # Always update memory cache (even if Supabase fails/missing)
    try:
        _memory_set(
            city,
            query,
            products,
            data_source=data_source,
            availability_note=availability_note,
            updated_at=updated_at,
        )
    except Exception as e:
        logger.warning("In-memory cache write failed for city=%r query=%r: %s", city, query, e)

    client = _get_supabase_client()
    if client is None:
        return

    payload = {
        "city": city,
        "query": query,
        "product_json": products,
        "data_source": data_source,
        "availability_note": availability_note,
        "updated_at": updated_at.isoformat(),
    }

    try:
        # Requires a unique constraint on (city, query) for on_conflict upsert.
        client.table(TABLE_NAME).upsert(payload, on_conflict="city,query").execute()
    except Exception as e:
        # Fail silently so the app never crashes (e.g., table missing / RLS / offline).
        logger.warning("Supabase cache write failed (city=%r query=%r): %s", city, query, e)
