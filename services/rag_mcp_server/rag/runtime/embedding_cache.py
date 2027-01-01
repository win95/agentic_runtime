"""Process-level embedding cache (B13)."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict

from services.rag_mcp_server.config import settings

# Ops values live in app/config.py; the names below are aliases so
# existing imports keep working.
_TTL_SECONDS = settings.embedding_cache_ttl_seconds
_MAX_ENTRIES = settings.embedding_cache_max_entries

_lock = threading.Lock()
# (model, text) -> (expires_at_monotonic, vector)
_CACHE: OrderedDict[tuple[str, str], tuple[float, list[float]]] = OrderedDict()


def _model_name(embeddings, model: str | None) -> str | None:
    if model:
        return model
    return getattr(embeddings, "model", None)


def cached_embed_query(
    embeddings, text: str, *, model: str | None = None
) -> list[float]:
    """Embed one query string, reusing a cached vector when fresh."""
    name = _model_name(embeddings, model)
    if name is None:
        return embeddings.embed_query(text)
    key = (name, text)
    now = time.monotonic()
    with _lock:
        entry = _CACHE.get(key)
        if entry is not None and entry[0] > now:
            _CACHE.move_to_end(key)
            return list(entry[1])
        if entry is not None:
            del _CACHE[key]
    vector = embeddings.embed_query(text)
    with _lock:
        _CACHE[key] = (now + _TTL_SECONDS, list(vector))
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return vector


def cached_embed_documents(
    embeddings, texts: list[str], *, model: str | None = None
) -> list[list[float]]:
    """Embed documents, reusing cached vectors per text."""
    name = _model_name(embeddings, model)
    if name is None:
        return embeddings.embed_documents(list(texts))
    now = time.monotonic()
    out: list[list[float] | None] = [None] * len(texts)
    missing: list[int] = []
    with _lock:
        for i, text in enumerate(texts):
            entry = _CACHE.get((name, text))
            if entry is not None and entry[0] > now:
                _CACHE.move_to_end((name, text))
                out[i] = list(entry[1])
            else:
                if entry is not None:
                    del _CACHE[(name, text)]
                missing.append(i)
    if missing:
        vectors = embeddings.embed_documents([texts[i] for i in missing])
        with _lock:
            for i, vector in zip(missing, vectors):
                out[i] = list(vector)
                _CACHE[(name, texts[i])] = (now + _TTL_SECONDS, list(vector))
            while len(_CACHE) > _MAX_ENTRIES:
                _CACHE.popitem(last=False)
    return [list(v) for v in out]  # type: ignore[list-item]


async def acached_embed_query(
    embeddings, text: str, *, model: str | None = None
) -> list[float]:
    """Async twin of :func:`cached_embed_query` (Phase F, R9a)."""
    import asyncio

    name = _model_name(embeddings, model)
    if name is None:
        aembed = getattr(embeddings, "aembed_query", None)
        if callable(aembed):
            return await aembed(text)
        return await asyncio.to_thread(embeddings.embed_query, text)
    key = (name, text)
    now = time.monotonic()
    with _lock:
        entry = _CACHE.get(key)
        if entry is not None and entry[0] > now:
            _CACHE.move_to_end(key)
            return list(entry[1])
        if entry is not None:
            del _CACHE[key]
    aembed = getattr(embeddings, "aembed_query", None)
    if callable(aembed):
        vector = await aembed(text)
    else:
        vector = await asyncio.to_thread(embeddings.embed_query, text)
    with _lock:
        _CACHE[key] = (now + _TTL_SECONDS, list(vector))
        while len(_CACHE) > _MAX_ENTRIES:
            _CACHE.popitem(last=False)
    return vector


async def acached_embed_documents(
    embeddings, texts: list[str], *, model: str | None = None
) -> list[list[float]]:
    """Async twin of :func:`cached_embed_documents` (Phase F, R9a)."""
    import asyncio

    name = _model_name(embeddings, model)
    if name is None:
        aembed = getattr(embeddings, "aembed_documents", None)
        if callable(aembed):
            return await aembed(list(texts))
        return await asyncio.to_thread(embeddings.embed_documents, list(texts))
    now = time.monotonic()
    out: list[list[float] | None] = [None] * len(texts)
    missing: list[int] = []
    with _lock:
        for i, text in enumerate(texts):
            entry = _CACHE.get((name, text))
            if entry is not None and entry[0] > now:
                _CACHE.move_to_end((name, text))
                out[i] = list(entry[1])
            else:
                if entry is not None:
                    del _CACHE[(name, text)]
                missing.append(i)
    if missing:
        aembed = getattr(embeddings, "aembed_documents", None)
        if callable(aembed):
            vectors = await aembed([texts[i] for i in missing])
        else:
            vectors = await asyncio.to_thread(
                embeddings.embed_documents, [texts[i] for i in missing]
            )
        with _lock:
            for i, vector in zip(missing, vectors):
                out[i] = list(vector)
                _CACHE[(name, texts[i])] = (now + _TTL_SECONDS, list(vector))
            while len(_CACHE) > _MAX_ENTRIES:
                _CACHE.popitem(last=False)
    return [list(v) for v in out]  # type: ignore[list-item]


class CachedEmbeddings:
    """Thin caching proxy over any embeddings object."""

    def __init__(self, embeddings, *, model: str | None = None) -> None:
        object.__setattr__(self, "_embeddings", embeddings)
        object.__setattr__(self, "_model", model)

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_embeddings"), name)

    def embed_query(self, text: str) -> list[float]:
        return cached_embed_query(
            object.__getattribute__(self, "_embeddings"),
            text,
            model=object.__getattribute__(self, "_model"),
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return cached_embed_documents(
            object.__getattribute__(self, "_embeddings"),
            list(texts),
            model=object.__getattribute__(self, "_model"),
        )

    async def aembed_query(self, text: str) -> list[float]:
        """Async twin of :meth:`embed_query` — same cache (Phase F)."""
        return await acached_embed_query(
            object.__getattribute__(self, "_embeddings"),
            text,
            model=object.__getattribute__(self, "_model"),
        )

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Async twin of :meth:`embed_documents` — same cache (Phase F)."""
        return await acached_embed_documents(
            object.__getattribute__(self, "_embeddings"),
            list(texts),
            model=object.__getattribute__(self, "_model"),
        )


def wrap_embeddings(embeddings, *, model: str | None = None) -> CachedEmbeddings:
    """Wrap an embeddings object with the process embedding cache."""
    if isinstance(embeddings, CachedEmbeddings):
        return embeddings
    return CachedEmbeddings(embeddings, model=model)


def clear_embedding_cache() -> None:
    """Drop all cached vectors (tests / model change out-of-band)."""
    with _lock:
        _CACHE.clear()


def embedding_cache_size() -> int:
    """Current cache entries (observability / tests)."""
    with _lock:
        return len(_CACHE)
