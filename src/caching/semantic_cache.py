from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import redis

from src.models import CacheHit


class EmbeddingProtocol(Protocol):
    def embed_query(self, text: str) -> list[float]:
        ...


@dataclass(frozen=True)
class RedisCacheConfig:
    redis_url: str
    key_prefix: str
    threshold: float
    max_entries: int
    ttl_seconds: int


class RedisSemanticCache:
    def __init__(
        self,
        config: RedisCacheConfig,
        embedding_client: EmbeddingProtocol,
        redis_client: redis.Redis | None = None,
    ):
        self._config = config
        self._embedding_client = embedding_client
        self._redis = redis_client or redis.Redis.from_url(config.redis_url, decode_responses=True)
        self._index_key = f"{config.key_prefix}:index"

    def lookup(self, query: str) -> CacheHit | None:
        try:
            keys = self._redis.zrevrange(self._index_key, 0, self._config.max_entries - 1)
            if not keys:
                return None
            query_vec = np.array(self._embedding_client.embed_query(query), dtype=np.float32)

            best_similarity = -1.0
            best_answer = ""
            best_citations: list[str] = []

            for key in keys:
                entry = self._redis.hgetall(key)
                if not entry:
                    continue
                embedding = np.array(json.loads(entry["embedding"]), dtype=np.float32)
                similarity = _cosine_similarity(query_vec, embedding)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_answer = entry.get("answer", "")
                    best_citations = json.loads(entry.get("citations", "[]"))

            if best_similarity < self._config.threshold:
                return None
            return CacheHit(
                answer=best_answer,
                citations=best_citations,
                similarity=float(best_similarity),
            )
        except redis.RedisError:
            return None

    def store(self, query: str, answer: str, citations: list[str]) -> None:
        if not answer.strip():
            return
        try:
            now = time.time()
            entry_key = f"{self._config.key_prefix}:entry:{uuid.uuid4().hex}"
            embedding = self._embedding_client.embed_query(query)

            with self._redis.pipeline(transaction=True) as pipe:
                pipe.hset(
                    entry_key,
                    mapping={
                        "query": query,
                        "answer": answer,
                        "citations": json.dumps(citations),
                        "embedding": json.dumps(embedding),
                        "created_at": str(now),
                    },
                )
                pipe.expire(entry_key, self._config.ttl_seconds)
                pipe.zadd(self._index_key, {entry_key: now})
                pipe.execute()

            self._prune_old_entries()
        except redis.RedisError:
            return

    def _prune_old_entries(self) -> None:
        total = self._redis.zcard(self._index_key)
        overflow = max(0, total - self._config.max_entries)
        if overflow <= 0:
            return

        old_keys = self._redis.zrange(self._index_key, 0, overflow - 1)
        if not old_keys:
            return

        with self._redis.pipeline(transaction=True) as pipe:
            pipe.zrem(self._index_key, *old_keys)
            for key in old_keys:
                pipe.delete(key)
            pipe.execute()


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)

