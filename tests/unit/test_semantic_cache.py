from __future__ import annotations

import fakeredis

from src.caching.semantic_cache import RedisCacheConfig, RedisSemanticCache


class _FakeEmbeddings:
    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        if "alpha" in lowered:
            return [1.0, 0.0, 0.0]
        if "beta" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def _cache(max_entries: int = 50, threshold: float = 0.8) -> RedisSemanticCache:
    redis_client = fakeredis.FakeRedis(decode_responses=True)
    config = RedisCacheConfig(
        redis_url="redis://unused",
        key_prefix="test:semantic",
        threshold=threshold,
        max_entries=max_entries,
        ttl_seconds=3600,
    )
    return RedisSemanticCache(config=config, embedding_client=_FakeEmbeddings(), redis_client=redis_client)


def test_lookup_returns_hit_for_similar_query() -> None:
    cache = _cache()
    cache.store(query="alpha topic", answer="alpha answer", citations=["[1] alpha.pdf"])

    hit = cache.lookup("alpha details")

    assert hit is not None
    assert hit.answer == "alpha answer"
    assert hit.citations == ["[1] alpha.pdf"]
    assert hit.similarity >= 0.8


def test_lookup_miss_when_similarity_below_threshold() -> None:
    cache = _cache(threshold=0.9)
    cache.store(query="alpha topic", answer="alpha answer", citations=[])

    hit = cache.lookup("beta topic")

    assert hit is None


def test_prunes_old_entries_when_capacity_exceeded() -> None:
    cache = _cache(max_entries=2)
    cache.store(query="alpha 1", answer="a1", citations=[])
    cache.store(query="beta 1", answer="b1", citations=[])
    cache.store(query="gamma 1", answer="g1", citations=[])

    index_key = "test:semantic:index"
    entries = cache._redis.zrange(index_key, 0, -1)  # type: ignore[attr-defined]
    assert len(entries) == 2
