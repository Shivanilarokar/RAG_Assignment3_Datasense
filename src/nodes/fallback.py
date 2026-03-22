from __future__ import annotations

import warnings

warnings.filterwarnings(
    "ignore",
    message=r".*doesn't match a supported version.*",
)

import requests

from src.models import DocumentChunk


class FallbackNode:
    def __init__(
        self,
        enabled: bool,
        max_results: int,
        langsearch_api_key: str | None,
        langsearch_api_url: str = "https://api.langsearch.com/v1/web-search",
        timeout_seconds: float = 12.0,
    ):
        self.enabled = enabled and bool(langsearch_api_key)
        self.max_results = max_results
        self._api_key = langsearch_api_key or ""
        self._api_url = langsearch_api_url
        self._timeout_seconds = timeout_seconds

    def search(self, query: str) -> list[DocumentChunk]:
        if not self.enabled:
            return []

        payload = self._search_langsearch(query)
        if not payload:
            return []

        results = (
            payload.get("data", {})
            .get("webPages", {})
            .get("value", [])
        )
        chunks: list[DocumentChunk] = []

        if isinstance(results, list):
            for idx, item in enumerate(results):
                if not isinstance(item, dict):
                    continue
                title = str(item.get("name", "") or item.get("title", "")).strip()
                summary = str(item.get("summary", "") or item.get("snippet", "")).strip()
                content = "\n".join(part for part in [title, summary] if part).strip()
                if not content:
                    continue
                source = str(item.get("url", "web")).strip()
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"web-{idx:04d}",
                        text=content,
                        source=source,
                        score=0.60,
                        metadata={
                            "source": source,
                            "source_type": "web",
                            "provider": "langsearch",
                            "title": title,
                            "published": item.get("dateLastCrawled")
                            or item.get("datePublished")
                            or "",
                        },
                    )
                )
                if len(chunks) >= self.max_results:
                    break
        return chunks

    def _search_langsearch(self, query: str) -> dict:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "query": query,
            "freshness": "noLimit",
            "summary": True,
            "count": self.max_results,
        }
        try:
            response = requests.post(
                self._api_url,
                headers=headers,
                json=payload,
                timeout=self._timeout_seconds,
            )
            response.raise_for_status()
            parsed = response.json()
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
        return {}
