"""Capture allowlisted Cohere API usage without saving request or response text."""

from time import perf_counter
from typing import Any

_UNIT_FIELDS = ("input_tokens", "output_tokens", "search_units", "classifications")


def _units(meta: object, name: str) -> dict[str, int]:
    group = getattr(meta, name, None)
    result = {}
    for field in _UNIT_FIELDS:
        value = getattr(group, field, None)
        if type(value) is int and value >= 0:
            result[field] = value
    return result


class UsageClient:
    """Wrap the Cohere client methods used by the agent and search tool."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.calls: list[dict[str, object]] = []

    def _call(self, endpoint: str, kwargs: dict[str, object]) -> Any:
        start = perf_counter()
        response = getattr(self._client, endpoint)(**kwargs)
        record: dict[str, object] = {
            "endpoint": endpoint,
            "model": kwargs["model"],
            "elapsed_ms": round((perf_counter() - start) * 1000, 3),
        }
        meta = getattr(response, "meta", None)
        for field in ("tokens", "billed_units"):
            units = _units(meta, field)
            if units:
                record[field] = units
        self.calls.append(record)
        return response

    def chat(self, **kwargs: object) -> Any:
        """Call Command and record usage for the response."""
        return self._call("chat", kwargs)

    def embed(self, **kwargs: object) -> Any:
        """Call Embed and record usage for the response."""
        return self._call("embed", kwargs)

    def rerank(self, **kwargs: object) -> Any:
        """Call Rerank and record usage for the response."""
        return self._call("rerank", kwargs)
