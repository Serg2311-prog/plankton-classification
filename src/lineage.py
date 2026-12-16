"""Resolve a reused experiment row to the training that produced it."""

from __future__ import annotations

from typing import Any


def _absent(value: object) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def run_label(row: dict[str, Any]) -> str:
    precision = "amp" if row.get("amp") else "fp32"
    return (
        f"{row['experiment_id']}_fold{int(row['fold'])}_seed{int(row['seed'])}_"
        f"{row['eval_split']}_{precision}"
    )


def index_results(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    indexed = {}
    for row in rows:
        if _absent(row.get("fold")) or _absent(row.get("seed")) or _absent(row.get("eval_split")):
            continue
        indexed[run_label(row)] = row
    return indexed


def physical_source(row: dict[str, Any], indexed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Follow reused_from until a row that was actually trained.

    A cycle or a missing source stops the walk and returns the last row found.
    """
    current = row
    seen: set[str] = set()
    while current.get("status") == "skipped_duplicate" and current.get("reused_from"):
        source = str(current["reused_from"])
        if source in seen or source not in indexed:
            break
        seen.add(source)
        current = indexed[source]
    return current
