"""Quality against p95 latency: which grid configurations are worth it."""

from typing import Any


class TradeOff:
    """Marks the configurations on the quality/latency frontier.

    A configuration is on the frontier (pareto) if no other one has the same
    or higher quality with the same or lower p95, and is better in one of
    the two. The best configuration is the frontier one with the highest
    quality; a tie goes to the lower p95.
    """

    @staticmethod
    def quality(row: dict[str, Any]) -> float:
        return (row["avg_faithfulness"] + row["avg_relevance"]) / 2

    @classmethod
    def mark(cls, rows: list[dict[str, Any]]) -> str | None:
        """Sets row["quality"] and row["pareto"]; returns the best run_name."""
        for row in rows:
            row["quality"] = cls.quality(row)
        for row in rows:
            row["pareto"] = not any(cls._dominates(other, row) for other in rows)
        frontier = [row for row in rows if row["pareto"]]
        if not frontier:
            return None
        best = max(frontier, key=lambda row: (row["quality"], -row["latency_p95"]))
        return best["run_name"]

    @staticmethod
    def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
        no_worse = a["quality"] >= b["quality"] and a["latency_p95"] <= b["latency_p95"]
        better = a["quality"] > b["quality"] or a["latency_p95"] < b["latency_p95"]
        return no_worse and better
