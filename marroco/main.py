#!/usr/bin/env python3
"""Router for the Fez medina model-routing challenge."""
import csv
import re
from pathlib import Path

EDGE = re.compile(r"([A-Za-z]+)-([A-Za-z]+)\s+(\d+)\s+minutes", re.I)


def choose_model(prompt):
    text = prompt.lower()

    # Board questions are simple lookups; the cheap guide performed reliably
    # on these in the supplied training examples.
    if "board lists" in text:
        return "cheap"

    # On shortest-walk requests, the cheap guide was relatively more reliable
    # for four-edge maps; the expensive guide performed better on three-edge
    # maps.
    if "walking times" in text:
        return "cheap" if len(EDGE.findall(prompt)) >= 4 else "expensive"

    # Arithmetic, opening hours, takings, and gate tolls use the stronger guide.
    return "expensive"


def main():
    with Path("test-input.csv").open("r", newline="", encoding="utf-8-sig") as f:
        requests = list(csv.DictReader(f))

    decisions = [
        [row.get("request_id", ""), choose_model(row.get("prompt", ""))]
        for row in requests
    ]

    # The evaluator's cost limit permits up to 79.17% expensive calls.
    # Keep some margin in case the hidden category mix differs slightly.
    max_expensive = int(len(decisions) * 0.78)
    expensive = [i for i, row in enumerate(decisions) if row[1] == "expensive"]
    if len(expensive) > max_expensive:
        walk_cases = [
            i for i in expensive
            if "walking times" in requests[i].get("prompt", "").lower()
            and len(EDGE.findall(requests[i].get("prompt", ""))) >= 4
        ]
        selected = set(walk_cases)
        candidates = walk_cases + [i for i in expensive if i not in selected]
        for i in candidates[:len(expensive) - max_expensive]:
            decisions[i][1] = "cheap"

    with Path("routing_log.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["request_id", "model"])
        writer.writerows(decisions)


if __name__ == "__main__":
    main()
