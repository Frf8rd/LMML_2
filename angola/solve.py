import json
from collections import defaultdict
from datetime import datetime

INPUT = "test-input.json"
OUTPUT = "answer.txt"

with open(INPUT, encoding="utf-8") as f:
    data = json.load(f)

# 1. Grupeaza evenimentele pe run_id
runs = defaultdict(list)
for e in data["events"]:
    runs[e["run_id"]].append(e)


def context_sources(run_events):
    """source_id-urile care ajung efectiv in cererea catre model."""
    ids = set()
    for e in run_events:
        if e["event"] == "llm.request":
            for m in e["messages"]:
                if "source_id" in m:
                    ids.add(m["source_id"])
    return ids


def memory_items(run_events):
    """Elementele de memorie injectate in context, dupa source_id."""
    return {
        e["item"]["source_id"]: e["item"]
        for e in run_events
        if e["event"] == "memory.result" and e.get("injected_into_context")
    }


# 2. Gaseste replay-ul si rularea originala (cea esuata)
replay_id = next(
    r for r, ev in runs.items()
    if any(e.get("replay_of") for e in ev if e["event"] == "runtime.config")
)
failed_id = next(
    e["replay_of"] for e in runs[replay_id]
    if e["event"] == "runtime.config" and e.get("replay_of")
)

# 3. Diferenta: ce e in rularea esuata, dar nu si in replay-ul controlat
candidates = context_sources(runs[failed_id]) - context_sources(runs[replay_id])
print("Rulare esuata:", failed_id, "| replay:", replay_id)
print("Candidati:", candidates)

# 4. Confirma ca elementul e invechit (valid_until < momentul interogarii)
mem = memory_items(runs[failed_id])
query_time = datetime.fromisoformat(
    next(e for e in runs[failed_id] if e["event"] == "assistant.prompt")["timestamp"]
)

answer = None
for sid in candidates:
    item = mem.get(sid)
    stale = item and datetime.fromisoformat(item["valid_until"]) < query_time
    print(f"{sid}: stale={stale}")
    if stale:
        answer = sid

# 5. Scrie raspunsul fara explicatii
if answer:
    with open(OUTPUT, "w", encoding="utf-8", newline="") as f:
        f.write(answer)
    print("Scris in", OUTPUT, "->", answer)
else:
    print("Niciun candidat clar, verifica manual.")
